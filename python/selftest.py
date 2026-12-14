"""F1 自测：C ABI + ctypes 绑定。

覆盖三件事：
1. 矩阵乘示例 y=[[22,28],[49,64]]（与 examples/pcml-basic.cpp、tests/test-program.cpp 同一组数）；
2. 同一 Program 重复 run 逐位一致（快照式 arena 的确定性）；
3. 非法形状抛 PcmlError、进程不 abort，且错误后仍能跑合法图。
"""

from __future__ import annotations

import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pcml_runtime import (  # noqa: E402
    PCML_E_NOT_BOUND,
    PCML_E_SHAPE,
    PcmlError,
    Program,
    AlignedBuffer,
)


def write_ints(p: Program, t, values) -> None:
    ptr = p.ptr(t)
    for i, v in enumerate(values):
        ptr[i] = float(v)


def main() -> int:
    # --- 1. 矩阵乘示例 ---
    with Program() as p:
        x = p.state("x", 1, 2, 3)
        w = p.state("w", 1, 3, 2)
        y = p.temp("y", 1, 2, 2)
        p.mm(x, w, y)
        p.reserve()
        p.alloc()
        write_ints(p, x, [1, 2, 3, 4, 5, 6])
        write_ints(p, w, [1, 2, 3, 4, 5, 6])
        p.run(2)
        got = p.read(y)
        want = [22.0, 28.0, 49.0, 64.0]
        if got != want:
            print(f"FAIL: 矩阵乘 {got} != {want}")
            return 1
        print(f"PASS: 矩阵乘 y={got}")

        # --- 2. 重复 run 逐位一致 ---
        p.run(2)
        got2 = p.read(y)
        same = struct.pack("4f", *got) == struct.pack("4f", *got2)
        if not same:
            print(f"FAIL: 重复 run 不一致 {got} vs {got2}")
            return 1
        print("PASS: 重复 run 逐位一致")

    # --- 2b. 13 op 正向 smoke（12 图算子 + recip；同一组 1×2×3 / 3×2 数据） ---
    def check_op(label, graph, expect, tol=1e-6):
        with Program() as p:
            read_t, fills = graph(p)
            p.reserve()
            p.alloc()
            for t, vals in fills:
                write_ints(p, t, vals)
            p.run(2)
            got = p.read(read_t)
            bad = [abs(g - e) for g, e in zip(got, expect)]
            if max(bad) > tol:
                print(f"FAIL: {label} got={got} expect={expect}")
                return False
            print(f"PASS: {label} -> {got}")
            return True

    ok = True

    def g_clear(p):
        d = p.temp("d", 1, 2, 3)
        p.clear(d)
        return d, []

    def g_copy(p):
        a = p.state("a", 1, 2, 3); d = p.temp("d", 1, 2, 3)
        p.copy(a, d)
        return d, [(a, [1, 2, 3, 4, 5, 6])]

    def g_add(p):
        a = p.state("a", 1, 2, 3); b = p.state("b", 1, 2, 3); d = p.temp("d", 1, 2, 3)
        p.add(a, b, d)
        return d, [(a, [1, 2, 3, 4, 5, 6]), (b, [10, 20, 30, 40, 50, 60])]

    def g_sub(p):
        a = p.state("a", 1, 2, 3); b = p.state("b", 1, 2, 3); d = p.temp("d", 1, 2, 3)
        p.sub(a, b, d)
        return d, [(a, [10, 20, 30, 40, 50, 60]), (b, [1, 2, 3, 4, 5, 6])]

    def g_mul(p):
        a = p.state("a", 1, 2, 3); b = p.state("b", 1, 2, 3); d = p.temp("d", 1, 2, 3)
        p.mul(a, b, d)
        return d, [(a, [1, 2, 3, 4, 5, 6]), (b, [10, 20, 30, 40, 50, 60])]

    def g_mulc(p):
        a = p.state("a", 1, 2, 3); d = p.temp("d", 1, 2, 3)
        p.mulc(0.5, a, d)
        return d, [(a, [1, 2, 3, 4, 5, 6])]

    def g_recip(p):
        a = p.state("a", 1, 2, 3); d = p.temp("d", 1, 2, 3)
        p.recip(a, d)
        return d, [(a, [1, 2, 4, 0.5, 5, 1])]

    def g_sum_rows(p):
        a = p.state("a", 1, 2, 3); d = p.temp("d", 1, 1, 3)
        p.sum_rows(a, d)
        return d, [(a, [1, 2, 3, 4, 5, 6])]

    def g_sum_rows_acc(p):
        a = p.state("a", 1, 2, 3); d = p.temp("d", 1, 1, 3)
        p.sum_rows(a, d, acc=True)
        return d, [(a, [1, 2, 3, 4, 5, 6]), (d, [1, 1, 1])]

    def g_axpy(p):
        a = p.state("a", 1, 2, 3); d = p.temp("d", 1, 2, 3)
        p.axpy(2.0, a, d)
        return d, [(a, [1, 2, 3, 4, 5, 6]), (d, [1, 1, 1, 1, 1, 1])]

    def g_axpy_reduce(p):
        a = p.state("a", 2, 2, 2); d = p.temp("d", 1, 2, 2)
        p.axpy(2.0, a, d)
        return d, [(a, [1, 2, 3, 4, 5, 6, 7, 8]), (d, [1, 1, 1, 1])]

    def g_mmta(p):
        a = p.state("a", 1, 3, 2); b = p.state("b", 1, 3, 2); d = p.temp("d", 1, 2, 2)
        p.mmta(a, b, d)
        return d, [(a, [1, 2, 3, 4, 5, 6]), (b, [1, 2, 3, 4, 5, 6])]

    def g_mmtb(p):
        a = p.state("a", 1, 2, 3); b = p.state("b", 1, 2, 3); d = p.temp("d", 1, 2, 2)
        p.mmtb(a, b, d)
        return d, [(a, [1, 2, 3, 4, 5, 6]), (b, [1, 2, 3, 4, 5, 6])]

    ok &= check_op("clear", g_clear, [0.0] * 6)
    ok &= check_op("copy", g_copy, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    ok &= check_op("add", g_add, [11.0, 22.0, 33.0, 44.0, 55.0, 66.0])
    ok &= check_op("sub", g_sub, [9.0, 18.0, 27.0, 36.0, 45.0, 54.0])
    ok &= check_op("mul", g_mul, [10.0, 40.0, 90.0, 160.0, 250.0, 360.0])
    ok &= check_op("mulc", g_mulc, [0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    ok &= check_op("recip", g_recip, [1.0, 0.5, 0.25, 2.0, 0.2, 1.0])
    ok &= check_op("sum_rows", g_sum_rows, [5.0, 7.0, 9.0])
    ok &= check_op("sum_rows(acc)", g_sum_rows_acc, [6.0, 8.0, 10.0])
    ok &= check_op("axpy(等 batch)", g_axpy, [3.0, 5.0, 7.0, 9.0, 11.0, 13.0])
    ok &= check_op("axpy(归约)", g_axpy_reduce, [13.0, 17.0, 21.0, 25.0])
    ok &= check_op("mmta", g_mmta, [35.0, 44.0, 44.0, 56.0])
    ok &= check_op("mmtb", g_mmtb, [14.0, 32.0, 32.0, 77.0])
    if not ok:
        return 1

    # fill_uniform 是数据写入，不构图
    with Program() as p:
        t = p.state("t", 1, 2, 2)
        p.reserve()
        p.alloc()
        p.fill_uniform(t, 2.5, 2.5)
        got = p.read(t)
        if got != [2.5, 2.5, 2.5, 2.5]:
            print(f"FAIL: fill_uniform {got}")
            return 1
        print("PASS: fill_uniform -> [2.5, 2.5, 2.5, 2.5]")

    # --- 3. 非法形状：抛异常、不 abort，且之后仍可跑合法图 ---
    try:
        with Program() as bad:
            bad.state("a", 0, 2, 2)  # b=0 非法
        print("FAIL: b=0 未抛异常")
        return 1
    except PcmlError as exc:
        if exc.code != PCML_E_SHAPE:
            print(f"FAIL: b=0 错误码 {exc.code} != PCML_E_SHAPE({PCML_E_SHAPE})：{exc}")
            return 1
        print(f"PASS: 非法 state 抛 PcmlError(code={exc.code})：{exc}")

    try:
        with Program() as bad:
            a = bad.state("a", 1, 2, 3)
            b = bad.state("b", 1, 2, 2)
            d = bad.temp("d", 1, 2, 2)
            bad.mm(a, b, d)  # b.r=2 != a.c=3
        print("FAIL: 非法 mm 未抛异常")
        return 1
    except PcmlError as exc:
        if exc.code != PCML_E_SHAPE:
            print(f"FAIL: 非法 mm 错误码 {exc.code} != PCML_E_SHAPE：{exc}")
            return 1
        print(f"PASS: 非法 mm 抛 PcmlError(code={exc.code})")

    try:
        with Program() as bad:
            t = bad.state("t", 1, 2, 2)
            bad.ptr(t)  # 未 alloc/bind
        print("FAIL: 未 bind 时 pcml_ptr 未抛异常")
        return 1
    except PcmlError as exc:
        if exc.code != PCML_E_NOT_BOUND:
            print(f"FAIL: ptr 错误码 {exc.code} != PCML_E_NOT_BOUND({PCML_E_NOT_BOUND})：{exc}")
            return 1
        print(f"PASS: 未 bind 时 pcml_ptr 抛 PcmlError(code={exc.code})")

    # 错误之后仍能跑合法图（证明进程没被 abort 掉）
    with Program() as p:
        a = p.state("a", 1, 2, 2)
        d = p.temp("d", 1, 2, 2)
        p.add(a, a, d)
        p.reserve()
        p.alloc()
        write_ints(p, a, [1, 2, 3, 4])
        p.run(2)
        got = p.read(d)
        if got != [2.0, 4.0, 6.0, 8.0]:
            print(f"FAIL: 错误后合法图 {got}")
            return 1
        print("PASS: 错误后仍可跑合法图")

    # --- 4. 非法输入电池：逐项都应抛异常，进程不 abort ---
    def expect_error(fn, label):
        try:
            fn()
        except PcmlError as exc:
            print(f"PASS: {label} 抛 PcmlError(code={exc.code})")
            return True
        print(f"FAIL: {label} 未抛异常")
        return False

    ok = True
    with Program() as p:
        a = p.state("a", 1, 2, 2)
        b = p.state("b", 1, 3, 2)
        d = p.temp("d", 1, 2, 2)
        ok &= expect_error(lambda: p.add(a, b, d), "binary r/c 不匹配")
        e2 = p.state("e2", 2, 2, 2)
        e3 = p.state("e3", 3, 2, 2)
        t3 = p.temp("t3", 3, 2, 2)
        ok &= expect_error(lambda: p.add(e2, e3, t3), "binary batch 不兼容(2 vs 3)")
        s2 = p.temp("s2", 1, 2, 2)
        ok &= expect_error(lambda: p.sum_rows(a, s2), "sum_rows dst 不是 1×C")
        ok &= expect_error(lambda: p.mul(a, a, d, phase=7), "phase=7 非法")
        ax = p.state("ax", 1, 2, 2)
        axd = p.state("axd", 2, 2, 2)
        ok &= expect_error(lambda: p.axpy(0.5, ax, axd), "axpy 广播(1->2)不放行")
        p.reserve()
        ok &= expect_error(lambda: p.reserve(), "reserve 二次调用")
    with Program() as p:
        a = p.state("a", 1, 2, 2)
        d = p.temp("d", 1, 2, 2)
        p.add(a, a, d)
        ok &= expect_error(lambda: p.alloc(), "alloc 前未 reserve")
    with Program() as p:
        a = p.state("a", 2, 2, 2)
        d = p.temp("d", 3, 2, 2)
        ok &= expect_error(lambda: p.copy(a, d), "copy batch 不兼容")
        ok &= expect_error(lambda: p.run(2), "run 前未 alloc/bind")
        p.reserve()
        ok &= expect_error(lambda: p.bind(AlignedBuffer(1)), "bind 内存小于 arena")
    if not ok:
        return 1

    # bind 路径也走一遍（复用外部 buffer）
    with Program() as p:
        a = p.state("a", 1, 3, 1)
        d = p.temp("d", 1, 3, 1)
        p.tanh(a, d)
        p.reserve()
        buf = AlignedBuffer(p.arena_bytes() // 4 + 1)
        p.bind(buf)
        write_ints(p, a, [0.0, 0.5, -1.0])
        p.run(2)
        got = p.read(d)
        import math
        want = [math.tanh(v) for v in (0.0, 0.5, -1.0)]
        if max(abs(g - w) for g, w in zip(got, want)) > 1e-6:
            print(f"FAIL: bind 路径 tanh {got} != {want}")
            return 1
        print("PASS: bind 外部 buffer 路径")

    print("SELFTEST OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
