"""pcml C ABI 的 Python 绑定（仅标准库 ctypes，无 numpy 依赖）。

研究侧用法：从 ``Program`` 构图、``alloc``/``bind``、``run``，张量数据用
``fill``/``read`` 拷贝或 ``make_buffer`` 直接传内存。所有 C 层错误都会抛
``PcmlError``（带错误码），**不会让 Python 进程 abort**。

库文件查找顺序：环境变量 ``PCML_C_LIB`` → 本文件旁的 ``../build/libpcml-c.*``
→ 系统库路径（``ctypes.util.find_library``）。
"""

from __future__ import annotations

import ctypes
import ctypes.util
import glob
import os

__all__ = [
    "PCML_OK", "PCML_E_ARG", "PCML_E_STATE", "PCML_E_SHAPE",
    "PCML_E_NOT_BOUND", "PCML_E_BACKEND", "PcmlError", "Tensor",
    "Program", "make_buffer", "AlignedBuffer", "loaded_path",
]

PCML_OK = 0
PCML_E_ARG = 1
PCML_E_STATE = 3
PCML_E_SHAPE = 2
PCML_E_NOT_BOUND = 4
PCML_E_BACKEND = 5


class PcmlError(RuntimeError):
    """C ABI 返回错误码；message 是 C 层 ``pcml_last_error()`` 的副本。"""

    def __init__(self, message: str, code: int = PCML_E_ARG) -> None:
        super().__init__(message)
        self.code = code


class Tensor(ctypes.Structure):
    _fields_ = [
        ("id", ctypes.c_int32),
        ("b", ctypes.c_int32),
        ("r", ctypes.c_int32),
        ("c", ctypes.c_int32),
    ]

    @property
    def n(self) -> int:
        return self.b * self.r * self.c


def _candidates():
    here = os.path.dirname(os.path.abspath(__file__))
    env = os.environ.get("PCML_C_LIB")
    if env:
        yield env
    for name in ("libpcml-c.dylib", "libpcml-c.so"):
        for base in (
            os.path.join(here, "..", "build"),
            os.path.join(here, "..", "build", "Release"),
            os.path.join(here, "..", "build", "Debug"),
            os.path.join(here, "..", "build", "pcml"),
        ):
            yield os.path.abspath(os.path.join(base, name))
    found = ctypes.util.find_library("pcml-c")
    if found:
        yield found


def _load():
    tried = []
    for path in _candidates():
        if not os.path.exists(path):
            tried.append(path)
            continue
        try:
            return ctypes.CDLL(path), path
        except OSError as exc:  # pragma: no cover - 环境问题
            tried.append(f"{path} ({exc})")
    raise PcmlError("找不到 libpcml-c；先构建（见 CMakeLists.txt PCML_BUILD_CABI）或设 PCML_C_LIB。尝试过：\n  " + "\n  ".join(tried))


lb, loaded_path = _load()

lb.pcml_last_error.restype = ctypes.c_char_p
lb.pcml_last_error.argtypes = []
lb.pcml_create.restype = ctypes.c_void_p
lb.pcml_create.argtypes = []
lb.pcml_destroy.restype = None
lb.pcml_destroy.argtypes = [ctypes.c_void_p]
lb.pcml_reserve.restype = ctypes.c_int
lb.pcml_reserve.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int32]
lb.pcml_alloc.restype = ctypes.c_int
lb.pcml_alloc.argtypes = [ctypes.c_void_p]
lb.pcml_bind.restype = ctypes.c_int
lb.pcml_bind.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
lb.pcml_run.restype = ctypes.c_int
lb.pcml_run.argtypes = [ctypes.c_void_p, ctypes.c_int32]
lb.pcml_arena_bytes.restype = ctypes.c_size_t
lb.pcml_arena_bytes.argtypes = [ctypes.c_void_p]
lb.pcml_num_ops.restype = ctypes.c_size_t
lb.pcml_num_ops.argtypes = [ctypes.c_void_p]
lb.pcml_backend_name.restype = ctypes.c_char_p
lb.pcml_backend_name.argtypes = [ctypes.c_void_p]
_pp = ctypes.POINTER(ctypes.c_float)
lb.pcml_ptr.restype = _pp
lb.pcml_ptr.argtypes = [ctypes.c_void_p, Tensor]
lb.pcml_get_ptr.restype = ctypes.c_int
lb.pcml_get_ptr.argtypes = [ctypes.c_void_p, Tensor, ctypes.POINTER(_pp)]
lb.pcml_fill.restype = ctypes.c_int
lb.pcml_fill.argtypes = [ctypes.c_void_p, Tensor, ctypes.c_float]
lb.pcml_fill_uniform.restype = ctypes.c_int
lb.pcml_fill_uniform.argtypes = [ctypes.c_void_p, Tensor, ctypes.c_float, ctypes.c_float]
lb.pcml_read.restype = ctypes.c_int
lb.pcml_read.argtypes = [ctypes.c_void_p, Tensor, ctypes.POINTER(ctypes.c_float)]

for _fn, _args in (
    ("pcml_state", [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.POINTER(Tensor)]),
    ("pcml_temp", [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.POINTER(Tensor)]),
    ("pcml_clear", [ctypes.c_void_p, Tensor, ctypes.c_int32]),
    ("pcml_copy", [ctypes.c_void_p, Tensor, Tensor, ctypes.c_int32]),
    ("pcml_add", [ctypes.c_void_p, Tensor, Tensor, Tensor, ctypes.c_int32]),
    ("pcml_sub", [ctypes.c_void_p, Tensor, Tensor, Tensor, ctypes.c_int32]),
    ("pcml_mul", [ctypes.c_void_p, Tensor, Tensor, Tensor, ctypes.c_int32]),
    ("pcml_mulc", [ctypes.c_void_p, ctypes.c_float, Tensor, Tensor, ctypes.c_int32]),
    ("pcml_tanh", [ctypes.c_void_p, Tensor, Tensor, ctypes.c_int32]),
    ("pcml_recip", [ctypes.c_void_p, Tensor, Tensor, ctypes.c_int32]),
    ("pcml_axpy", [ctypes.c_void_p, ctypes.c_float, Tensor, Tensor, ctypes.c_int32]),
    ("pcml_sum_rows", [ctypes.c_void_p, Tensor, Tensor, ctypes.c_int32, ctypes.c_int32]),
    ("pcml_mm", [ctypes.c_void_p, Tensor, Tensor, Tensor, ctypes.c_int32, ctypes.c_int32]),
    ("pcml_mmta", [ctypes.c_void_p, Tensor, Tensor, Tensor, ctypes.c_int32, ctypes.c_int32]),
    ("pcml_mmtb", [ctypes.c_void_p, Tensor, Tensor, Tensor, ctypes.c_int32, ctypes.c_int32]),
):
    getattr(lb, _fn).restype = ctypes.c_int
    getattr(lb, _fn).argtypes = _args


def _check(rc: int, what: str) -> None:
    if rc == PCML_OK:
        return
    raw = lb.pcml_last_error()
    msg = raw.decode("utf-8", "replace") if raw else ""
    raise PcmlError(f"{what} 失败（rc={rc}）：{msg}", rc)


def make_buffer(n: int):
    """分配 n 个 float32 的 ctypes 数组（16B 对齐；bind 请用 AlignedBuffer）。"""
    if n <= 0:
        raise PcmlError("make_buffer: n 必须 > 0")
    return (ctypes.c_float * n)()


class AlignedBuffer:
    """64B 对齐的 float32 宿主内存，供 ``Program.bind`` 使用（C 层要求）。"""

    def __init__(self, n_floats: int, align: int = 64) -> None:
        if n_floats <= 0:
            raise PcmlError("AlignedBuffer: n_floats 必须 > 0")
        self.n = n_floats
        self.align = align
        self._raw = (ctypes.c_float * (n_floats + align // 4))()
        base = ctypes.addressof(self._raw)
        off = (-base) % align
        self.addr = base + off

    def pointer(self):
        return ctypes.cast(self.addr, ctypes.c_void_p)

    def __len__(self) -> int:
        return self.n


class Program:
    """pcml 计算图的 Python 句柄（一对一包住 ``pcml_program*``）。"""

    def __init__(self, align: int = 64) -> None:
        self._align = align
        self._p = lb.pcml_create()
        if not self._p:
            raise PcmlError("pcml_create 返回空指针")

    # ---- 生命周期 ----
    def __del__(self) -> None:
        p = getattr(self, "_p", None)
        if p:
            lb.pcml_destroy(p)
            self._p = None

    def __enter__(self) -> "Program":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        if getattr(self, "_p", None):
            lb.pcml_destroy(self._p)
            self._p = None

    def reserve(self, reuse: bool = True) -> None:
        """reserve：与 C++ `Program::reserve` 一致，默认 reuse=True。"""
        _check(lb.pcml_reserve(self._p, self._align, 1 if reuse else 0), "pcml_reserve")

    def alloc(self) -> None:
        _check(lb.pcml_alloc(self._p), "pcml_alloc")

    def bind(self, buffer) -> None:
        """把外部内存（AlignedBuffer 或 64B 对齐的 float32 数组）绑成 workspace。"""
        n = len(buffer) if hasattr(buffer, "__len__") else 0
        if isinstance(buffer, AlignedBuffer):
            addr = ctypes.c_void_p(buffer.addr)
        else:
            addr = ctypes.cast(buffer, ctypes.c_void_p)
        _check(lb.pcml_bind(self._p, addr, n * 4), "pcml_bind")

    def run(self, max_phase: int = 2) -> None:
        _check(lb.pcml_run(self._p, max_phase), "pcml_run")

    # ---- 张量 ----
    def state(self, name: str, b: int, r: int, c: int) -> Tensor:
        t = Tensor()
        _check(lb.pcml_state(self._p, name.encode(), b, r, c, ctypes.byref(t)), "pcml_state")
        return t

    def temp(self, name: str, b: int, r: int, c: int) -> Tensor:
        t = Tensor()
        _check(lb.pcml_temp(self._p, name.encode(), b, r, c, ctypes.byref(t)), "pcml_temp")
        return t

    # ---- 算子（与 pcml::Program 同名同参）----
    def clear(self, d: Tensor, phase: int = 0) -> None:
        _check(lb.pcml_clear(self._p, d, phase), "pcml_clear")

    def copy(self, a: Tensor, d: Tensor, phase: int = 0) -> None:
        _check(lb.pcml_copy(self._p, a, d, phase), "pcml_copy")

    def add(self, a: Tensor, b: Tensor, d: Tensor, phase: int = 0) -> None:
        _check(lb.pcml_add(self._p, a, b, d, phase), "pcml_add")

    def sub(self, a: Tensor, b: Tensor, d: Tensor, phase: int = 0) -> None:
        _check(lb.pcml_sub(self._p, a, b, d, phase), "pcml_sub")

    def mul(self, a: Tensor, b: Tensor, d: Tensor, phase: int = 0) -> None:
        _check(lb.pcml_mul(self._p, a, b, d, phase), "pcml_mul")

    def mulc(self, s: float, a: Tensor, d: Tensor, phase: int = 0) -> None:
        _check(lb.pcml_mulc(self._p, float(s), a, d, phase), "pcml_mulc")

    def tanh(self, a: Tensor, d: Tensor, phase: int = 0) -> None:
        _check(lb.pcml_tanh(self._p, a, d, phase), "pcml_tanh")

    def recip(self, a: Tensor, d: Tensor, phase: int = 0) -> None:
        _check(lb.pcml_recip(self._p, a, d, phase), "pcml_recip")

    def axpy(self, s: float, a: Tensor, d: Tensor, phase: int = 0) -> None:
        _check(lb.pcml_axpy(self._p, float(s), a, d, phase), "pcml_axpy")

    def sum_rows(self, a: Tensor, d: Tensor, acc: bool = False, phase: int = 2) -> None:
        """sum_rows：与 C++ 一致，默认 phase=PH_LEARN(2)。"""
        _check(lb.pcml_sum_rows(self._p, a, d, 1 if acc else 0, phase), "pcml_sum_rows")

    def mm(self, a: Tensor, b: Tensor, d: Tensor, acc: bool = False, phase: int = 0) -> None:
        _check(lb.pcml_mm(self._p, a, b, d, 1 if acc else 0, phase), "pcml_mm")

    def mmta(self, a: Tensor, b: Tensor, d: Tensor, acc: bool = False, phase: int = 0) -> None:
        _check(lb.pcml_mmta(self._p, a, b, d, 1 if acc else 0, phase), "pcml_mmta")

    def mmtb(self, a: Tensor, b: Tensor, d: Tensor, acc: bool = False, phase: int = 0) -> None:
        _check(lb.pcml_mmtb(self._p, a, b, d, 1 if acc else 0, phase), "pcml_mmtb")

    # ---- 数据 ----
    def fill(self, t: Tensor, v: float) -> None:
        _check(lb.pcml_fill(self._p, t, float(v)), "pcml_fill")

    def fill_uniform(self, t: Tensor, lo: float, hi: float) -> None:
        _check(lb.pcml_fill_uniform(self._p, t, float(lo), float(hi)), "pcml_fill_uniform")

    def read(self, t: Tensor) -> list:
        buf = (ctypes.c_float * t.n)()
        _check(lb.pcml_read(self._p, t, buf), "pcml_read")
        return list(buf)

    def ptr(self, t: Tensor):
        """返回指向张量数据的 ``ctypes`` 指针（须已 alloc/bind；零拷贝）。"""
        out = _pp()
        _check(lb.pcml_get_ptr(self._p, t, ctypes.byref(out)), "pcml_get_ptr")
        return out

    # ---- 查询 ----
    def arena_bytes(self) -> int:
        return int(lb.pcml_arena_bytes(self._p))

    def num_ops(self) -> int:
        return int(lb.pcml_num_ops(self._p))

    def backend_name(self) -> str:
        raw = lb.pcml_backend_name(self._p)
        return raw.decode("utf-8", "replace") if raw else ""
