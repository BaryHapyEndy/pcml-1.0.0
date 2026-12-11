// include/pcml-program.h -- 图引擎 Program：构图 / 校验 / 内存规划 / 绑定 / 执行
//
// 从 pc-studio 的单头引擎拆出（2026-12-10），2026-12-11 头源分离：声明留在本文件，实现移到
// src/pcml-program.cpp（纯搬移，无逻辑改动）。
// 依赖：include/pcml-runtime.h（KernelRegistry / Backend / Allocator）+ 标准库。
#pragma once

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "pcml-runtime.h"

namespace pcml {

// ───────────────────────────── Program ─────────────────────────────

class Program {
public:
    struct Entry {
        std::string name;
        Shape s;
        usize off = 0;
        bool is_state = false;
        i32 first = -1, last = -1;
    };

    // ── 构图 ───────────────────────────────────────────────
    Tens state(const std::string& name, Shape s);
    Tens temp(const std::string& name, Shape s);

    void clear(Tens d, int ph = PH_PREDICT);
    void copy(Tens a, Tens d, int ph = PH_PREDICT);
    void add(Tens a, Tens b, Tens d, int ph = PH_PREDICT);
    void sub(Tens a, Tens b, Tens d, int ph = PH_PREDICT);
    void mul(Tens a, Tens b, Tens d, int ph = PH_PREDICT);
    void mulc(float s, Tens a, Tens d, int ph = PH_PREDICT);
    void tanh(Tens a, Tens d, int ph = PH_PREDICT);
    void one_minus_sq(Tens a, Tens d, int ph = PH_PREDICT);
    void clamp(Tens a, Tens d, float c, int ph = PH_PREDICT);
    void axpy(float s, Tens a, Tens d, int ph = PH_PREDICT);
    void sum_rows(Tens a, Tens d, bool acc = false, int ph = PH_LEARN);

    // ── S3b：预测编码专用算子（batch 逐样本独立；不参与 Σ_s）──────────
    // 行三件套：替代 sel0 / onesK1 / matmul(sel0,·) 这类占位小 gemm。
    void extract_row(Tens a, Tens d, int idx, int ph = PH_PREDICT);
    void row_broadcast(Tens a, Tens d, int ph = PH_PREDICT);
    void embed_row0(Tens a, Tens d, int ph = PH_PREDICT);
    void div(Tens a, Tens b, Tens d, int ph = PH_PREDICT);
    void recip(Tens a, Tens d, int ph = PH_PREDICT);
    void sigmoid(Tens a, Tens d, int ph = PH_PREDICT);
    void d_sigmoid(Tens a, Tens d, int ph = PH_PREDICT);
    void d2_tanh(Tens t, Tens s, Tens d, int ph = PH_PREDICT);
    void concat(Tens a, Tens b, Tens d, int ph = PH_PREDICT);
    void shift(Tens a, Tens d, int ph = PH_PREDICT);
    void p_update(Tens s, Tens e, Tens p, int ph = PH_LEARN);
    void tanh_fast(Tens a, Tens d, int ph = PH_PREDICT);

    // d = a·b (a: M×K, b: K×N)
    void mm(Tens a, Tens b, Tens d, bool acc = false, int ph = PH_PREDICT);
    // d = aᵀ·b (a: K×M, b: K×N)
    void mmta(Tens a, Tens b, Tens d, bool acc = false, int ph = PH_PREDICT);
    // d = a·bᵀ (a: M×K, b: N×K)
    void mmtb(Tens a, Tens b, Tens d, bool acc = false, int ph = PH_PREDICT);

    // ── 生命周期（S2：reserve → alloc/bind → run×N）──────────
    //   build       构图：state/temp + ops（可任意次）
    //   reserve()   只算布局、不分配；幂等
    //   alloc()     内部分配（posix_memalign，64B 对齐；满足 S3 的对齐向量化）
    //   bind()      借用外部 buffer（64B 对齐、bytes ≥ arena_bytes()）；可重复改绑
    //   alloc/bind 互斥：先 alloc 再 bind 是错误；run() 期间零分配
    void reserve(usize align = 64, bool reuse = true);
    void alloc();                       // = alloc(default_allocator())
    void alloc(Allocator& a);           // S4：可替换 arena 分配器（布局不变）
    void bind(float* mem, usize bytes);
    // 兼容旧调用：plan() = reserve() + alloc()
    void plan(usize align = 64, bool reuse = true);

    // 只跑到某个相位为止：run(PH_INFER) = 预测 + 推理，run(PH_LEARN) = 完整一步
    void run(int max_phase = PH_LEARN);
    // 逐 op 计时：per_op_us 由调用方传入（>= num_ops() 个 double，可重复调用累加）；
    // 与 run() 共用同一个循环体，只有计时窗口不同。
    void run_profiled(int max_phase, double* per_op_us);
    void reset_states();

    // ── S4：kernel 变体 / backend ──
    void set_variant(int v);
    int variant() const;
    bool set_backend(const Backend* b);   // 不支持全部 op 时不切换，返回 false
    const Backend* backend() const;
    const char* backend_name() const;

    bool planned() const;
    bool bound() const;
    usize bytes() const;
    usize arena_bytes() const;
    float* data();
    usize state_bytes() const;
    usize temp_bytes() const;
    usize num_ops() const;

    // 单步内存流量估算：每个 op 读全部操作数、写目标（不计复用节省）。
    // 用于判断拓扑是带宽主导还是算力主导：p4e 拓扑 B=64 约 7 MB/步。
    usize traffic_bytes() const;
    const std::vector<Op>& ops() const;
    const std::vector<Entry>& layout() const;

    float* ptr(Tens t);
    const char* name(Tens t) const;

    // ── 初始化：跨语言可复现的 RNG（mt19937 + 固定映射） ──
    // fill_uniform 按 b*r*c 逐个取样（batch 时每样本独立随机），
    // 固定 seed 下取数顺序固定，B 不变则结果可复现。
    void seed(u32 s);
    u32 next_u32();
    float next_uniform(float lo, float hi);
    void fill_uniform(Tens t, float lo, float hi);
    void fill(Tens t, float v);

    // 批量初始化/读写（导出器、测试、bench 用）
    void fill_sample(Tens t, i32 s, const float* src);
    void read_sample(Tens t, i32 s, float* dst);
    // 把样本 0 复制到其余样本（共享权重/bench 初始化用；不要当 state 默认）
    void replicate_init(Tens t);

    // 从某个张量读出（给示例/导出 JSON 用）
    std::vector<float> read(Tens t);

private:
    static Shape as_rc(Shape s);

    static void batch_of(const Tens& a, const Tens& b, const Tens& d, const char* what);

    void binary(K k, Tens a, Tens b, Tens d, float s, int ph);
    void unary(K k, Tens a, Tens d, float s, int ph);
    void exec(const Op& o);
    void validate() const;

    void run_impl(int max_phase, double* per_op_us);
    static double now_us();

    std::vector<Entry> layout_;
    std::vector<Tens> states_, temps_;
    std::vector<Op> ops_;
    float* arena_mem_ = nullptr;   // alloc() 自有的内部缓冲（64B 对齐）
    float* base_ = nullptr;        // 当前绑定的起点（自有或外部）
    usize total_ = 0, state_bytes_ = 0, temp_bytes_ = 0;
    bool reserved_ = false;
    bool bound_ = false;
    bool owns_mem_ = false;        // 析构只释放自有内存；外部 buffer 永远不碰
    // S4：执行后端 / 分配器 / kernel 变体
    const Backend* backend_ = &default_backend();
    Allocator* allocator_ = &default_allocator();
    int variant_ = KV_EXACT;
    std::mt19937 rng_{42};

public:
    Program() = default;
    Program(const Program&) = delete;
    Program& operator=(const Program&) = delete;
    Program(Program&&) = delete;
    Program& operator=(Program&&) = delete;
    ~Program();
};

}  // namespace pcml
