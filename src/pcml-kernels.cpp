// src/pcml-kernels.cpp -- 裸 kernel 实现 + kernel 注册表
//
// 2026-12-11 头源分离：kernel 实现从 旧的单头引擎、适配器/注册表从
// 旧的单头引擎 搬来（纯搬移，无逻辑改动）。
// 适配器与 kern::* 同 TU：编译器可把 kernel 直接内联进适配器，性能与单头版本一致。
#include "../include/pcml-kernels.h"

#include "../include/pcml-runtime.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

#ifdef PCML_USE_BLAS
#include <cblas.h>
#endif

namespace pcml {

namespace kern {

// 逐元素算子的指针参数互不重叠（同址只出现在少数 in-place add 上，逐元素无害）。
// 加 restrict 后 -O3 才能自动向量化：p4e 拓扑这一步约 2× 提速。

// 样本偏移：b == 1 的张量被所有样本共享（广播），否则按样本平面偏移。
const float* sp(const float* p, Shape s, i32 i) { return p + (s.b == 1 ? 0 : i * s.plane()); }

float* sp(float* p, Shape s, i32 i) { return p + (s.b == 1 ? 0 : i * s.plane()); }

void clear(Shape ds, float* d) { std::memset(d, 0, ds.bytes()); }

void copy_(Shape ds, float* PC_R d, Shape as, const float* PC_R a) {
    const i32 P = ds.plane();
    for (i32 i = 0; i < ds.b; ++i)
        std::memcpy(d + i * P, sp(a, as, i), usize(P) * sizeof(float));
}

void add(Shape ds, float* PC_R d, Shape as, const float* PC_R a, Shape bs, const float* PC_R b) {
    const i32 P = ds.plane();
    for (i32 i = 0; i < ds.b; ++i) {
        float* dp = d + i * P;
        const float* ap = sp(a, as, i);
        const float* bp = sp(b, bs, i);
        for (i32 j = 0; j < P; ++j) dp[j] = ap[j] + bp[j];
    }
}

void sub(Shape ds, float* PC_R d, Shape as, const float* PC_R a, Shape bs, const float* PC_R b) {
    const i32 P = ds.plane();
    for (i32 i = 0; i < ds.b; ++i) {
        float* dp = d + i * P;
        const float* ap = sp(a, as, i);
        const float* bp = sp(b, bs, i);
        for (i32 j = 0; j < P; ++j) dp[j] = ap[j] - bp[j];
    }
}

void mul(Shape ds, float* PC_R d, Shape as, const float* PC_R a, Shape bs, const float* PC_R b) {
    const i32 P = ds.plane();
    for (i32 i = 0; i < ds.b; ++i) {
        float* dp = d + i * P;
        const float* ap = sp(a, as, i);
        const float* bp = sp(b, bs, i);
        for (i32 j = 0; j < P; ++j) dp[j] = ap[j] * bp[j];
    }
}

void scale(Shape ds, float* PC_R d, Shape as, const float* PC_R a, float v) {
    const i32 P = ds.plane();
    for (i32 i = 0; i < ds.b; ++i) {
        float* dp = d + i * P;
        const float* ap = sp(a, as, i);
        for (i32 j = 0; j < P; ++j) dp[j] = ap[j] * v;
    }
}

void tanh_(Shape ds, float* PC_R d, Shape as, const float* PC_R a) {
    const i32 P = ds.plane();
    for (i32 i = 0; i < ds.b; ++i) {
        float* dp = d + i * P;
        const float* ap = sp(a, as, i);
        for (i32 j = 0; j < P; ++j) dp[j] = std::tanh(ap[j]);
    }
}

void one_minus_sq(Shape ds, float* PC_R d, Shape as, const float* PC_R a) {
    const i32 P = ds.plane();
    for (i32 i = 0; i < ds.b; ++i) {
        float* dp = d + i * P;
        const float* ap = sp(a, as, i);
        for (i32 j = 0; j < P; ++j) dp[j] = 1.f - ap[j] * ap[j];
    }
}

void clamp(Shape ds, float* PC_R d, Shape as, const float* PC_R a, float c) {
    const i32 P = ds.plane();
    for (i32 i = 0; i < ds.b; ++i) {
        float* dp = d + i * P;
        const float* ap = sp(a, as, i);
        for (i32 j = 0; j < P; ++j) dp[j] = ap[j] > c ? c : (ap[j] < -c ? -c : ap[j]);
    }
}

// d += v·a；d.b == 1 且 a.b > 1 时沿 batch 求和（s 升序）
void axpy(Shape ds, float* PC_R d, Shape as, const float* PC_R a, float v) {
    const i32 P = ds.plane();
    if (ds.b == 1 && as.b > 1) {
        for (i32 i = 0; i < as.b; ++i) {
            const float* ap = a + i * P;
            for (i32 j = 0; j < P; ++j) d[j] += v * ap[j];
        }
        return;
    }
    for (i32 i = 0; i < ds.b; ++i) {
        float* dp = d + i * P;
        const float* ap = sp(a, as, i);
        for (i32 j = 0; j < P; ++j) dp[j] += v * ap[j];
    }
}

// a: (b_a, R, C) → d: (b_a, 1, C)；d.b == 1 时沿 batch 求和
void sum_rows(Shape ds, float* d, Shape as, const float* a, bool acc) {
    const i32 C = ds.c;
    const i32 R = as.r;
    const i32 P = R * C;
    if (!acc) std::memset(d, 0, usize(C) * usize(ds.b) * sizeof(float));
    for (i32 i = 0; i < as.b; ++i) {
        float* dp = d + (ds.b == 1 ? 0 : i * C);
        const float* ap = a + i * P;
        for (i32 ii = 0; ii < R; ++ii)
            for (i32 j = 0; j < C; ++j) dp[j] += ap[ii * C + j];
    }
}

// ── S3b：行三件套（替代 sel0/onesK1 占位 gemm）──────────────────────
// dst (b,1,C) = src (b,K,C) 的第 idx 行；逐样本，不规约。
void extract_row(Shape ds, float* PC_R d, Shape as, const float* PC_R a, i32 idx) {
    const i32 C = ds.c;
    for (i32 i = 0; i < ds.b; ++i)
        std::memcpy(d + usize(i) * usize(C),
                    a + (usize(i) * usize(as.r) + usize(idx)) * usize(C),
                    usize(C) * sizeof(float));
}

// dst (b,R,C) 的每一行 = src (b,1,C)；src.b==1 时逐样本复制。
void row_broadcast(Shape ds, float* PC_R d, Shape as, const float* PC_R a) {
    const i32 C = ds.c, R = ds.r;
    for (i32 i = 0; i < ds.b; ++i) {
        const float* ap = a + (as.b == 1 ? 0 : usize(i) * usize(C));
        for (i32 r = 0; r < R; ++r)
            std::memcpy(d + (usize(i) * usize(R) + usize(r)) * usize(C), ap,
                        usize(C) * sizeof(float));
    }
}

// dst (b,K,C)：第 0 行 = src (b,1,C)，其余行 = 0；写满所有行，不清空整张 dst。
void embed_row0(Shape ds, float* PC_R d, Shape as, const float* PC_R a) {
    const i32 C = ds.c, K = ds.r;
    for (i32 i = 0; i < ds.b; ++i) {
        const float* ap = a + (as.b == 1 ? 0 : usize(i) * usize(C));
        float* dp = d + usize(i) * usize(K) * usize(C);
        std::memcpy(dp, ap, usize(C) * sizeof(float));
        if (K > 1) std::memset(dp + C, 0, usize(K - 1) * usize(C) * sizeof(float));
    }
}

void div(Shape ds, float* PC_R d, Shape as, const float* PC_R a, Shape bs, const float* PC_R b) {
    const i32 P = ds.plane();
    for (i32 i = 0; i < ds.b; ++i) {
        float* dp = d + i * P;
        const float* ap = sp(a, as, i);
        const float* bp = sp(b, bs, i);
        for (i32 j = 0; j < P; ++j) dp[j] = ap[j] / bp[j];
    }
}

void recip(Shape ds, float* PC_R d, Shape as, const float* PC_R a) {
    const i32 P = ds.plane();
    for (i32 i = 0; i < ds.b; ++i) {
        float* dp = d + i * P;
        const float* ap = sp(a, as, i);
        for (i32 j = 0; j < P; ++j) dp[j] = 1.f / ap[j];
    }
}

void sigmoid(Shape ds, float* PC_R d, Shape as, const float* PC_R a) {
    const i32 P = ds.plane();
    for (i32 i = 0; i < ds.b; ++i) {
        float* dp = d + i * P;
        const float* ap = sp(a, as, i);
        for (i32 j = 0; j < P; ++j) dp[j] = 1.f / (1.f + std::exp(-ap[j]));
    }
}

void d_sigmoid(Shape ds, float* PC_R d, Shape as, const float* PC_R a) {
    const i32 P = ds.plane();
    for (i32 i = 0; i < ds.b; ++i) {
        float* dp = d + i * P;
        const float* ap = sp(a, as, i);
        for (i32 j = 0; j < P; ++j) dp[j] = ap[j] * (1.f - ap[j]);
    }
}

// d = −2·t·s（t=tanh(z)、s=1−t² 已算好，不重算 tanh）
void d2_tanh(Shape ds, float* PC_R d, Shape as, const float* PC_R a, Shape bs, const float* PC_R b) {
    const i32 P = ds.plane();
    for (i32 i = 0; i < ds.b; ++i) {
        float* dp = d + i * P;
        const float* ap = sp(a, as, i);
        const float* bp = sp(b, bs, i);
        for (i32 j = 0; j < P; ++j) dp[j] = -2.f * ap[j] * bp[j];
    }
}

// dst (b,R1+R2,C) = [a; b]，逐样本拼接（不动其它样本）
void concat(Shape ds, float* PC_R d, Shape as, const float* PC_R a, Shape bs, const float* PC_R b) {
    const i32 C = ds.c;
    for (i32 i = 0; i < ds.b; ++i) {
        float* dp = d + usize(i) * usize(ds.r) * usize(C);
        const usize ia = as.b == 1 ? 0 : usize(i), ib = bs.b == 1 ? 0 : usize(i);
        std::memcpy(dp, a + ia * usize(as.r) * usize(C), usize(as.r * C) * sizeof(float));
        std::memcpy(dp + usize(as.r) * usize(C), b + ib * usize(bs.r) * usize(C),
                    usize(bs.r * C) * sizeof(float));
    }
}

// v1 语义（pcnet/core.py::_shift）：dst[k]=src[k+1]，末行 dst[K−1] = −0.1·src[K−1]。
void shift(Shape ds, float* PC_R d, Shape as, const float* PC_R a) {
    (void)as;
    const i32 K = ds.r, C = ds.c;
    for (i32 i = 0; i < ds.b; ++i) {
        const float* ap = a + usize(i) * usize(K) * usize(C);
        float* dp = d + usize(i) * usize(K) * usize(C);
        for (i32 k = 0; k + 1 < K; ++k)
            std::memcpy(dp + usize(k) * usize(C), ap + usize(k + 1) * usize(C), usize(C) * sizeof(float));
        std::memcpy(dp + usize(K - 1) * usize(C), ap + usize(K - 1) * usize(C), usize(C) * sizeof(float));
        for (i32 j = 0; j < C; ++j) dp[usize(K - 1) * usize(C) + usize(j)] *= -0.1f;
    }
}

// v1 executor.hpp::exec_p_update 逐字：两阶段、剪枝粘滞、无 lr、不除 B。
void p_update(Shape ds, float* PC_R d /*P*/, Shape ss, float* PC_R s /*S*/, Shape es, const float* PC_R e) {
    const usize n = usize(ds.plane()) * usize(ds.b);
    (void)ss; (void)es;
    for (usize i = 0; i < n; ++i) s[i] = s[i] + d[i] * d[i] * e[i] * e[i] - d[i];
    for (usize i = 0; i < n; ++i) {
        d[i] = 0.5f - 0.5f * std::tanh(s[i] - 1.f);
        if (d[i] <= 0.5f) d[i] = 0.f;
    }
}

// TANH_FAST：exp2 多项式 + (1−u)/(1+u)，|x|≤8 误差 ≤1e-6，|x|>8 饱和。
float tanh_fast1(float x) {
    if (x > 8.f) return 1.f;
    if (x < -8.f) return -1.f;
    const float ax = x < 0.f ? -x : x;
    const float t = ax * -2.8853900817779268f;   // −2·x·log2(e)
    const float n = std::floor(t + 0.5f);
    const float f = t - n;
    float p = 1.540350e-04f;
    p = p * f + 1.3333558e-03f;
    p = p * f + 9.6181289e-03f;
    p = p * f + 5.5504109e-02f;
    p = p * f + 2.4022651e-01f;
    p = p * f + 6.9314718e-01f;
    p = p * f + 1.f;
    const int ex = int(n);
    float u;
    if (ex < -126) u = 0.f;
    else {
        const std::uint32_t bits = std::uint32_t(127 + ex) << 23;
        float sc;
        std::memcpy(&sc, &bits, sizeof(sc));
        u = sc * p;
    }
    const float r = (1.f - u) / (1.f + u);
    return x < 0.f ? -r : r;
}

void tanh_fast(Shape ds, float* PC_R d, Shape as, const float* PC_R a) {
    const i32 P = ds.plane();
    for (i32 i = 0; i < ds.b; ++i) {
        float* dp = d + i * P;
        const float* ap = sp(a, as, i);
        for (i32 j = 0; j < P; ++j) dp[j] = tanh_fast1(ap[j]);
    }
}

inline void gemm_naive(float* d, const float* a, const float* b, i32 M, i32 N, i32 Kk, bool transA, bool transB, float beta);

// 单样本 gemm：B=1 时走这里，与 S0 的调用完全等价。
void gemm1(float* d, const float* a, const float* b, i32 M, i32 N, i32 Kk,
                  bool transA, bool transB, float beta) {
#ifdef PCML_USE_BLAS
    cblas_sgemm(CblasRowMajor, transA ? CblasTrans : CblasNoTrans,
                transB ? CblasTrans : CblasNoTrans, M, N, Kk, 1.f, a,
                transA ? M : Kk, b, transB ? Kk : N, beta, d, N);
#else
    (void)transA; (void)transB;
    gemm_naive(d, a, b, M, N, Kk, transA, transB, beta);
#endif
}

void set_kblas_min_work(std::int64_t w) { kBlasMinWork = w; }

std::int64_t blas_threshold() {
    if (kBlasMinWork >= 0) return kBlasMinWork;
    static const std::int64_t env = [] {
        const char* e = std::getenv("PC_BLAS_MIN_WORK");
        return (e && *e) ? std::strtoll(e, nullptr, 10) : std::int64_t(4096);
    }();
    return env;
}

bool use_blas(std::int64_t work) { return work >= blas_threshold(); }

void gemm_naive(float* d, const float* a, const float* b, i32 M, i32 N, i32 Kk,
                       bool transA, bool transB, float beta) {
    for (i32 m = 0; m < M; ++m)
        for (i32 n = 0; n < N; ++n) {
            float acc = beta == 0.f ? 0.f : d[usize(m) * usize(N) + usize(n)];
            for (i32 k = 0; k < Kk; ++k) {
                const float av = transA ? a[usize(k) * usize(M) + usize(m)]
                                        : a[usize(m) * usize(Kk) + usize(k)];
                const float bv = transB ? b[usize(n) * usize(Kk) + usize(k)]
                                        : b[usize(k) * usize(N) + usize(n)];
                acc += av * bv;
            }
            d[usize(m) * usize(N) + usize(n)] = acc;
        }
}

// d = a·b，行主序；transA/transB 表示对应操作数"转置后参与"。
// 批量语义：
//   * 全单样本（S==1）→ 与 S0 相同的单次 gemm；
//   * dst.b == 1 且源 b > 1 → 沿 batch 求和：逐样本调用，首样本 beta=0、之后 beta=1，
//     因此每个元素按 s 升序累加（不能合并成一次 sgemm：beta 只作用一次）；
//   * 右操作数共享且 A 不转置 → 把 (B,M,K) 看成 (B*M,K) 一次 sgemm（唯一可合并的形状）；
//   * 其余 → 逐样本调用。
void mm(Shape ds, float* d, Shape as, const float* a, Shape bs, const float* b,
               bool transA, bool transB, bool acc) {
    const i32 M = transA ? as.c : as.r;
    const i32 Kk = transA ? as.r : as.c;
    const i32 N = transB ? bs.r : bs.c;
    const i32 S = as.b > bs.b ? as.b : bs.b;
    const float b0 = acc ? 1.f : 0.f;
    if (S == 1 && ds.b == 1) {
        gemm1(d, a, b, M, N, Kk, transA, transB, b0);
        return;
    }
    if (ds.b == 1) {   // 沿 batch 求和
        // 优先形状：aᵀ·b 且两侧都按样本排布。恒等式
        //     Σ_s U_sᵀ W_s  =  [U_1; …; U_S]ᵀ · [W_1; …; W_S]
        // 样本主序堆叠后 batch 被吸收进收缩维（= S·K），只剩一次 gemm，不涉及 beta 累加。
        // 与「逐样本 gemm + 按 s 升序累加」语义等价，只是累加结合顺序不同——实测差 ≤6.3e-7，
        // 属容差级差异，不是语义差（研究侧 S2 确认意见 §1 已批准保留）。
        // 守卫不要放宽：bs.b == 1（共享权重）时结果变成 (Σ_s U_sᵀ)·W，不能吸收 batch；
        // transB 改变收缩布局，同样不能套这个变换。两者都必须落到下面的逐样本路径。
        // 这正是 p4e 的 dT 形状（K=2 或 1，M=64，N=32），逐样本调用会退化成 B 次微 gemm。
        if (transA && !transB && as.b == S && bs.b == S && as.r == bs.r) {
            const i32 Kt = S * as.r;
            const std::int64_t wk = std::int64_t(M) * N * Kt;
#ifdef PCML_USE_BLAS
            if (use_blas(wk)) {
                cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, M, N, Kt, 1.f, a, M,
                            b, N, b0, d, N);
                return;
            }
#endif
            gemm_naive(d, a, b, M, N, Kt, true, false, b0);
            return;
        }
        for (i32 i = 0; i < S; ++i)
            gemm1(d, sp(a, as, i), sp(b, bs, i), M, N, Kk, transA, transB, i == 0 ? b0 : 1.f);
        return;
    }
    if (!transA && bs.b == 1 && as.b == S && ds.b == S) {   // 合并
        const i32 Mt = S * M;
#ifdef PCML_USE_BLAS
        if (use_blas(std::int64_t(Mt) * N * Kk)) {
            cblas_sgemm(CblasRowMajor, CblasNoTrans, transB ? CblasTrans : CblasNoTrans,
                        Mt, N, Kk, 1.f, a, Kk, b, transB ? Kk : N, b0, d, N);
            return;
        }
#endif
        gemm_naive(d, a, b, Mt, N, Kk, false, transB, b0);
        return;
    }
    const std::int64_t work = std::int64_t(M) * N * Kk;
    for (i32 i = 0; i < ds.b; ++i) {
        float* dp = sp(d, ds, i);
        const float* ap = sp(a, as, i);
        const float* bp = sp(b, bs, i);
#ifdef PCML_USE_BLAS
        if (use_blas(work)) {
            gemm1(dp, ap, bp, M, N, Kk, transA, transB, b0);
            continue;
        }
#endif
        gemm_naive(dp, ap, bp, M, N, Kk, transA, transB, b0);
    }
}

}  // namespace kern

#define PC_KERNEL_ADAPTER(NAME, EXPR)                 \
    static void NAME(const ExecCtx& c) {              \
        const Op& o = *c.o;                           \
        (void)o;                                      \
        EXPR;                                         \
    }

PC_KERNEL_ADAPTER(k_clear, kern::clear(o.d.s, c.d))
PC_KERNEL_ADAPTER(k_copy, kern::copy_(o.d.s, c.d, o.a.s, c.a))
PC_KERNEL_ADAPTER(k_add, kern::add(o.d.s, c.d, o.a.s, c.a, o.b.s, c.b))
PC_KERNEL_ADAPTER(k_sub, kern::sub(o.d.s, c.d, o.a.s, c.a, o.b.s, c.b))
PC_KERNEL_ADAPTER(k_mul, kern::mul(o.d.s, c.d, o.a.s, c.a, o.b.s, c.b))
PC_KERNEL_ADAPTER(k_scale, kern::scale(o.d.s, c.d, o.a.s, c.a, o.scalar))
PC_KERNEL_ADAPTER(k_tanh, kern::tanh_(o.d.s, c.d, o.a.s, c.a))
PC_KERNEL_ADAPTER(k_tanh_fast, kern::tanh_fast(o.d.s, c.d, o.a.s, c.a))
PC_KERNEL_ADAPTER(k_one_minus_sq, kern::one_minus_sq(o.d.s, c.d, o.a.s, c.a))
PC_KERNEL_ADAPTER(k_clamp, kern::clamp(o.d.s, c.d, o.a.s, c.a, o.scalar))
PC_KERNEL_ADAPTER(k_axpy, kern::axpy(o.d.s, c.d, o.a.s, c.a, o.scalar))
PC_KERNEL_ADAPTER(k_sum_rows, kern::sum_rows(o.d.s, c.d, o.a.s, c.a, (o.flags & F_ACC) != 0))
PC_KERNEL_ADAPTER(k_extract_row, kern::extract_row(o.d.s, c.d, o.a.s, c.a, o.idx))
PC_KERNEL_ADAPTER(k_row_broadcast, kern::row_broadcast(o.d.s, c.d, o.a.s, c.a))
PC_KERNEL_ADAPTER(k_embed_row0, kern::embed_row0(o.d.s, c.d, o.a.s, c.a))
PC_KERNEL_ADAPTER(k_div, kern::div(o.d.s, c.d, o.a.s, c.a, o.b.s, c.b))
PC_KERNEL_ADAPTER(k_recip, kern::recip(o.d.s, c.d, o.a.s, c.a))
PC_KERNEL_ADAPTER(k_sigmoid, kern::sigmoid(o.d.s, c.d, o.a.s, c.a))
PC_KERNEL_ADAPTER(k_dsigmoid, kern::d_sigmoid(o.d.s, c.d, o.a.s, c.a))
PC_KERNEL_ADAPTER(k_d2tanh, kern::d2_tanh(o.d.s, c.d, o.a.s, c.a, o.b.s, c.b))
PC_KERNEL_ADAPTER(k_concat, kern::concat(o.d.s, c.d, o.a.s, c.a, o.b.s, c.b))
PC_KERNEL_ADAPTER(k_shift, kern::shift(o.d.s, c.d, o.a.s, c.a))
PC_KERNEL_ADAPTER(k_p_update, kern::p_update(o.d.s, c.d, o.a.s, const_cast<float*>(c.a), o.b.s, c.b))
PC_KERNEL_ADAPTER(k_mm_nn, kern::mm(o.d.s, c.d, o.a.s, c.a, o.b.s, c.b, false, false, (o.flags & F_ACC) != 0))
PC_KERNEL_ADAPTER(k_mm_tn, kern::mm(o.d.s, c.d, o.a.s, c.a, o.b.s, c.b, true, false, (o.flags & F_ACC) != 0))
PC_KERNEL_ADAPTER(k_mm_nt, kern::mm(o.d.s, c.d, o.a.s, c.a, o.b.s, c.b, false, true, (o.flags & F_ACC) != 0))
#undef PC_KERNEL_ADAPTER

KernelRegistry::KernelRegistry() {
    register_kernel(K::Clear, k_clear);
    register_kernel(K::Copy, k_copy);
    register_kernel(K::Add, k_add);
    register_kernel(K::Sub, k_sub);
    register_kernel(K::Mul, k_mul);
    register_kernel(K::Scale, k_scale);
    register_kernel(K::Tanh, k_tanh, k_tanh_fast);   // 唯一的 fast 变体
    register_kernel(K::OneMinusSq, k_one_minus_sq);
    register_kernel(K::Clamp, k_clamp);
    register_kernel(K::Matmul, k_mm_nn);
    register_kernel(K::MatmulTA, k_mm_tn);
    register_kernel(K::MatmulTB, k_mm_nt);
    register_kernel(K::SumRows, k_sum_rows);
    register_kernel(K::AddScaled, k_axpy);
    register_kernel(K::ExtractRow, k_extract_row);
    register_kernel(K::RowBroadcast, k_row_broadcast);
    register_kernel(K::EmbedRow0, k_embed_row0);
    register_kernel(K::Div, k_div);
    register_kernel(K::Recip, k_recip);
    register_kernel(K::Sigmoid, k_sigmoid);
    register_kernel(K::DSigmoid, k_dsigmoid);
    register_kernel(K::D2Tanh, k_d2tanh);
    register_kernel(K::Concat, k_concat);
    register_kernel(K::Shift, k_shift);
    register_kernel(K::PUpdate, k_p_update);
    register_kernel(K::TanhFast, k_tanh_fast);       // 旧接口：显式 fast op
}

}  // namespace pcml
