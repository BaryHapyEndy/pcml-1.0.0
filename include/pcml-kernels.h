// include/pcml-kernels.h -- 裸 kernel 声明（namespace kern）
//
// 2026-12-11 头源分离：实现移到 src/pcml-kernels.cpp（与 kernel 注册表同 TU，保证内联）；
// 本文件只留声明、PC_R（restrict）宏与 BLAS 阈值开关。
// 依赖：include/pcml-types.h + <cstdint>。
#pragma once

#include <cstdint>

#include "pcml-types.h"

namespace pcml {

// ───────────────────────────── 内核 ─────────────────────────────

namespace kern {

// 逐元素算子的指针参数互不重叠（同址只出现在少数 in-place add 上，逐元素无害）。
// 加 restrict 后 -O3 才能自动向量化：p4e 拓扑这一步约 2× 提速。
#if defined(__clang__) || defined(__GNUC__)
#define PC_R __restrict
#else
#define PC_R
#endif

const float* sp(const float* p, Shape s, i32 i);
float* sp(float* p, Shape s, i32 i);
void clear(Shape ds, float* d);
void copy_(Shape ds, float* PC_R d, Shape as, const float* PC_R a);
void add(Shape ds, float* PC_R d, Shape as, const float* PC_R a, Shape bs, const float* PC_R b);
void sub(Shape ds, float* PC_R d, Shape as, const float* PC_R a, Shape bs, const float* PC_R b);
void mul(Shape ds, float* PC_R d, Shape as, const float* PC_R a, Shape bs, const float* PC_R b);
void scale(Shape ds, float* PC_R d, Shape as, const float* PC_R a, float v);
void tanh_(Shape ds, float* PC_R d, Shape as, const float* PC_R a);
void one_minus_sq(Shape ds, float* PC_R d, Shape as, const float* PC_R a);
void clamp(Shape ds, float* PC_R d, Shape as, const float* PC_R a, float c);
void axpy(Shape ds, float* PC_R d, Shape as, const float* PC_R a, float v);
void sum_rows(Shape ds, float* d, Shape as, const float* a, bool acc);
void extract_row(Shape ds, float* PC_R d, Shape as, const float* PC_R a, i32 idx);
void row_broadcast(Shape ds, float* PC_R d, Shape as, const float* PC_R a);
void embed_row0(Shape ds, float* PC_R d, Shape as, const float* PC_R a);
void div(Shape ds, float* PC_R d, Shape as, const float* PC_R a, Shape bs, const float* PC_R b);
void recip(Shape ds, float* PC_R d, Shape as, const float* PC_R a);
void sigmoid(Shape ds, float* PC_R d, Shape as, const float* PC_R a);
void d_sigmoid(Shape ds, float* PC_R d, Shape as, const float* PC_R a);
void d2_tanh(Shape ds, float* PC_R d, Shape as, const float* PC_R a, Shape bs, const float* PC_R b);
void concat(Shape ds, float* PC_R d, Shape as, const float* PC_R a, Shape bs, const float* PC_R b);
void shift(Shape ds, float* PC_R d, Shape as, const float* PC_R a);
void p_update(Shape ds, float* PC_R d /*P*/, Shape ss, float* PC_R s /*S*/, Shape es, const float* PC_R e);
float tanh_fast1(float x);
void tanh_fast(Shape ds, float* PC_R d, Shape as, const float* PC_R a);
void gemm1(float* d, const float* a, const float* b, i32 M, i32 N, i32 Kk, bool transA, bool transB, float beta);
// S4：自适应阈值（替代 S1–S3 的固定 32768）。
// 依据是 S3b 的归因实验：32768 会把 B=8 unroll 里 8192-flop 的 per-sample gemm 误判成
// 「BLAS 不划算」，121 µs/步 → 35 µs/步（3.5×）。实测盈亏平衡远低于 8192：
//   * cblas_sgemm 单次固定开销 ~60–100 ns（Apple Accelerate）；
//   * 朴素循环 ~1.5 Gflop/s（标量、无向量化）；
// 取 4096 flop 作默认阈值，并按**每次调用的总工作量**判定（合并/求和路径已经把 B 吸收进
// M 或 K，per-sample 路径按单样本 M*N*K 判）。运行时可用 set_kblas_min_work() 或环境变量
// PC_BLAS_MIN_WORK 覆盖（诊断/回归用）；传 0 表示强制走 BLAS。
inline std::int64_t kBlasMinWork = -1; // <0：自适应；>=0：固定阈值覆盖
void set_kblas_min_work(std::int64_t w);
std::int64_t blas_threshold();
bool use_blas(std::int64_t work);
void gemm_naive(float* d, const float* a, const float* b, i32 M, i32 N, i32 Kk, bool transA, bool transB, float beta);
void mm(Shape ds, float* d, Shape as, const float* a, Shape bs, const float* b, bool transA, bool transB, bool acc);

}  // namespace kern

}  // namespace pcml
