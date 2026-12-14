// include/pcml-c.h -- pcml 的 C ABI（F1：研究侧 Python ctypes 桥）
//
// 设计见 docs/OptimizationSide/pcml-CABI-设计.md。原则：
//   * 纯 C（C99 头，extern "C"），无第三方依赖；
//   * 薄包装：语义与 C++ pcml::Program 一一对应；
//   * 错误路径不 abort：C 层先做全量预校验，失败返回错误码 + 线程本地错误串。
//
// 生命周期顺序：create → state/temp/op* → reserve → alloc 或 bind → run → destroy。
// 线程：同一 pcml_program 非线程安全；多线程各自 create。
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* v2（0.3.0，纯追加）：在 v1 的 12 个图算子上加 pcml_recip。 */
#define PCML_C_API_VERSION 2

typedef struct pcml_program pcml_program;

/* 张量值句柄：只能由 pcml_state()/pcml_temp() 返回，原样传回。
 * 句柄不携带 program 归属：跨 program 传张量属未定义行为（不报错，可能读写错位置）；
 * 需要隔离应等 ABI 升级（未冻结）。 */
typedef struct {
    int32_t id;
    int32_t b, r, c;
} pcml_tensor;

enum {
    PCML_OK = 0,
    PCML_E_ARG = 1,        /* 空参 / 坏 id / 坏 name */
    PCML_E_SHAPE = 2,      /* 形状或 batch 不匹配 */
    PCML_E_STATE = 3,      /* 生命周期顺序错误（如 reserve 后构图） */
    PCML_E_NOT_BOUND = 4,  /* 未 alloc/bind 就 ptr/run */
    PCML_E_BACKEND = 5     /* 后端不支持该 op */
};

/* 同一线程最近一次失败的文本；指针在下一次 C ABI 调用前有效 */
const char* pcml_last_error(void);

/* ── 生命周期 ───────────────────────────────────────────── */
pcml_program* pcml_create(void);
void pcml_destroy(pcml_program* p);
int pcml_reserve(pcml_program* p, size_t align, int32_t reuse);
int pcml_alloc(pcml_program* p);
int pcml_bind(pcml_program* p, float* mem, size_t bytes);
int pcml_run(pcml_program* p, int32_t max_phase); /* 0=predict 1=infer 2=learn */

/* ── 构图（reserve 之前） ───────────────────────────────── */
int pcml_state(pcml_program* p, const char* name, int32_t b, int32_t r, int32_t c,
               pcml_tensor* out);
int pcml_temp(pcml_program* p, const char* name, int32_t b, int32_t r, int32_t c,
              pcml_tensor* out);
int pcml_clear(pcml_program* p, pcml_tensor d, int32_t phase);
int pcml_copy(pcml_program* p, pcml_tensor a, pcml_tensor d, int32_t phase);
int pcml_add(pcml_program* p, pcml_tensor a, pcml_tensor b, pcml_tensor d, int32_t phase);
int pcml_sub(pcml_program* p, pcml_tensor a, pcml_tensor b, pcml_tensor d, int32_t phase);
int pcml_mul(pcml_program* p, pcml_tensor a, pcml_tensor b, pcml_tensor d, int32_t phase);
int pcml_mulc(pcml_program* p, float s, pcml_tensor a, pcml_tensor d, int32_t phase);
int pcml_tanh(pcml_program* p, pcml_tensor a, pcml_tensor d, int32_t phase);
int pcml_recip(pcml_program* p, pcml_tensor a, pcml_tensor d, int32_t phase);
int pcml_axpy(pcml_program* p, float s, pcml_tensor a, pcml_tensor d, int32_t phase);
int pcml_sum_rows(pcml_program* p, pcml_tensor a, pcml_tensor d, int32_t acc, int32_t phase);
int pcml_mm(pcml_program* p, pcml_tensor a, pcml_tensor b, pcml_tensor d, int32_t acc,
            int32_t phase);
int pcml_mmta(pcml_program* p, pcml_tensor a, pcml_tensor b, pcml_tensor d, int32_t acc,
              int32_t phase);
int pcml_mmtb(pcml_program* p, pcml_tensor a, pcml_tensor b, pcml_tensor d, int32_t acc,
              int32_t phase);

/* ── 数据（reserve + alloc/bind 之后） ──────────────────── */
/* 成功返回数据指针；失败返回 NULL——错误码请改用 pcml_get_ptr 取。 */
float* pcml_ptr(pcml_program* p, pcml_tensor t);
/* 带错误码的取指针：成功 *out = 数据，失败返回错误码。 */
int pcml_get_ptr(pcml_program* p, pcml_tensor t, float** out);
int pcml_tensor_n(const pcml_program* p, pcml_tensor t, int32_t* n);
int pcml_fill(pcml_program* p, pcml_tensor t, float v);
int pcml_fill_uniform(pcml_program* p, pcml_tensor t, float lo, float hi);
int pcml_read(pcml_program* p, pcml_tensor t, float* dst); /* dst 至少 n 个 float */

/* ── 查询 ───────────────────────────────────────────────── */
size_t pcml_arena_bytes(const pcml_program* p);
size_t pcml_num_ops(const pcml_program* p);
const char* pcml_backend_name(const pcml_program* p);

#ifdef __cplusplus
}
#endif
