// src/pcml-c.cpp -- pcml C ABI 的实现（薄包装，见 include/pcml-c.h 与设计文档）
//
// 关键：C++ 的形状失败路径是 shape_fail() -> std::abort()，C ABI 不能捕获。
// 因此这里在调用 Program 之前做全量预校验（张量 id/形状、op 形状、生命周期），
// 校验不过一律返回错误码，绝不把非法输入送进会 abort 的路径。
#include "../include/pcml-c.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <new>

#include "../include/pcml.h"

struct pcml_program {
    pcml::Program pr;
    bool reserved = false;
};

namespace {

thread_local char g_err[256];

int fail(int code, const char* msg) {
    std::snprintf(g_err, sizeof(g_err), "%s", msg);
    return code;
}
int ok() {
    g_err[0] = '\0';
    return PCML_OK;
}

pcml::Tens as_tens(const pcml_tensor& t) { return pcml::Tens{t.id, pcml::Shape{t.b, t.r, t.c}}; }

bool tensor_ok(const pcml_program* p, const pcml_tensor& t) {
    if (!p || t.id < 0 || pcml::usize(t.id) >= p->pr.layout().size()) return false;
    const pcml::Shape& s = p->pr.layout()[pcml::usize(t.id)].s;
    return s.b == t.b && s.r == t.r && s.c == t.c;
}

bool same_rc(const pcml_tensor& a, const pcml_tensor& b) { return a.r == b.r && a.c == b.c; }
bool phase_ok(int32_t ph) { return ph >= 0 && ph <= 2; }

int pre_op(pcml_program* p, const char* name, std::initializer_list<pcml_tensor> ts, int32_t phase) {
    if (!p) return fail(PCML_E_ARG, name);
    if (p->reserved) return fail(PCML_E_STATE, name);
    if (!phase_ok(phase)) return fail(PCML_E_ARG, name);
    for (const pcml_tensor& t : ts)
        if (!tensor_ok(p, t)) return fail(PCML_E_ARG, name);
    return PCML_OK;
}

int check_bound(const pcml_program* p, const char* name) {
    if (!p) return fail(PCML_E_ARG, name);
    if (!p->pr.bound()) return fail(PCML_E_NOT_BOUND, name);
    return PCML_OK;
}

}  // namespace

extern "C" {

const char* pcml_last_error(void) { return g_err; }

pcml_program* pcml_create(void) {
    pcml_program* p = new (std::nothrow) pcml_program();
    if (!p) fail(PCML_E_ARG, "pcml_create: 内存不足");
    return p;
}

void pcml_destroy(pcml_program* p) { delete p; }

int pcml_reserve(pcml_program* p, size_t align, int32_t reuse) {
    if (!p) return fail(PCML_E_ARG, "pcml_reserve: null program");
    if (p->reserved) return fail(PCML_E_STATE, "pcml_reserve: 已经 reserve 过（幂等请复用）");
    if (align < 4 || (align & (align - 1)) != 0) return fail(PCML_E_ARG, "pcml_reserve: align 必须是 >=4 的 2 的幂");
    p->pr.reserve(pcml::usize(align), reuse != 0);
    p->reserved = true;
    return ok();
}

int pcml_alloc(pcml_program* p) {
    if (!p) return fail(PCML_E_ARG, "pcml_alloc: null program");
    if (!p->reserved) return fail(PCML_E_STATE, "pcml_alloc: 先 reserve()");
    if (p->pr.bound()) return fail(PCML_E_STATE, "pcml_alloc: 已 alloc/bind（二者互斥）");
    p->pr.alloc();
    return ok();
}

int pcml_bind(pcml_program* p, float* mem, size_t bytes) {
    if (!p) return fail(PCML_E_ARG, "pcml_bind: null program");
    if (!p->reserved) return fail(PCML_E_STATE, "pcml_bind: 先 reserve()");
    if (p->pr.bound()) return fail(PCML_E_STATE, "pcml_bind: 已 alloc/bind（二者互斥）");
    if (!mem || bytes < p->pr.arena_bytes()) return fail(PCML_E_ARG, "pcml_bind: buffer 为 null 或小于 arena_bytes()");
    if (reinterpret_cast<uintptr_t>(mem) % 64 != 0) return fail(PCML_E_ARG, "pcml_bind: 起点必须 64B 对齐");
    p->pr.bind(mem, bytes);
    return ok();
}

int pcml_run(pcml_program* p, int32_t max_phase) {
    if (!p) return fail(PCML_E_ARG, "pcml_run: null program");
    if (!p->reserved || !p->pr.bound()) return fail(PCML_E_NOT_BOUND, "pcml_run: 先 reserve + alloc/bind");
    if (!phase_ok(max_phase)) return fail(PCML_E_ARG, "pcml_run: max_phase 必须在 [0,2]");
    p->pr.run(int(max_phase));
    return ok();
}

int pcml_state(pcml_program* p, const char* name, int32_t b, int32_t r, int32_t c, pcml_tensor* out) {
    if (!p || !name || !out) return fail(PCML_E_ARG, "pcml_state: null 参数");
    if (p->reserved) return fail(PCML_E_STATE, "pcml_state: reserve 后不能再构图");
    if (b < 1 || r < 0 || c < 0) return fail(PCML_E_SHAPE, "pcml_state: 需要 b>=1 且 r,c>=0");
    if (static_cast<int64_t>(b) * r * c > 0x7fffffffLL) return fail(PCML_E_SHAPE, "pcml_state: 元素数溢出 i32");
    const pcml::Tens t = p->pr.state(name, pcml::Shape{b, r, c});
    *out = pcml_tensor{t.id, b, r, c};
    return ok();
}

int pcml_temp(pcml_program* p, const char* name, int32_t b, int32_t r, int32_t c, pcml_tensor* out) {
    if (!p || !name || !out) return fail(PCML_E_ARG, "pcml_temp: null 参数");
    if (p->reserved) return fail(PCML_E_STATE, "pcml_temp: reserve 后不能再构图");
    if (b < 1 || r < 0 || c < 0) return fail(PCML_E_SHAPE, "pcml_temp: 需要 b>=1 且 r,c>=0");
    if (static_cast<int64_t>(b) * r * c > 0x7fffffffLL) return fail(PCML_E_SHAPE, "pcml_temp: 元素数溢出 i32");
    const pcml::Tens t = p->pr.temp(name, pcml::Shape{b, r, c});
    *out = pcml_tensor{t.id, b, r, c};
    return ok();
}

int pcml_clear(pcml_program* p, pcml_tensor d, int32_t phase) {
    int e = pre_op(p, "pcml_clear", {d}, phase);
    if (e) return e;
    p->pr.clear(as_tens(d), int(phase));
    return ok();
}

int pcml_copy(pcml_program* p, pcml_tensor a, pcml_tensor d, int32_t phase) {
    int e = pre_op(p, "pcml_copy", {a, d}, phase);
    if (e) return e;
    if (!same_rc(a, d)) return fail(PCML_E_SHAPE, "pcml_copy: r/c 不匹配");
    if (!(d.b == a.b || a.b == 1)) return fail(PCML_E_SHAPE, "pcml_copy: batch 不匹配");
    p->pr.copy(as_tens(a), as_tens(d), int(phase));
    return ok();
}

#define PCML_BINARY(fn, call)                                                               \
    int fn(pcml_program* p, pcml_tensor a, pcml_tensor b, pcml_tensor d, int32_t phase) {  \
        int e = pre_op(p, #fn, {a, b, d}, phase);                                           \
        if (e) return e;                                                                    \
        if (!same_rc(a, d) || !same_rc(b, d))                                               \
            return fail(PCML_E_SHAPE, #fn ": r/c 不匹配");                                  \
        if (!(a.b == b.b || a.b == 1 || b.b == 1))                                          \
            return fail(PCML_E_SHAPE, #fn ": batch 不兼容");                                \
        const int32_t s = a.b > b.b ? a.b : b.b;                                            \
        if (d.b != s) return fail(PCML_E_SHAPE, #fn ": dst.b 必须等于 max(a.b,b.b)");        \
        call;                                                                               \
        return ok();                                                                        \
    }

#define PCML_UNARY(fn, call)                                                          \
    int fn(pcml_program* p, pcml_tensor a, pcml_tensor d, int32_t phase) {            \
        int e = pre_op(p, #fn, {a, d}, phase);                                        \
        if (e) return e;                                                              \
        if (!same_rc(a, d)) return fail(PCML_E_SHAPE, #fn ": r/c 不匹配");            \
        if (!(d.b == a.b || (a.b == 1 && d.b > 1)))                                   \
            return fail(PCML_E_SHAPE, #fn ": batch 不匹配");                          \
        call;                                                                         \
        return ok();                                                                  \
    }

PCML_BINARY(pcml_add, p->pr.add(as_tens(a), as_tens(b), as_tens(d), int(phase)))
PCML_BINARY(pcml_sub, p->pr.sub(as_tens(a), as_tens(b), as_tens(d), int(phase)))
PCML_BINARY(pcml_mul, p->pr.mul(as_tens(a), as_tens(b), as_tens(d), int(phase)))
PCML_UNARY(pcml_tanh, p->pr.tanh(as_tens(a), as_tens(d), int(phase)))
PCML_UNARY(pcml_recip, p->pr.recip(as_tens(a), as_tens(d), int(phase)))

int pcml_mulc(pcml_program* p, float s, pcml_tensor a, pcml_tensor d, int32_t phase) {
    int e = pre_op(p, "pcml_mulc", {a, d}, phase);
    if (e) return e;
    if (!same_rc(a, d)) return fail(PCML_E_SHAPE, "pcml_mulc: r/c 不匹配");
    if (!(d.b == a.b || (a.b == 1 && d.b > 1))) return fail(PCML_E_SHAPE, "pcml_mulc: batch 不匹配");
    p->pr.mulc(s, as_tens(a), as_tens(d), int(phase));
    return ok();
}

int pcml_axpy(pcml_program* p, float s, pcml_tensor a, pcml_tensor d, int32_t phase) {
    int e = pre_op(p, "pcml_axpy", {a, d}, phase);
    if (e) return e;
    if (!same_rc(a, d)) return fail(PCML_E_SHAPE, "pcml_axpy: r/c 不匹配");
    // 与 Program::validate() 的 AddScaled 规则一致：允许等 batch 或沿 batch 归约
    // （d.b==1, a.b>1）。Program::unary 还放行 a.b==1 的广播，但 validate 会 abort，
    // 这里不放行广播，牺牲一点表达力换取「绝不 abort」。
    if (!(d.b == a.b || (d.b == 1 && a.b > 1))) return fail(PCML_E_SHAPE, "pcml_axpy: batch 不匹配");
    p->pr.axpy(s, as_tens(a), as_tens(d), int(phase));
    return ok();
}

int pcml_sum_rows(pcml_program* p, pcml_tensor a, pcml_tensor d, int32_t acc, int32_t phase) {
    int e = pre_op(p, "pcml_sum_rows", {a, d}, phase);
    if (e) return e;
    if (d.r != 1 || d.c != a.c) return fail(PCML_E_SHAPE, "pcml_sum_rows: dst 必须是 1×C");
    if (!(d.b == a.b || (d.b == 1 && a.b > 1))) return fail(PCML_E_SHAPE, "pcml_sum_rows: batch 不匹配");
    p->pr.sum_rows(as_tens(a), as_tens(d), acc != 0, int(phase));
    return ok();
}

#define PCML_MATMUL(fn, call, cond, msg)                                           \
    int fn(pcml_program* p, pcml_tensor a, pcml_tensor b, pcml_tensor d, int32_t acc, \
           int32_t phase) {                                                            \
        int e = pre_op(p, #fn, {a, b, d}, phase);                                      \
        if (e) return e;                                                               \
        if (!(cond)) return fail(PCML_E_SHAPE, #fn ": " msg);                          \
        const int32_t s = a.b > b.b ? a.b : b.b;                                       \
        if (!(a.b == b.b || a.b == 1 || b.b == 1))                                     \
            return fail(PCML_E_SHAPE, #fn ": batch 不兼容");                           \
        if (!(d.b == s || (d.b == 1 && s > 1)))                                        \
            return fail(PCML_E_SHAPE, #fn ": dst.b 不匹配");                           \
        call;                                                                          \
        return ok();                                                                   \
    }

PCML_MATMUL(pcml_mm, p->pr.mm(as_tens(a), as_tens(b), as_tens(d), acc != 0, int(phase)),
            b.r == a.c && d.r == a.r && d.c == b.c, "形状必须是 (M×K)(K×N)->(M×N)")
PCML_MATMUL(pcml_mmta, p->pr.mmta(as_tens(a), as_tens(b), as_tens(d), acc != 0, int(phase)),
            b.r == a.r && d.r == a.c && d.c == b.c, "形状必须是 (K×M)^T(K×N)->(M×N)")
PCML_MATMUL(pcml_mmtb, p->pr.mmtb(as_tens(a), as_tens(b), as_tens(d), acc != 0, int(phase)),
            b.c == a.c && d.r == a.r && d.c == b.r, "形状必须是 (M×K)(N×K)^T->(M×N)")

int pcml_get_ptr(pcml_program* p, pcml_tensor t, float** out) {
    if (!p || !out || !tensor_ok(p, t))
        return fail(PCML_E_ARG, "pcml_get_ptr: 坏张量（必须由 pcml_state/pcml_temp 返回）");
    if (!p->pr.bound()) return fail(PCML_E_NOT_BOUND, "pcml_get_ptr: 先 reserve + alloc/bind");
    *out = p->pr.ptr(as_tens(t));
    return ok();
}

float* pcml_ptr(pcml_program* p, pcml_tensor t) {
    float* data = nullptr;
    if (pcml_get_ptr(p, t, &data) != PCML_OK) return nullptr;
    return data;
}

int pcml_tensor_n(const pcml_program* p, pcml_tensor t, int32_t* n) {
    if (!p || !n || !tensor_ok(p, t)) return fail(PCML_E_ARG, "pcml_tensor_n: 参数错误");
    *n = t.b * t.r * t.c;
    return ok();
}

int pcml_fill(pcml_program* p, pcml_tensor t, float v) {
    if (!p || !tensor_ok(p, t)) return fail(PCML_E_ARG, "pcml_fill: 坏张量");
    int e = check_bound(p, "pcml_fill");
    if (e) return e;
    p->pr.fill(as_tens(t), v);
    return ok();
}

int pcml_fill_uniform(pcml_program* p, pcml_tensor t, float lo, float hi) {
    if (!p || !tensor_ok(p, t)) return fail(PCML_E_ARG, "pcml_fill_uniform: 坏张量");
    int e = check_bound(p, "pcml_fill_uniform");
    if (e) return e;
    p->pr.fill_uniform(as_tens(t), lo, hi);
    return ok();
}

int pcml_read(pcml_program* p, pcml_tensor t, float* dst) {
    if (!p || !tensor_ok(p, t) || !dst) return fail(PCML_E_ARG, "pcml_read: 参数错误");
    int e = check_bound(p, "pcml_read");
    if (e) return e;
    std::memcpy(dst, p->pr.ptr(as_tens(t)), size_t(t.b) * size_t(t.r) * size_t(t.c) * sizeof(float));
    return ok();
}

size_t pcml_arena_bytes(const pcml_program* p) { return p ? p->pr.arena_bytes() : 0; }
size_t pcml_num_ops(const pcml_program* p) { return p ? p->pr.num_ops() : 0; }
const char* pcml_backend_name(const pcml_program* p) { return p ? p->pr.backend_name() : ""; }

}  // extern "C"
