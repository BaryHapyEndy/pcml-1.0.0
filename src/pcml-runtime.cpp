// src/pcml-runtime.cpp -- 运行时骨架实现（kernel 注册表 + allocator + backend）
//
// 2026-12-11 头源分离：从 旧的单头引擎 搬来（纯搬移，无逻辑改动）。
#include "../include/pcml-runtime.h"

#include <cstdlib>
#include <new>

namespace pcml {

KernelRegistry& KernelRegistry::instance() {
    static KernelRegistry r;
    return r;
}

void KernelRegistry::register_kernel(K k, KernelFn exact, KernelFn fast) {
    tab_[static_cast<usize>(k)][KV_EXACT] = exact;
    tab_[static_cast<usize>(k)][KV_FAST] = fast;
}

// variant=fast 但该 op 没有 fast 实现时落回 exact（不是错误）。
KernelFn KernelRegistry::get(K k, int variant) const {
    const KernelFn* row = tab_[static_cast<usize>(k)];
    if (variant == KV_FAST && row[KV_FAST]) return row[KV_FAST];
    return row[KV_EXACT];
}

bool KernelRegistry::has_fast(K k) const {
    return tab_[static_cast<usize>(k)][KV_FAST] != nullptr;
}

// ── 分配器 ──
AlignedAllocator::AlignedAllocator(usize align) : align_(align) {}

void* AlignedAllocator::allocate(usize bytes) {
    void* m = nullptr;
    if (posix_memalign(&m, align_, bytes ? bytes : align_) != 0 || m == nullptr) throw std::bad_alloc();
    return m;
}

void AlignedAllocator::deallocate(void* p) { std::free(p); }

usize AlignedAllocator::align() const { return align_; }

Allocator& default_allocator() {
    static AlignedAllocator a(64);
    return a;
}

// ── backend ──
const char* CpuBackend::name() const { return "cpu"; }

bool CpuBackend::supports(K k, int variant) const {
    return KernelRegistry::instance().get(k, variant) != nullptr;
}

void CpuBackend::compute(const ExecCtx& c) const {
    KernelFn f = KernelRegistry::instance().get(c.o->k, c.variant);
    require(f != nullptr, "backend: unsupported op");
    f(c);
}

const char* BlasBackend::name() const {
#ifdef PCML_USE_BLAS
    return "cpu+blas";
#else
    return "cpu (no-blas build)";
#endif
}

const Backend& cpu_backend() {
    static CpuBackend b;
    return b;
}

const Backend& blas_backend() {
    static BlasBackend b;
    return b;
}

const Backend& default_backend() {
#ifdef PCML_USE_BLAS
    return blas_backend();
#else
    return cpu_backend();
#endif
}

}  // namespace pcml
