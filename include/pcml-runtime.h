// include/pcml-runtime.h -- 运行时骨架（声明）：kernel 注册表 + allocator + backend
//
// 2026-12-11 头源分离：实现移到 src/pcml-runtime.cpp；kernel 适配器与注册表的构造在
// src/pcml-kernels.cpp（与 kern::* 同 TU，保证 kernel 仍能内联进适配器）。
// 设计目标（不改默认语义）：exec 不再是每个 op 一个 case，每个 (kind, variant) 在
// KernelRegistry 里解析成 kernel。新增 op 的步骤：
//   1) include/pcml-types.h 的 K 枚举 + kname()；2) include/pcml-program.h 的 builder + validate()；
//   3) include/pcml-kernels.h 声明 kern::xxx、src/pcml-kernels.cpp 实现并注册；
//   4) 单测/parity。
#pragma once

#include <cstddef>
#include <cstdint>

#include "pcml-types.h"

namespace pcml {

class Program;

enum KVariant : int { KV_EXACT = 0, KV_FAST = 1, KV_COUNT = 2 };
constexpr int kNumKernels = static_cast<int>(K::TanhFast) + 1;

// 一次 op 调用的参数包：地址 + 形状都由 Op 自带，kernel 只关心指针/标量。
struct ExecCtx {
    const Op* o = nullptr;
    float* d = nullptr;
    const float* a = nullptr;
    const float* b = nullptr;
    int variant = KV_EXACT;
};

using KernelFn = void (*)(const ExecCtx&);

// 每个 (kind, variant) 一个函数指针；variant=fast 但该 kind 没有 fast 实现时落回 exact。
// 表由 src/pcml-kernels.cpp 里的构造函数填充（进程级单例）。
class KernelRegistry {
public:
    static KernelRegistry& instance();

    // 注册一个 (kind, variant=exact/fast) -> kernel 的映射；fast 传 nullptr 表示没有快速实现。
    void register_kernel(K k, KernelFn exact, KernelFn fast = nullptr);

    // 查询：variant=KV_FAST 但该 kind 没有 fast 实现时退回 exact。
    KernelFn get(K k, int variant) const;

    // 该 kind 是否有快速实现（pc_s4_check 用它做变体切换对拍）。
    bool has_fast(K k) const;

private:
    KernelRegistry();

    KernelFn tab_[kNumKernels][KV_COUNT] = {};
};

// ── 分配器：arena 的分配从 Program 里抽出来（默认 64B 对齐）──
class Allocator {
public:
    virtual ~Allocator() = default;
    virtual void* allocate(usize bytes) = 0;
    virtual void deallocate(void* p) = 0;
};

class AlignedAllocator final : public Allocator {
public:
    explicit AlignedAllocator(usize align = 64);
    void* allocate(usize bytes) override;
    void deallocate(void* p) override;
    usize align() const;

private:
    usize align_ = 64;
};

// 进程级默认分配器（64B 对齐）。
Allocator& default_allocator();

// ── backend：supports / plan / compute 三段式（最小骨架）──
class Backend {
public:
    virtual ~Backend() = default;
    virtual const char* name() const = 0;
    virtual bool supports(K k, int variant) const = 0;
    virtual void plan(const Program& p) const = 0;
    virtual void compute(const ExecCtx& c) const = 0;
};

class CpuBackend : public Backend {
public:
    const char* name() const override;
    bool supports(K k, int variant) const override;
    void plan(const Program& p) const override;
    void compute(const ExecCtx& c) const override;
};

class BlasBackend final : public CpuBackend {
public:
    const char* name() const override;
};

const Backend& cpu_backend();
const Backend& blas_backend();
// 默认 backend：BLAS 可用时用 BlasBackend，否则 CpuBackend。
const Backend& default_backend();

}  // namespace pcml
