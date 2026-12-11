// include/pcml-types.h -- 词汇表层：别名 / Shape / Tens / Op / K / 相位 / 校验失败路径
//
// 从 pc-studio 的单头引擎拆出（2026-12-10，纯搬移，无逻辑改动）；2026-12-11 头源分离，
// pcml 独立化后位于 include/pcml-types.h。
// 依赖：无（只用标准库 <cstddef>/<cstdint>/<cstdio>/<cstdlib>）。
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace pcml {

using i32 = std::int32_t;
using u32 = std::uint32_t;
using usize = std::size_t;

inline usize align_up(usize v, usize a) { return (v + a - 1) / a * a; }

// ── 形状 ────────────────────────────────────────────────────
// b 是 batch 维（默认 1），r×c 是样本内维度；plane() 是一个样本的 float 数。
struct Shape {
    i32 b = 1, r = 0, c = 0;
    i32 plane() const { return r * c; }
    i32 n() const { return b * plane(); }
    usize bytes() const { return usize(n()) * sizeof(float); }
    usize plane_bytes() const { return usize(plane()) * sizeof(float); }
    bool operator==(const Shape& o) const { return b == o.b && r == o.r && c == o.c; }
    bool operator!=(const Shape& o) const { return !(*this == o); }
};
constexpr Shape sh(i32 r, i32 c) { return Shape{1, r, c}; }
constexpr Shape shb(i32 b, i32 r, i32 c) { return Shape{b, r, c}; }

// ── 失败路径：形状错误必须是"响"，不能是"静默算错" ──────────
[[noreturn]] inline void shape_fail(const char* msg) {
    std::fprintf(stderr, "pc: invalid program: %s\n", msg);
    std::abort();
}
inline void require(bool ok, const char* msg) {
    if (!ok) shape_fail(msg);
}
inline void check_shape(Shape s) {
    require(s.b >= 1 && s.r >= 0 && s.c >= 0, "shape has negative extent or b < 1");
    require(std::int64_t(s.b) * s.r * s.c <= std::int64_t(0x7fffffff),
            "shape element count overflows i32");
}

enum class K : std::uint16_t {
    Clear, Copy, Add, Sub, Mul, Scale,
    Tanh, OneMinusSq, Clamp,
    Matmul, MatmulTA, MatmulTB,
    SumRows, AddScaled,
    // S3b：预测编码专用算子
    ExtractRow, RowBroadcast, EmbedRow0,
    Div, Recip, Sigmoid, DSigmoid, D2Tanh,
    Concat, Shift, PUpdate, TanhFast,
};

// 执行相位：同一步内先算预测/误差，再更新状态，最后更新权重。
enum : int { PH_PREDICT = 0, PH_INFER = 1, PH_LEARN = 2 };
enum : std::uint8_t { F_ACC = 1 };

inline const char* kname(K k) {
    switch (k) {
        case K::Clear: return "CLEAR";
        case K::Copy: return "COPY";
        case K::Add: return "ADD";
        case K::Sub: return "SUB";
        case K::Mul: return "MUL";
        case K::Scale: return "SCALE";
        case K::Tanh: return "TANH";
        case K::OneMinusSq: return "ONE_MINUS_SQ";
        case K::Clamp: return "CLAMP";
        case K::Matmul: return "MATMUL_NN";
        case K::MatmulTA: return "MATMUL_TN";
        case K::MatmulTB: return "MATMUL_NT";
        case K::SumRows: return "SUM_ROWS";
        case K::AddScaled: return "AXPY";
        case K::ExtractRow: return "EXTRACT_ROW";
        case K::RowBroadcast: return "ROW_BROADCAST";
        case K::EmbedRow0: return "EMBED_ROW0";
        case K::Div: return "DIV";
        case K::Recip: return "RECIP";
        case K::Sigmoid: return "SIGMOID";
        case K::DSigmoid: return "D_SIGMOID";
        case K::D2Tanh: return "D2_TANH";
        case K::Concat: return "CONCAT";
        case K::Shift: return "SHIFT";
        case K::PUpdate: return "P_UPDATE";
        case K::TanhFast: return "TANH_FAST";
    }
    return "?";
}

struct Tens {
    i32 id = -1;
    Shape s;
};

struct Op {
    K k = K::Copy;
    Tens a, b, d;
    float scalar = 0.f;
    std::uint8_t flags = 0;
    int phase = PH_PREDICT;
    i32 idx = 0;   // EXTRACT_ROW 的行号（其余 op 用不到）
};

}  // namespace pcml
