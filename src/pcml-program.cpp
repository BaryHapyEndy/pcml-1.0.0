// src/pcml-program.cpp -- Program 实现（从 include/pcml-program.h 搬来，纯搬移）
//
// 2026-12-11 头源分离：类体内联定义与类外 inline 实现都移到这里；头文件只留声明，
// 公开 API 与语义不变。
#include "../include/pcml-program.h"

namespace pcml {

Tens Program::state(const std::string& name, Shape s) {
    check_shape(s);
    Tens t;
    t.id = i32(layout_.size());
    t.s = s;
    layout_.push_back(Entry{name, s, 0, true, -1, -1});
    states_.push_back(t);
    return t;
}

Tens Program::temp(const std::string& name, Shape s) {
    check_shape(s);
    Tens t;
    t.id = i32(layout_.size());
    t.s = s;
    layout_.push_back(Entry{name, s, 0, false, -1, -1});
    temps_.push_back(t);
    return t;
}

void Program::clear(Tens d, int ph) { ops_.push_back(Op{K::Clear, {}, {}, d, 0.f, 0, ph}); }

void Program::copy(Tens a, Tens d, int ph) {
    require(as_rc(a.s) == as_rc(d.s), "copy: r/c mismatch");
    require(a.s.b == d.s.b || a.s.b == 1, "copy: bad batch broadcast");
    ops_.push_back(Op{K::Copy, a, {}, d, 0.f, 0, ph});
}

void Program::add(Tens a, Tens b, Tens d, int ph) { binary(K::Add, a, b, d, 0.f, ph); }

void Program::sub(Tens a, Tens b, Tens d, int ph) { binary(K::Sub, a, b, d, 0.f, ph); }

void Program::mul(Tens a, Tens b, Tens d, int ph) { binary(K::Mul, a, b, d, 0.f, ph); }

void Program::mulc(float s, Tens a, Tens d, int ph) { unary(K::Scale, a, d, s, ph); }

void Program::tanh(Tens a, Tens d, int ph) { unary(K::Tanh, a, d, 0.f, ph); }

void Program::one_minus_sq(Tens a, Tens d, int ph) { unary(K::OneMinusSq, a, d, 0.f, ph); }

void Program::clamp(Tens a, Tens d, float c, int ph) { unary(K::Clamp, a, d, c, ph); }

void Program::axpy(float s, Tens a, Tens d, int ph) { unary(K::AddScaled, a, d, s, ph); }

void Program::sum_rows(Tens a, Tens d, bool acc, int ph) {
    require(d.s.r == 1 && d.s.c == a.s.c, "sum_rows: dst must be 1×C");
    require(d.s.b == a.s.b || (d.s.b == 1 && a.s.b > 1), "sum_rows: bad batch");
    ops_.push_back(Op{K::SumRows, a, {}, d, 0.f, acc ? std::uint8_t(F_ACC) : std::uint8_t(0), ph});
}

void Program::extract_row(Tens a, Tens d, int idx, int ph) {
    require(a.s.r >= 1 && idx >= 0 && idx < a.s.r, "extract_row: idx 越界");
    require(d.s.r == 1 && d.s.c == a.s.c, "extract_row: dst 必须是 1×C");
    require(d.s.b == a.s.b, "extract_row: batch 必须相同（不规约）");
    ops_.push_back(Op{K::ExtractRow, a, {}, d, 0.f, 0, ph, idx});
}

void Program::row_broadcast(Tens a, Tens d, int ph) {
    require(a.s.r == 1 && a.s.c == d.s.c, "row_broadcast: src 必须是 1×C");
    require(d.s.b == a.s.b || (a.s.b == 1 && d.s.b > 1), "row_broadcast: bad batch");
    ops_.push_back(Op{K::RowBroadcast, a, {}, d, 0.f, 0, ph});
}

void Program::embed_row0(Tens a, Tens d, int ph) {
    require(a.s.r == 1 && a.s.c == d.s.c && d.s.r >= 1, "embed_row0: src 1×C → K×C");
    require(d.s.b == a.s.b || (a.s.b == 1 && d.s.b > 1), "embed_row0: bad batch");
    ops_.push_back(Op{K::EmbedRow0, a, {}, d, 0.f, 0, ph});
}

void Program::div(Tens a, Tens b, Tens d, int ph) { binary(K::Div, a, b, d, 0.f, ph); }

void Program::recip(Tens a, Tens d, int ph) { unary(K::Recip, a, d, 0.f, ph); }

void Program::sigmoid(Tens a, Tens d, int ph) { unary(K::Sigmoid, a, d, 0.f, ph); }

void Program::d_sigmoid(Tens a, Tens d, int ph) { unary(K::DSigmoid, a, d, 0.f, ph); }

void Program::d2_tanh(Tens t, Tens s, Tens d, int ph) { binary(K::D2Tanh, t, s, d, 0.f, ph); }

void Program::concat(Tens a, Tens b, Tens d, int ph) {
    require(a.s.c == b.s.c && d.s.c == a.s.c, "concat: 列数必须相同");
    require(d.s.r == a.s.r + b.s.r, "concat: 行数必须相加");
    require(d.s.b == (a.s.b > b.s.b ? a.s.b : b.s.b) && (a.s.b == d.s.b || a.s.b == 1) &&
                (b.s.b == d.s.b || b.s.b == 1), "concat: batch 必须相同");
    ops_.push_back(Op{K::Concat, a, b, d, 0.f, 0, ph});
}

void Program::shift(Tens a, Tens d, int ph) {
    require(as_rc(a.s) == as_rc(d.s) && d.s.b == a.s.b, "shift: 形状/batch 必须相同");
    require(a.s.r >= 1, "shift: 至少一行");
    ops_.push_back(Op{K::Shift, a, {}, d, 0.f, 0, ph});
}

void Program::p_update(Tens s, Tens e, Tens p, int ph) {
    require(as_rc(s.s) == as_rc(p.s) && as_rc(e.s) == as_rc(p.s), "p_update: 形状必须相同");
    require(p.s.b == s.s.b && e.s.b == s.s.b, "p_update: 三个 b 必须相同（不规约）");
    ops_.push_back(Op{K::PUpdate, s, e, p, 0.f, 0, ph});
}

void Program::tanh_fast(Tens a, Tens d, int ph) { unary(K::TanhFast, a, d, 0.f, ph); }

void Program::mm(Tens a, Tens b, Tens d, bool acc, int ph) {
    require(b.s.r == a.s.c, "mm: inner dims must agree");
    require(d.s.r == a.s.r && d.s.c == b.s.c, "mm: dst must be M×N");
    batch_of(a, b, d, "mm");
    ops_.push_back(Op{K::Matmul, a, b, d, 0.f, acc ? std::uint8_t(F_ACC) : std::uint8_t(0), ph});
}

void Program::mmta(Tens a, Tens b, Tens d, bool acc, int ph) {
    require(b.s.r == a.s.r, "mmta: inner dims must agree");
    require(d.s.r == a.s.c && d.s.c == b.s.c, "mmta: dst must be M×N");
    batch_of(a, b, d, "mmta");
    ops_.push_back(Op{K::MatmulTA, a, b, d, 0.f, acc ? std::uint8_t(F_ACC) : std::uint8_t(0), ph});
}

void Program::mmtb(Tens a, Tens b, Tens d, bool acc, int ph) {
    require(b.s.c == a.s.c, "mmtb: inner dims must agree");
    require(d.s.r == a.s.r && d.s.c == b.s.r, "mmtb: dst must be M×N");
    batch_of(a, b, d, "mmtb");
    ops_.push_back(Op{K::MatmulTB, a, b, d, 0.f, acc ? std::uint8_t(F_ACC) : std::uint8_t(0), ph});
}

void Program::plan(usize align, bool reuse) {
    reserve(align, reuse);
    alloc();
}

void Program::run(int max_phase) { run_impl(max_phase, nullptr); }

void Program::run_profiled(int max_phase, double* per_op_us) { run_impl(max_phase, per_op_us); }

void Program::set_variant(int v) { require(v >= 0 && v < KV_COUNT, "set_variant: 0=exact, 1=fast"); variant_ = v; }

int Program::variant()const { return variant_; }

const Backend* Program::backend()const { return backend_; }

const char* Program::backend_name()const { return backend_->name(); }

bool Program::planned()const { return reserved_; }

bool Program::bound()const { return bound_; }

usize Program::bytes()const { return total_; }

usize Program::arena_bytes()const { return total_; }

float* Program::data() { return base_; }

usize Program::state_bytes()const { return state_bytes_; }

usize Program::temp_bytes()const { return temp_bytes_; }

usize Program::num_ops()const { return ops_.size(); }

usize Program::traffic_bytes()const {
    usize t = 0;
    for (const Op& o : ops_) {
        if (o.d.id >= 0) t += o.d.s.bytes();
        if (o.a.id >= 0) t += o.a.s.bytes();
        if (o.b.id >= 0) t += o.b.s.bytes();
    }
    return t;
}

const std::vector<Op>& Program::ops()const { return ops_; }

const std::vector<Program::Entry>& Program::layout()const { return layout_; }

float* Program::ptr(Tens t) {
    assert(t.id >= 0 && bound_ && "先 reserve() + alloc()/bind()");
    return base_ + layout_[usize(t.id)].off / sizeof(float);
}

const char* Program::name(Tens t)const { return layout_[usize(t.id)].name.c_str(); }

void Program::seed(u32 s) { rng_.seed(s); }

u32 Program::next_u32() { return rng_(); }

float Program::next_uniform(float lo, float hi) {
    const double u = static_cast<double>(rng_()) / 4294967296.0;
    return static_cast<float>(lo + double(hi - lo) * u);
}

void Program::fill_uniform(Tens t, float lo, float hi) {
    float* p = ptr(t);
    for (i32 i = 0; i < t.s.n(); ++i) p[i] = next_uniform(lo, hi);
}

void Program::fill(Tens t, float v) {
    float* p = ptr(t);
    for (i32 i = 0; i < t.s.n(); ++i) p[i] = v;
}

void Program::fill_sample(Tens t, i32 s, const float* src) {
    require(s >= 0 && s < t.s.b, "fill_sample: sample out of range");
    std::memcpy(ptr(t) + usize(s) * usize(t.s.plane()), src, t.s.plane_bytes());
}

void Program::read_sample(Tens t, i32 s, float* dst) {
    require(s >= 0 && s < t.s.b, "read_sample: sample out of range");
    std::memcpy(dst, ptr(t) + usize(s) * usize(t.s.plane()), t.s.plane_bytes());
}

void Program::replicate_init(Tens t) {
    float* p = ptr(t);
    const usize pb = t.s.plane_bytes();
    for (i32 s = 1; s < t.s.b; ++s) std::memcpy(p + usize(s) * usize(t.s.plane()), p, pb);
}

std::vector<float> Program::read(Tens t) {
    const float* p = ptr(t);
    return std::vector<float>(p, p + t.s.n());
}

Shape Program::as_rc(Shape s) { return Shape{1, s.r, s.c}; }

void Program::batch_of(const Tens& a, const Tens& b, const Tens& d, const char* what) {
    const i32 S = a.s.b > b.s.b ? a.s.b : b.s.b;
    require(a.s.b == b.s.b || a.s.b == 1 || b.s.b == 1, "matmul: batch dims incompatible");
    require(d.s.b == S || (d.s.b == 1 && S > 1), "matmul: bad dst batch");
    (void)what;
}

void Program::binary(K k, Tens a, Tens b, Tens d, float s, int ph) {
    require(as_rc(a.s) == as_rc(d.s) && as_rc(b.s) == as_rc(d.s), "binary: r/c mismatch");
    const i32 S = a.s.b > b.s.b ? a.s.b : b.s.b;
    require(d.s.b == S, "binary: dst.b must equal max(a.b, b.b)");
    ops_.push_back(Op{k, a, b, d, s, 0, ph});
}

void Program::unary(K k, Tens a, Tens d, float s, int ph) {
    require(as_rc(a.s) == as_rc(d.s), "unary: r/c mismatch");
    // AddScaled 额外允许 dst.b==1 && a.b>1：那是沿 batch 求和（与 sum_rows/mm 同一规则）
    require(d.s.b == a.s.b || (a.s.b == 1 && d.s.b > 1) ||
                (k == K::AddScaled && d.s.b == 1 && a.s.b > 1),
            "unary: bad batch");
    ops_.push_back(Op{k, a, {}, d, s, 0, ph});
}

double Program::now_us() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::micro>(clock::now().time_since_epoch()).count();
}

Program::~Program() {
    if (owns_mem_) allocator_->deallocate(arena_mem_);
}



// plan() 前的形状校验：batch 广播/规约的合法性全部在这里定死。
void Program::validate() const {
    for (const Op& o : ops_) {
        const Shape& ds = o.d.s;
        const Shape& as = o.a.s;
        const Shape& bs = o.b.s;
        const i32 smax = as.b > bs.b ? as.b : bs.b;
        switch (o.k) {
            case K::Clear:
                break;
            case K::Copy:
            case K::Scale:
            case K::Tanh:
            case K::OneMinusSq:
            case K::Clamp:
                require(as_rc(as) == as_rc(ds), "unary: r/c mismatch");
                require(ds.b == as.b || (as.b == 1 && ds.b > 1), "unary: bad batch");
                break;
            case K::Add:
            case K::Sub:
            case K::Mul:
                require(as_rc(as) == as_rc(ds) && as_rc(bs) == as_rc(ds), "binary: r/c mismatch");
                require(ds.b == smax, "binary: dst.b must equal max(a.b, b.b)");
                break;
            case K::SumRows:
                require(ds.r == 1 && ds.c == as.c, "sum_rows: dst must be 1×C");
                require(ds.b == as.b || (ds.b == 1 && as.b > 1), "sum_rows: bad batch");
                break;
            case K::AddScaled:
                require(as_rc(as) == as_rc(ds), "axpy: r/c mismatch");
                require(ds.b == as.b || (ds.b == 1 && as.b > 1), "axpy: bad batch");
                break;
            case K::ExtractRow:
                require(as.r >= 1 && o.idx >= 0 && o.idx < as.r, "extract_row: idx");
                require(ds.r == 1 && ds.c == as.c, "extract_row: dst");
                require(ds.b == as.b, "extract_row: no reduction");
                break;
            case K::RowBroadcast:
                require(as.r == 1 && as.c == ds.c, "row_broadcast: src");
                require(ds.b == as.b || (as.b == 1 && ds.b > 1), "row_broadcast: bad batch");
                break;
            case K::EmbedRow0:
                require(as.r == 1 && as.c == ds.c && ds.r >= 1, "embed_row0: src");
                require(ds.b == as.b || (as.b == 1 && ds.b > 1), "embed_row0: bad batch");
                break;
            case K::Div:
            case K::D2Tanh:
                require(as_rc(as) == as_rc(ds) && as_rc(bs) == as_rc(ds), "binary: r/c mismatch");
                require(ds.b == smax, "binary: dst.b must equal max(a.b, b.b)");
                break;
            case K::Recip:
                require(as_rc(as) == as_rc(ds) && ds.b == as.b, "recip: 形状/batch");
                break;
            case K::Sigmoid:
            case K::DSigmoid:
            case K::TanhFast:
                require(as_rc(as) == as_rc(ds), "unary: r/c mismatch");
                require(ds.b == as.b || (as.b == 1 && ds.b > 1), "unary: bad batch");
                break;
            case K::Concat:
                require((as.b == bs.b || as.b == 1 || bs.b == 1) && as.c == bs.c, "concat: 源形状");
                require(ds.c == as.c && ds.r == as.r + bs.r, "concat: dst");
                require(ds.b == (as.b > bs.b ? as.b : bs.b), "concat: batch 必须相同");
                break;
            case K::Shift:
                require(as_rc(as) == as_rc(ds) && ds.b == as.b, "shift: 形状/batch");
                require(as.r >= 1, "shift: 至少一行");
                break;
            case K::PUpdate:
                require(as_rc(as) == as_rc(ds) && as_rc(bs) == as_rc(ds), "p_update: 形状");
                require(ds.b == as.b && bs.b == as.b, "p_update: 三个 b 必须相同");
                break;
            case K::Matmul:
            case K::MatmulTA:
            case K::MatmulTB: {
                const i32 M = (o.k == K::MatmulTA) ? as.c : as.r;
                const i32 Kk = (o.k == K::MatmulTA) ? as.r : as.c;
                const i32 N = (o.k == K::MatmulTB) ? bs.r : bs.c;
                require(ds.r == M && ds.c == N, "matmul: dst must be M×N");
                require(as.b == bs.b || as.b == 1 || bs.b == 1, "matmul: batch dims incompatible");
                require(ds.b == smax || (ds.b == 1 && smax > 1), "matmul: bad dst batch");
                (void)Kk;
                break;
            }
        }
    }
}

// ── 规划：只算布局，不分配 ───────────────────────────────────────
// validate（形状规则）→ 相位稳定排序 → first/last → state 区 + temp 区间着色。
// 不变量：reserve 之后 arena_bytes() 固定；alloc/bind 之前布局不能再改。
void Program::reserve(usize align, bool reuse) {
    require(!bound_ && !owns_mem_, "reserve(): 已 alloc/bind，改布局请新建 Program");
    require(align >= 4 && (align & (align - 1)) == 0, "reserve(): align 必须是 2 的幂");
    validate();
    backend_->plan(*this);

    // 1) 相位稳定排序：predict / infer / learn 三段内部保持构图顺序
    std::stable_sort(ops_.begin(), ops_.end(),
                     [](const Op& x, const Op& y) { return x.phase < y.phase; });

    // 2) 生命周期：首次出现 → 最后一次被读/写
    auto touch = [&](Tens t, int i) {
        if (t.id < 0) return;
        Entry& e = layout_[usize(t.id)];
        if (e.first < 0) e.first = i;
        e.last = i;
    };
    for (int i = 0; i < int(ops_.size()); ++i) {
        touch(ops_[usize(i)].a, i);
        touch(ops_[usize(i)].b, i);
        touch(ops_[usize(i)].d, i);
    }

    // 3) 状态先排，偏移稳定可读
    usize cur = 0;
    for (const Tens& t : states_) {
        layout_[usize(t.id)].off = cur;
        cur += align_up(t.s.bytes(), align);
    }
    state_bytes_ = cur;

    // 4) 临时区：区间着色（首次适配 + 滑动释放，起点顺序扫描）
    struct Iv {
        i32 id, beg, end;
        usize bytes;
        usize off2 = 0;
    };
    std::vector<Iv> iv;
    for (const Tens& t : temps_)
        if (layout_[usize(t.id)].first >= 0)
            iv.push_back(Iv{t.id, layout_[usize(t.id)].first, layout_[usize(t.id)].last,
                            align_up(t.s.bytes(), align)});
    std::sort(iv.begin(), iv.end(), [](const Iv& x, const Iv& y) {
        return x.beg != y.beg ? x.beg < y.beg : x.id < y.id;
    });

    usize top = 0;
    if (reuse) {
        std::vector<Iv> active;
        std::vector<std::pair<usize, usize>> free_;  // (off, bytes)，按 off 升序
        for (const Iv& v : iv) {
            active.erase(std::remove_if(active.begin(), active.end(),
                                        [&](const Iv& a) { return a.end < v.beg; }),
                         active.end());
            // 重建空闲块（区间数很少，直接重算，避免复杂的合并逻辑）
            free_.clear();
            usize cur_off = 0;
            std::vector<Iv> act = active;
            std::sort(act.begin(), act.end(), [](const Iv& x, const Iv& y) { return x.off2 < y.off2; });
            for (const Iv& a : act) {
                if (a.off2 > cur_off) free_.push_back({cur_off, a.off2 - cur_off});
                cur_off = std::max(cur_off, a.off2 + a.bytes);
            }
            if (top > cur_off) free_.push_back({cur_off, top - cur_off});

            usize chosen = usize(-1);
            for (const auto& f : free_)
                if (f.second >= v.bytes) { chosen = f.first; break; }
            if (chosen == usize(-1)) chosen = top;
            Iv placed = v;
            placed.off2 = chosen;
            active.push_back(placed);
            top = std::max(top, chosen + v.bytes);
            layout_[usize(v.id)].off = state_bytes_ + chosen;
        }
        temp_bytes_ = top;
    } else {
        usize off = 0;
        for (const Iv& v : iv) {
            layout_[usize(v.id)].off = state_bytes_ + off;
            off += v.bytes;
        }
        temp_bytes_ = off;
    }

    total_ = align_up(state_bytes_ + temp_bytes_, align);
    reserved_ = true;
    bound_ = false;
    owns_mem_ = false;
    base_ = nullptr;
}

// ── 分配：内部 buffer（64B 对齐；张量偏移的 64B 对齐只有 base 对齐才有意义）──
void Program::alloc() { alloc(default_allocator()); }

void Program::alloc(Allocator& a) {
    require(reserved_, "alloc(): 先 reserve()");
    require(!bound_ && !owns_mem_, "alloc(): 已 alloc()/bind()（alloc/bind 互斥）");
    const usize n = total_ ? total_ : 64;
    arena_mem_ = static_cast<float*>(a.allocate(n));
    std::memset(arena_mem_, 0, n);   // 与旧 arena_.assign(...,0) 行为一致
    allocator_ = &a;
    base_ = arena_mem_;
    owns_mem_ = true;
    bound_ = true;
}

// backend 验证：切 backend 时先确认它支持当前 variant 下的所有 op。
bool Program::set_backend(const Backend* b) {
    if (!b) return false;
    for (const Op& o : ops_)
        if (!b->supports(o.k, variant_)) return false;
    backend_ = b;
    return true;
}

// plan 阶段只做能力检查；布局/分配不归 backend。
void CpuBackend::plan(const Program& p) const {
    for (const Op& o : p.ops())
        require(supports(o.k, p.variant()), "backend: program 含不支持的 op");
}

// ── 绑定外部 buffer：Program 不拥有、不释放；允许改绑到另一块同尺寸内存 ──
void Program::bind(float* mem, usize bytes) {
    require(reserved_, "bind(): 先 reserve()");
    require(!owns_mem_, "bind(): 已 alloc()，alloc/bind 互斥");
    require(mem != nullptr && bytes >= total_, "bind(): buffer 为 null 或小于 arena_bytes()");
    require(reinterpret_cast<std::uintptr_t>(mem) % 64 == 0, "bind(): 起点必须 64B 对齐");
    base_ = mem;
    bound_ = true;
}

// ── 执行：run() 与 run_profiled() 共用这一个循环（避免两套路径漂移）──
void Program::run_impl(int max_phase, double* per_op_us) {
    assert(reserved_ && bound_ && "先 reserve()，再 alloc() 或 bind()");
    for (usize i = 0; i < ops_.size(); ++i) {
        const Op& o = ops_[i];
        if (o.phase > max_phase) break;   // reserve() 已按相位排好序
        if (per_op_us) {
            const double t0 = now_us();
            exec(o);
            per_op_us[i] += now_us() - t0;
        } else {
            exec(o);
        }
    }
}

void Program::reset_states() {
    for (const Tens& t : states_) std::memset(ptr(t), 0, t.s.bytes());
}

void Program::exec(const Op& o) {
    ExecCtx c;
    c.o = &o;
    c.d = o.d.id >= 0 ? ptr(o.d) : nullptr;
    c.a = o.a.id >= 0 ? ptr(o.a) : nullptr;
    c.b = o.b.id >= 0 ? ptr(o.b) : nullptr;
    c.variant = variant_;
    backend_->compute(c);
}

}  // namespace pcml
