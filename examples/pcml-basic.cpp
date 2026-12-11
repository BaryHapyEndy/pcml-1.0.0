// examples/pcml-basic.cpp -- pcml 最小示例：构图 -> reserve/alloc -> run -> 读回
#include <pcml.h>

#include <cstdio>
#include <vector>

int main() {
    using namespace pcml;

    Program pr;
    Tens x = pr.state("x", shb(1, 2, 3));   // 2x3
    Tens w = pr.state("w", shb(1, 3, 2));   // 3x2
    Tens y = pr.temp("y", shb(1, 2, 2));    // 2x2
    pr.mm(x, w, y);                         // NN: y = x * w

    pr.reserve();
    pr.alloc();
    const std::vector<float> xv = {1, 2, 3, 4, 5, 6};
    const std::vector<float> wv = {1, 2, 3, 4, 5, 6};
    pr.fill(x, 0.f);
    pr.fill(w, 0.f);
    for (int i = 0; i < 6; ++i) pr.ptr(x)[i] = xv[size_t(i)];
    for (int i = 0; i < 6; ++i) pr.ptr(w)[i] = wv[size_t(i)];

    pr.run();
    const std::vector<float> out = pr.read(y);

    std::printf("# pcml %d.%d.%d, ops=%zu, arena=%zu B (state %zu + temp %zu), backend=%s\n",
                PCML_VERSION_MAJOR, PCML_VERSION_MINOR, PCML_VERSION_PATCH, pr.num_ops(),
                pr.arena_bytes(), pr.state_bytes(), pr.temp_bytes(), pr.backend_name());
    std::printf("y = [%.0f %.0f; %.0f %.0f]\n", out[0], out[1], out[2], out[3]);

    const bool ok = out.size() == 4 && out[0] == 22.f && out[1] == 28.f &&
                    out[2] == 49.f && out[3] == 64.f;
    std::printf(ok ? "pcml-basic ok\n" : "pcml-basic FAILED\n");
    return ok ? 0 : 1;
}
