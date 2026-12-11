// tests/test-program.cpp -- Program 层冒烟：构图 / 内存规划 / 执行 / 数值
#include <pcml.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace pcml;

namespace {
int g_fail = 0;

void expect(bool ok, const char* what) {
    if (!ok) {
        std::printf("  [FAIL] %s\n", what);
        ++g_fail;
    }
}

bool near(float a, float b, float eps = 1e-6f) { return std::fabs(a - b) <= eps; }
}  // namespace

int main() {
    Program pr;
    Tens x = pr.state("x", shb(1, 2, 3));
    Tens w = pr.state("w", shb(1, 3, 2));
    Tens y = pr.temp("y", shb(1, 2, 2));
    Tens t = pr.temp("t", shb(1, 2, 2));
    pr.mm(x, w, y);
    pr.tanh(y, t);
    pr.reserve();
    pr.alloc();

    expect(pr.num_ops() == 2, "program: num_ops");
    expect(pr.arena_bytes() > 0, "program: arena_bytes");
    expect(pr.bytes() >= pr.state_bytes() + pr.temp_bytes(), "program: bytes accounting");

    pr.fill(x, 0.f);
    pr.fill(w, 0.f);
    const float xv[6] = {1, 2, 3, 4, 5, 6};
    const float wv[6] = {1, 2, 3, 4, 5, 6};
    std::memcpy(pr.ptr(x), xv, sizeof(xv));
    std::memcpy(pr.ptr(w), wv, sizeof(wv));

    pr.run();
    const std::vector<float> y0 = pr.read(y);
    const std::vector<float> t0 = pr.read(t);
    expect(y0.size() == 4, "program: read size");
    expect(y0[0] == 22.f && y0[1] == 28.f && y0[2] == 49.f && y0[3] == 64.f,
           "matmul: [[1,2,3],[4,5,6]] x [[1,2],[3,4],[5,6]]");
    expect(near(t0[0], std::tanh(y0[0])) && near(t0[3], std::tanh(y0[3])), "tanh: matches std::tanh");

    // 重复 run 必须逐位稳定（无隐藏状态）
    pr.run();
    const std::vector<float> y1 = pr.read(y);
    expect(y0.size() == y1.size() &&
               std::memcmp(y0.data(), y1.data(), y0.size() * sizeof(float)) == 0,
           "program: repeated run is bit-identical");

    std::printf("  program: ops=%zu arena=%zu B backend=%s\n", pr.num_ops(), pr.arena_bytes(),
                pr.backend_name());

    if (g_fail == 0) {
        std::printf("PCML_PROGRAM_CHECK ok\n");
        return 0;
    }
    std::printf("PCML_PROGRAM_CHECK FAILED (%d)\n", g_fail);
    return 1;
}
