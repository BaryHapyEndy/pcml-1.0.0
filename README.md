# pcml

**Predictive Coding Model Library** —— 一个小而独立的 C++17 张量图运算层。
从 pc-studio 的 v2 运算层提炼而来（2026-12-11），风格参照
[ggml](https://github.com/ggerganov/ggml)：只做张量图"算什么"，不绑定具体前端。
现在以子项目形式放在 `pc-studio/pcml/`：跟随 pc-studio 一起构建，也保持可独立构建/打包/上传。

```
float32 行主序张量 · 26 算子 · batch · 相位排序（predict/infer/learn）
构图期形状校验 · 区间着色内存规划 · kernel 变体注册表 · 可选 BLAS · 无 autograd
```

## 特性

- **小**：C++17，一个静态库（`libpcml`）+ 5 个对外头；无第三方依赖（BLAS 可选）。
- **可预期**：构图与执行分离；`reserve()` 冻结布局，`alloc()` / `bind()` 二选一，`run()` 窗口内零分配。
- **相位明确**：`PH_PREDICT → PH_INFER → PH_LEARN`，`run(max_phase)` 控制执行到哪一段。
- **batch**：`Shape{b,r,c}` 增加 batch 维；广播/求和规则由形状决定，`b == 1` 与单样本逐位一致。
- **变体与 backend**：每个算子一个 exact kernel，`TANH` 有 fast 变体；CPU / 可选 BLAS backend。
- **可对拍**：开启 `-ffp-contract=off`，保证"融合算子"与"拆开写的算子序列"逐位可比。

## 快速开始

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
./build/pcml-basic
```

作为 pc-studio 的子项目时用 `cd pc-studio && ./build.sh`（pcml 随之构建，产物在 `pc-studio/build/`）。

作为库使用：

```cmake
add_subdirectory(pcml)              # 或 find_package(pcml CONFIG REQUIRED)
target_link_libraries(app PRIVATE pcml::pcml)
```

```cpp
#include <pcml.h>

pcml::Program pr;
pcml::Tens x = pr.state("x", pcml::shb(1, 2, 3));
pcml::Tens w = pr.state("w", pcml::shb(1, 3, 2));
pcml::Tens y = pr.temp("y", pcml::shb(1, 2, 2));
pr.mm(x, w, y);      // y = x · w
pr.reserve(); pr.alloc();
pr.run();
auto out = pr.read(y);
```

## 目录

```
pcml/
├── include/pcml.h            对外门面（版本宏 + 四层 include）
├── include/pcml-*.h          四层头文件
├── include/pcml-single.h     单 TU（amalgamation）入口，源码树内用
├── src/pcml-*.cpp            实现（kernels / runtime / program）
├── examples/pcml-basic.cpp   最小可运行示例
├── tests/                    ctest：Program 冒烟 + kernel/runtime 自检
├── docs/architecture.md      四层结构与关键设计
├── cmake/, pcml.pc.in        安装/包配置
└── CMakeLists.txt
```

## 与 pc-studio 的关系

pcml 是 pc-studio 运算层的独立化：pcml 只负责「算什么」（构图 / 校验 / 规划 / 执行 +
kernel / backend），pc-studio 负责「从哪来、怎么导出」（图编辑器、C++ 导出、p4e/p3b 实验）。
pcml 以子项目形式位于 `pc-studio/pcml/`：pc-studio 通过 `add_subdirectory(pcml)` 链接
`pcml::pcml`；pcml 同时保持独立构建、CTest、安装与单独上传的能力。

研究侧单 TU 编译导出代码时用 `include/pcml-single.h`：
`clang++ -std=c++17 -O2 -I <pc-studio 根> main.cpp`，main.cpp 里
`#include "pcml/include/pcml-single.h"`。pc-studio 及其导出代码沿用兼容别名
`pc::`（`namespace pc = pcml`），迁移时只改 include 路径。

## 版本与 API

- 项目版本：`0.3.0`（`PCML_VERSION_MAJOR/MINOR/PATCH`）
- API 契约版本：`PCML_API_VERSION = 4`（对应 pc-studio 时期的 `PC_STUDIO_API`：
  1 = 旧演示引擎；2 = batch；3 = reserve/alloc/bind；4 = 新算子 + kernel 变体/backend）
- **CMake 包兼容策略（0.x）**：`find_package(pcml 0.3)` 接受 0.3.x，
  `find_package(pcml 0.2)` 按 `SameMinorVersion` 拒绝；0.x 期间 minor 视为兼容边界，
  消费方应按 minor 锁版本。1.0 之后回到 `SameMajorVersion`。
- 当前 `0.3.0` 未拆独立仓、未外发，按发布前收口处理，不升 `0.3.1`；
  若外发后需要再调整兼容策略，按 patch 升版并在 `CHANGELOG.md` 写迁移说明。

## License

Apache-2.0（沿用 pc-studio）。
