# pcml 架构

pcml（Predictive Coding Model Library）是一个小张量图引擎：C++17、float32 行主序、
相位排序（predict → infer → learn）、batch 语义、区间着色内存规划、kernel 变体注册表、
可选 BLAS backend、无 autograd（learn 相位由显式更新算子完成）。

## 四层结构

| 层 | 文件 | 职责 |
|---|---|---|
| 1 词汇表 | `include/pcml-types.h` | 别名 / `Shape` / `Tens` / `Op` / `K`（26 算子）/ 相位常量 / `require()` |
| 2 裸 kernel | `include/pcml-kernels.h` + `src/pcml-kernels.cpp` | `namespace kern` 的裸指针实现；`PC_KERNEL_ADAPTER` 与 `KernelRegistry` 注册（与实现同 TU，保证内联） |
| 3 运行时 | `include/pcml-runtime.h` + `src/pcml-runtime.cpp` | kernel 变体/注册表 + `Allocator` + `Backend`（CPU / 可选 BLAS） |
| 4 Program | `include/pcml-program.h` + `src/pcml-program.cpp` | 构图 builder、`validate()`、`reserve/alloc/bind`、`run()` |

门面 `include/pcml.h` 只做设计说明、版本宏与四层 include。

## 关键设计

1. **Op 持有句柄与形状**：不再有 `id + 字节偏移` 的手工算术；偏移只在 `plan()` 时由区间着色自动算出。
2. **构图期形状校验**：matmul 的 M/K/N、逐元素同形等错误在 append 时暴露，而不是跑完上千步才发现。
3. **相位显式化**：`PH_PREDICT → PH_INFER → PH_LEARN`；`run(max_phase)` 决定跑到哪一段。
4. **batch（S1）**：`Shape` 带 batch 维 `b`（默认 1）；广播/求和规则由形状决定、不引入 flag；
   `b == 1` 时与单样本逐位一致。
5. **生命周期**：`reserve()` 只算布局不分配（可重复调用）；`alloc()` / `bind(mem, bytes)` 二选一；
   `run()` 窗口内零分配。
6. **kernel 变体**：每个 op 一个 exact kernel，`TANH` 另有 fast 变体；`Program::set_variant(KV_FAST)`
   等价于显式调用 `tanh_fast`，两者逐字节一致。
7. **backend**：`cpu_backend()` 恒可用；启用 BLAS 时 `blas_backend()` 可用，matmul 走 `cblas_sgemm`，
   小矩阵按自适应阈值回退朴素实现。
8. **可选 BLAS**：构建时 `-DPCML_USE_BLAS=OFF` 可退回纯 CPU（macOS 用 Accelerate，其它平台找系统 BLAS）。
9. **单 TU 入口**：`include/pcml-single.h` 把门面与 3 个 `.cpp` 收进一个 TU（研究侧草稿编译用；
   `-I <pc-studio 根>` + `#include "pcml/include/pcml-single.h"`），与链接 libpcml 互斥。
10. **兼容别名**：`namespace pc = pcml;`，pc-studio 时代的 `pc::Program` 等写法无需改命名空间。

## 目录

```
pcml/
├── include/          对外头文件（扁平 pcml-*.h，门面 pcml.h，单 TU 入口 pcml-single.h）
├── src/              实现（kernels / runtime / program）
├── examples/         最小示例
├── tests/            ctest 用例（Program 冒烟 + kernel/runtime 自检）
├── docs/             本文档
├── cmake/            CMake package config
├── CMakeLists.txt
└── pcml.pc.in        pkg-config 模板
```

## 构建与测试

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
./build/pcml-basic
```

## 与 pc-studio 的关系

pcml 从 pc-studio 的 v2 运算层提炼而来（2026-12-11），现在以子项目形式位于
`pc-studio/pcml/`：pc-studio 用 `add_subdirectory(pcml)` + `pcml::pcml` 链接；pcml 也保持
独立构建、CTest、安装与单独上传。pc-studio 保留研究前端/导出链（图编辑器、`pcnet` 导出、
p4e/p3b 实验），其研究侧仍用单 TU 方式编译导出代码（经 `include/pcml-single.h`）。
边界：pcml 只负责"算什么"，pc-studio 负责"从哪来、怎么导出"。
