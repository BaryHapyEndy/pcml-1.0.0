# Changelog

## 0.1.0 — 2026-12-11

- 从 pc-studio 的 v2 运算层提炼为独立项目：`include/pcml-*.h` 四层 + 门面、`src/pcml-*.cpp` 实现静态库。
- 命名空间 `pcml`（原 `pc`）；API 契约宏 `PCML_API_VERSION`（原 `PC_STUDIO_API`）。
- 沿用 pc-studio 的 batch / 相位 / 区间着色内存规划 / kernel 变体 / 可选 BLAS 设计与实现（纯搬移，无逻辑改动）。
- 新增 examples/pcml-basic 与 tests（Program 冒烟 + kernel/runtime 自检），CMake 安装与 pkg-config。
- License 沿用 Apache-2.0。
