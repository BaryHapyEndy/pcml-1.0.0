# Changelog

## 0.3.0 — 2026-12-13

- C ABI 升到 `PCML_C_API_VERSION = 2`：新增 `pcml_recip`（纯追加，12→13 个图算子，
  v1 客户端不受影响）；Python 绑定与 `selftest.py` 同步。
- 研究侧导出链（`pcnet/studio_export.py` + `pcnet/backends.py`）支持
  `learn_precision` 边的 ``S`` 更新（`PcmlGraph(lr_precision=...)`），
  为 F5b 提供 float32 后端；26 算子语义与 `PCML_API_VERSION = 4` 均未变。
- CMake package 兼容策略由 `SameMajorVersion` 改为 `SameMinorVersion`：
  `find_package(pcml 0.3)` 接受 0.3.x，`find_package(pcml 0.2)` 拒绝；
  `pcml.pc` 的 `Version: 0.3.0` 与 `project(pcml VERSION 0.3.0)` 一致。
  0.x 期间 minor 是兼容边界，消费方应按 minor 锁版本；1.0 后回到
  `SameMajorVersion`。本版未拆独立仓、未外发，按发布前收口，不升 `0.3.1`。

## 0.2.0 — 2026-12-12

- 首次对外发布（引擎内容与 0.1.0 相同，26 个算子、数值语义、API 契约 4 均未变）。
- 补齐发布工程：CHANGELOG 结构、发布检查单（G1–G13）、独立构建与安装说明、外部消费方示例验证。
- API 契约保持 `PCML_API_VERSION = 4`；v4→v5 兼容策略见设计文档 §5。

## 0.1.0 — 2026-12-11

- 从 pc-studio 的 v2 运算层提炼为独立项目：`include/pcml-*.h` 四层 + 门面、`src/pcml-*.cpp` 实现静态库。
- 命名空间 `pcml`（原 `pc`）；API 契约宏 `PCML_API_VERSION`（原 `PC_STUDIO_API`）。
- 沿用 pc-studio 的 batch / 相位 / 区间着色内存规划 / kernel 变体 / 可选 BLAS 设计与实现（纯搬移，无逻辑改动）。
- 新增 examples/pcml-basic 与 tests（Program 冒烟 + kernel/runtime 自检），CMake 安装与 pkg-config。
- License 沿用 Apache-2.0。
