// include/pcml.h -- pcml: Predictive Coding Model Library 对外统一入口（门面）
//
// pcml 是从 pc-studio 的运算层提炼出的独立张量图引擎（2026-12-11 提炼，
// 项目版本 0.1.0，API 契约版本 4）。定位与 pc-studio 的绑定关系：
//   * 只做"算什么"：构图 / 校验 / 内存规划 / 绑定 / 执行 + kernel 与 backend；
//   * 不关心"从哪来"：前端图编辑器、研究侧导出链留在 pc-studio。
//
// 四层结构与阅读顺序：
//   1. pcml-types.h    词汇表：别名 / Shape / Tens / Op / K / 相位 / 校验失败路径
//   2. pcml-kernels.h  裸 kernel 声明（namespace kern；实现见 src/pcml-kernels.cpp）
//   3. pcml-runtime.h  kernel 变体注册表 + allocator + backend 骨架
//   4. pcml-program.h  构图 builder / validate / plan / reserve / alloc / bind / run
//
// 相对 v1 的三处设计改动（沿用 pc-studio v2 定稿）：
//   1. Op 直接持有张量句柄 + 形状，不再有"id + 字节偏移"的手工算术；偏移只在 plan() 由区间着色算出。
//   2. 每个 op 在 append 时做形状检查，形状错误在构图时暴露。
//   3. 相位（predict → infer → learn）显式化，取代"两条 schedule + 手数 cur 累加偏移"。
//
// batch（S1）：Shape 增加 batch 维 b（默认 1），广播/求和规则由形状决定，不引入 flag；
// b == 1 时与单样本逐位一致。语义：行主序、float32、逐元素算子允许原地。
//
// 用法：
//   #include <pcml.h>
//   pcml::Program pr; ...
#pragma once

#define PCML_VERSION_MAJOR 0
#define PCML_VERSION_MINOR 1
#define PCML_VERSION_PATCH 0

// 引擎 API 契约版本（对应 pc-studio 时期的 PC_STUDIO_API）。导出的 C++ 代码用
// static_assert(PCML_API_VERSION >= 4) 之类校验，保证生成代码不会静默套在过新/过旧的引擎上。
//   1 = 旧演示引擎；2 = batch；3 = reserve/alloc/bind；4 = 新算子 + kernel 变体/backend。
#define PCML_API_VERSION 4

#include "pcml-types.h"
#include "pcml-kernels.h"
#include "pcml-runtime.h"
#include "pcml-program.h"

// 兼容别名：pc-studio 及其导出代码（前端 codegen、研究侧导出器）历史上使用 `pc::`；
// 这里把 `pc` 指向 `pcml`，迁移时调用方只需改 include 路径，不必改命名空间。
// 新代码请直接用 `pcml::`。
//
// 例外：同一个 TU 里如果还要 include 自己定义 `namespace pc` 的 v1 头文件
// （`pc-studio/legacy/core/*.hpp`），先 `#define PCML_NO_PC_ALIAS` 再 include 本文件。
#ifndef PCML_NO_PC_ALIAS
namespace pc = pcml;
#endif
