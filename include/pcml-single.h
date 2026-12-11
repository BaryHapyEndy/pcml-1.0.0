// include/pcml-single.h -- pcml 单 TU（amalgamation）入口
//
// 用途：让"整个引擎编译进一个翻译单元"的草稿/研究场景（pc-studio 的研究侧导出代码、
// pc-studio 前端「导出 C++」产物）只改一行 include 就能从 pc-studio 的旧引擎切到 pcml：
//
//   clang++ -std=c++17 -O2 -I <pc-studio 根> main.cpp
//
//   // main.cpp
//   #include "pcml/include/pcml-single.h"
//   pcml::Program pr;  // 或旧写法 pc::Program（见 pcml.h 的兼容别名）
//
// 注意：
//   1. 本头只适用于"引擎与业务代码同处一个 TU"的场景；**与链接 libpcml 互斥**
//      （3 个 .cpp 会被再编译一遍，链接期重复定义）。
//   2. 它是源码树内入口，引用了 ../src/*.cpp，不进安装包（见 CMakeLists.txt 的 install 规则）。
//   3. 不定义 PCML_USE_BLAS 时走纯 CPU backend；需要 BLAS 请自行加 -DPCML_USE_BLAS
//      并链接 Accelerate / 系统 BLAS。
#pragma once

#include "pcml.h"

#include "../src/pcml-kernels.cpp"
#include "../src/pcml-runtime.cpp"
#include "../src/pcml-program.cpp"
