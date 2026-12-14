#!/usr/bin/env bash
# 验证 CMake package 版本兼容策略（SameMinorVersion）：
#   find_package(pcml 0.3) 成功；find_package(pcml 0.2) 被拒绝。
# 用法：tests/check-package-compat.sh <pcml 安装前缀>
# 说明：本脚本不注册进 ctest，保持 ctest 16/16 不变。
set -euo pipefail

prefix=${1:?用法: $0 <pcml install prefix>}
work=$(mktemp -d "${TMPDIR:-/tmp}/pcml-version-check.XXXXXX")
trap 'rm -rf "$work"' EXIT

make_consumer() {
    local dir=$1 ver=$2
    mkdir -p "$dir"
    cat > "$dir/CMakeLists.txt" <<EOF
cmake_minimum_required(VERSION 3.16)
project(pcml_consumer CXX)
find_package(pcml $ver CONFIG REQUIRED)
add_executable(consumer main.cpp)
target_link_libraries(consumer PRIVATE pcml::pcml)
EOF
    cat > "$dir/main.cpp" <<'EOF'
#include <pcml.h>
int main() { return 0; }
EOF
}

# 1) 0.3 应成功
make_consumer "$work/ok" 0.3
cmake -S "$work/ok" -B "$work/ok/build" \
    -DCMAKE_PREFIX_PATH="$prefix" >"$work/ok.log" 2>&1
cmake --build "$work/ok/build" >>"$work/ok.log" 2>&1
echo "OK: find_package(pcml 0.3) 成功"

# 2) 0.2 应被拒绝，且原因是版本不兼容
make_consumer "$work/bad" 0.2
if cmake -S "$work/bad" -B "$work/bad/build" \
    -DCMAKE_PREFIX_PATH="$prefix" >"$work/bad.log" 2>&1; then
    echo "FAIL: find_package(pcml 0.2) 未被拒绝" >&2
    exit 1
fi
if ! grep -qi "not compatible\|compatible with requested" "$work/bad.log"; then
    echo "FAIL: find_package(pcml 0.2) 失败原因不是版本不兼容" >&2
    cat "$work/bad.log" >&2
    exit 1
fi
echo "OK: find_package(pcml 0.2) 按 SameMinorVersion 拒绝"

# 3) pcml.pc 的 Version 与 CMakeLists 的 project(VERSION) 一致
pc=$(find "$prefix" -name pcml.pc -print -quit)
[ -n "$pc" ] || { echo "FAIL: 安装前缀下找不到 pcml.pc" >&2; exit 1; }
ver_pc=$(sed -n 's/^Version:[[:space:]]*//p' "$pc")
ver_cmake=$(sed -n 's/^project(pcml VERSION \([0-9.]*\).*/\1/p' \
    "$(cd "$(dirname "$0")/.." && pwd)/CMakeLists.txt")
if [ "$ver_pc" != "$ver_cmake" ]; then
    echo "FAIL: pcml.pc Version=$ver_pc 与 CMake project=$ver_cmake 不一致" >&2
    exit 1
fi
echo "OK: pcml.pc Version=$ver_pc 与 CMake project 一致"
