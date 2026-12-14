cmake_minimum_required(VERSION 3.16)
project(pcml VERSION 0.3.0 LANGUAGES CXX)

# ---------------------------------------------------------------------------
# 基本设置
# ---------------------------------------------------------------------------
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "构建类型" FORCE)
    set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS Debug Release RelWithDebInfo MinSizeRel)
endif()

option(PCML_USE_BLAS "用 cblas 做矩阵乘（关掉则退回朴素三重循环，便于在没有 BLAS 的机器上跑）" ON)
option(PCML_BUILD_EXAMPLES "构建 examples/" ON)
option(PCML_BUILD_TESTS "构建 tests/" ON)
option(PCML_INSTALL "生成 install 目标（头文件 / 库 / CMake package / pkg-config）" ON)
option(PCML_BUILD_CABI "构建 C ABI 共享库（Python ctypes 用；不新增 ctest）" ON)

# C ABI 是共享库、链静态库，非 macOS 平台要求 PIC。
if(PCML_BUILD_CABI)
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)
endif()

include(GNUInstallDirs)

# ---------------------------------------------------------------------------
# 库
# ---------------------------------------------------------------------------
add_library(pcml STATIC
    src/pcml-kernels.cpp
    src/pcml-runtime.cpp
    src/pcml-program.cpp)
add_library(pcml::pcml ALIAS pcml)

target_include_directories(pcml PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_compile_features(pcml PUBLIC cxx_std_17)
target_compile_options(pcml PRIVATE -Wall -Wextra)
# ffp-contract=off 保证 "融合算子" 与 "拆开写的算子序列" 逐位可比，是能拿生成代码
# 跟手写实现直接对数的前提；消费者也需要，所以 PUBLIC。
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(pcml PUBLIC -ffp-contract=off)
endif()

# ---------------------------------------------------------------------------
# BLAS：macOS 用 Accelerate，其它平台找系统 BLAS
# ---------------------------------------------------------------------------
set(PCML_BLAS ON)
if(PCML_USE_BLAS)
    if(APPLE)
        find_path(PCML_ACCELERATE_INCLUDE cblas.h
            PATHS
              /Library/Developer/CommandLineTools/SDKs/MacOSX.sdk/System/Library/Frameworks/Accelerate.framework/Frameworks/vecLib.framework/Headers
              /Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk/System/Library/Frameworks/Accelerate.framework/Frameworks/vecLib.framework/Headers
            PATH_SUFFIXES Headers)
        if(NOT PCML_ACCELERATE_INCLUDE)
            set(PCML_BLAS OFF)
        endif()
    else()
        find_package(BLAS QUIET)
        if(NOT BLAS_FOUND)
            set(PCML_BLAS OFF)
        endif()
    endif()
endif()

if(NOT PCML_USE_BLAS)
    set(PCML_BLAS OFF)
endif()

# 把探测结果暴露给父项目（CACHE INTERNAL）：pc-studio 的 legacy v1 core 用历史宏 PC_USE_BLAS
# 选择 cblas 路径，父项目需要知道 BLAS 到底可不可用。
set(PCML_HAVE_BLAS ${PCML_BLAS} CACHE INTERNAL "pcml 是否启用 BLAS")

if(PCML_BLAS)
    target_compile_definitions(pcml PUBLIC PCML_USE_BLAS)
    if(APPLE)
        target_include_directories(pcml PUBLIC ${PCML_ACCELERATE_INCLUDE})
        target_compile_definitions(pcml PUBLIC ACCELERATE_NEW_LAPACK)
        # 系统 cblas.h 上挂着 deprecated 标注，只是头文件换代的噪音
        target_compile_options(pcml PUBLIC -Wno-deprecated-declarations)
        target_link_libraries(pcml PUBLIC "-framework Accelerate")
    else()
        target_link_libraries(pcml PUBLIC ${BLAS_LIBRARIES})
    endif()
endif()

# ---------------------------------------------------------------------------
# C ABI（F1：Python ctypes 经此调用 pcml；不属于 26 算子语义，不注册测试）
# ---------------------------------------------------------------------------
if(PCML_BUILD_CABI)
    add_library(pcml-c SHARED src/pcml-c.cpp)
    target_link_libraries(pcml-c PRIVATE pcml)
    target_include_directories(pcml-c PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
    set_target_properties(pcml-c PROPERTIES
        OUTPUT_NAME pcml-c
        C_VISIBILITY_PRESET default)
endif()

# ---------------------------------------------------------------------------
# 示例
# ---------------------------------------------------------------------------
if(PCML_BUILD_EXAMPLES)
    add_executable(pcml-basic examples/pcml-basic.cpp)
    target_link_libraries(pcml-basic PRIVATE pcml)
endif()

# ---------------------------------------------------------------------------
# 测试
# ---------------------------------------------------------------------------
if(PCML_BUILD_TESTS)
    enable_testing()
    add_executable(pcml-test-kernels tests/test-kernels.cpp)
    target_link_libraries(pcml-test-kernels PRIVATE pcml)
    add_test(NAME pcml_kernels COMMAND pcml-test-kernels)

    add_executable(pcml-test-program tests/test-program.cpp)
    target_link_libraries(pcml-test-program PRIVATE pcml)
    add_test(NAME pcml_program COMMAND pcml-test-program)
endif()

# ---------------------------------------------------------------------------
# 安装 / 包配置
# ---------------------------------------------------------------------------
if(PCML_INSTALL)
    set(PCML_INSTALL_TARGETS pcml)
    if(PCML_BUILD_CABI)
        list(APPEND PCML_INSTALL_TARGETS pcml-c)
    endif()
    install(TARGETS ${PCML_INSTALL_TARGETS} EXPORT pcmlTargets
            ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
            LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
            RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
    # pcml-single.h 是源码树内的单 TU 入口（include ../src/*.cpp），不进安装包。
    install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
            FILES_MATCHING PATTERN "*.h"
            PATTERN "pcml-single.h" EXCLUDE)

    install(EXPORT pcmlTargets
            FILE pcmlTargets.cmake
            NAMESPACE pcml::
            DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/pcml)

    include(CMakePackageConfigHelpers)
    configure_package_config_file(
        cmake/pcml-config.cmake.in
        "${CMAKE_CURRENT_BINARY_DIR}/pcmlConfig.cmake"
        INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/pcml)
    write_basic_package_version_file(
        "${CMAKE_CURRENT_BINARY_DIR}/pcmlConfigVersion.cmake"
        VERSION ${PROJECT_VERSION}
        # 0.x 期间 minor 是兼容边界：0.3.x 不接受 0.2 的请求，避免旧客户端
        # 被 SameMajorVersion（0.1/0.2/0.3 都同 major）静默接上。
        COMPATIBILITY SameMinorVersion)
    install(FILES
            "${CMAKE_CURRENT_BINARY_DIR}/pcmlConfig.cmake"
            "${CMAKE_CURRENT_BINARY_DIR}/pcmlConfigVersion.cmake"
            DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/pcml)

    configure_file(pcml.pc.in "${CMAKE_CURRENT_BINARY_DIR}/pcml.pc" @ONLY)
    install(FILES "${CMAKE_CURRENT_BINARY_DIR}/pcml.pc"
            DESTINATION ${CMAKE_INSTALL_LIBDIR}/pkgconfig)
endif()

message(STATUS "pcml ${PROJECT_VERSION}: BLAS = ${PCML_BLAS}, build type = ${CMAKE_BUILD_TYPE}")
