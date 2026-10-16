cmake_minimum_required(VERSION 3.16)

project(centerfusion_cpu_postprocess LANGUAGES CXX)

# CPU 后处理静态库，不链接 TensorRT 或 CUDA。
add_library(centerfusion_cpu_postprocess STATIC
  src/centerfusion_cpu_postprocess.cpp
)

target_compile_features(centerfusion_cpu_postprocess PUBLIC cxx_std_17)
target_include_directories(centerfusion_cpu_postprocess
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

add_executable(centerfusion_cpu_postprocess_smoke_test
  tests/smoke_test.cpp
)
target_link_libraries(centerfusion_cpu_postprocess_smoke_test
  PRIVATE centerfusion_cpu_postprocess
)

enable_testing()
# 使用合成输入覆盖候选、Frustum 与 decode 主路径。
add_test(NAME centerfusion_cpu_postprocess_smoke_test
  COMMAND centerfusion_cpu_postprocess_smoke_test)
