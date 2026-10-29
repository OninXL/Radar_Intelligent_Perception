cmake_minimum_required(VERSION 3.16)

project(centerfusion_trt_runtime LANGUAGES CXX CUDA)

enable_testing()

find_package(CUDAToolkit REQUIRED)
find_path(TENSORRT_INCLUDE_DIR NvInfer.h PATH_SUFFIXES aarch64-linux-gnu)
find_library(TENSORRT_LIBRARY nvinfer REQUIRED)
if(NOT TENSORRT_INCLUDE_DIR)
  message(FATAL_ERROR "未找到 TensorRT 头文件 NvInfer.h")
endif()

# 复用已验证的 CPU Frustum 与 decode 实现。
add_subdirectory(
  ${CMAKE_CURRENT_SOURCE_DIR}/../centerfusion_cpu_postprocess
  ${CMAKE_CURRENT_BINARY_DIR}/centerfusion_cpu_postprocess
)

add_library(centerfusion_trt_runtime STATIC
  src/trt_pipeline.cpp
  plugins/modulated_deform_conv_plugin.cpp
  plugins/modulated_deform_conv_cuda.cu
)
target_compile_features(centerfusion_trt_runtime PUBLIC cxx_std_17)
target_include_directories(centerfusion_trt_runtime
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
  PRIVATE
    ${TENSORRT_INCLUDE_DIR}
)
target_link_libraries(centerfusion_trt_runtime
  PUBLIC centerfusion_cpu_postprocess
  PRIVATE ${TENSORRT_LIBRARY} CUDA::cudart CUDA::cublas nvinfer_plugin
)

# TensorRT ONNX parser 和 trtexec 需要动态加载插件，静态 runtime 库无法满足这个入口。
# 暂时保留 runtime 内的副本，避免影响既有 Stage 1/Stage 2 可执行程序的链接行为。
add_library(centerfusion_dcn_plugin SHARED
  plugins/modulated_deform_conv_plugin.cpp
  plugins/modulated_deform_conv_cuda.cu
)
target_compile_features(centerfusion_dcn_plugin PUBLIC cxx_std_17)
target_include_directories(centerfusion_dcn_plugin
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
  PRIVATE
    ${TENSORRT_INCLUDE_DIR}
)
target_link_libraries(centerfusion_dcn_plugin
  PRIVATE ${TENSORRT_LIBRARY} CUDA::cudart CUDA::cublas nvinfer_plugin
)

add_executable(centerfusion_dcn_plugin_smoke_test
  tests/modulated_deform_conv_smoke_test.cu
)
target_compile_features(centerfusion_dcn_plugin_smoke_test PRIVATE cxx_std_17)
target_link_libraries(centerfusion_dcn_plugin_smoke_test
  PRIVATE centerfusion_dcn_plugin CUDA::cudart CUDA::cublas
)
add_test(NAME centerfusion_dcn_plugin_smoke_test
  COMMAND centerfusion_dcn_plugin_smoke_test
)

add_executable(centerfusion_dcn_plugin_registry_test
  tests/modulated_deform_conv_registry_test.cpp
)
target_compile_features(centerfusion_dcn_plugin_registry_test PRIVATE cxx_std_17)
target_link_libraries(centerfusion_dcn_plugin_registry_test
  PRIVATE ${TENSORRT_LIBRARY} CUDA::cudart
)
add_test(NAME centerfusion_dcn_plugin_registry_test
  COMMAND centerfusion_dcn_plugin_registry_test $<TARGET_FILE:centerfusion_dcn_plugin>
)

add_executable(centerfusion_native_pipeline
  tools/native_pipeline_main.cpp
)
target_compile_features(centerfusion_native_pipeline PRIVATE cxx_std_17)
target_link_libraries(centerfusion_native_pipeline PRIVATE centerfusion_trt_runtime CUDA::cudart)

add_executable(centerfusion_native_batch_pipeline
  tools/native_batch_pipeline_main.cpp
)
target_compile_features(centerfusion_native_batch_pipeline PRIVATE cxx_std_17)
target_link_libraries(centerfusion_native_batch_pipeline PRIVATE centerfusion_trt_runtime CUDA::cudart)
