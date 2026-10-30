# CenterFusion TensorRT Runtime

该模块提供 Orin 上的完整 C++ 推理链路：

```text
image -> Backbone -> features -> Stage 1 -> C++ Frustum -> pc_hm -> Stage 2 -> C++ decode -> Detection[]
```

`NativePipeline` 持有三个 TensorRT engine，启动时校验 I/O 名称、类型和静态 shape；推理使用 TensorRT 10 `enqueueV3`。DCNv2 由 `centerfusion_dcn_plugin` 实现，采用 TensorRT `IPluginV3` / `IPluginCreatorV3One`。

## 模块结构

```
src/centerfusion_trt_runtime/
├── include/centerfusion_trt_runtime/    # 对外公共接口
│   └── trt_pipeline.hpp                 # NativePipeline 主接口
├── src/                                 # 核心实现
│   └── trt_pipeline.cpp
├── plugins/                             # TensorRT 插件实现
│   ├── modulated_deform_conv_plugin.cpp
│   ├── modulated_deform_conv_plugin.hpp # 插件内部声明
│   └── modulated_deform_conv_cuda.cu
└── tools/                               # 命令行工具实现
    ├── native_pipeline_io.hpp           # CLI 私有 I/O 辅助函数
    ├── native_pipeline_main.cpp
    └── native_batch_pipeline_main.cpp
```

## Tensor 契约

当前仅支持静态 FP32、NCHW、`batch=1` engine。

| 张量 | shape | 流向 |
| --- | --- | --- |
| `image` | `[1,3,448,800]` | Backbone 输入 |
| `features` | `[1,64,112,200]` | Backbone 输出、Stage 1/2 输入 |
| `pc_dep` / `pc_hm` | `[1,3,112,200]` | Frustum 输入 / 输出，`pc_hm` 也是 Stage 2 输入 |

Stage 1 输出为 `heatmap`、`reg`、`widthHeight`、`depth`、`rotation`、`dimension`、`amodal_offset`；Stage 2 输出为 `depth2`、`rotation2`、`velocity`、`nuscenes_att`。

## 公共接口

公共头文件为 `include/centerfusion_trt_runtime/trt_pipeline.hpp`；其中 `Tensor`、`Calibration`、`DecodeConfig` 和 `Detection` 由 `centerfusion_cpu_postprocess` 定义。

| 类型或函数 | 作用 |
| --- | --- |
| `PipelineConfig` | 包含 `DecodeConfig` 与原始图像宽、高，默认 `1600 x 900` |
| `PipelineResult` | 返回 C++ Frustum 生成的 `pc_hm` 和最终 `Detection[]` |
| `PipelineDebugOutputs` | 可选的 Stage 1/2 heads 及 Frustum、decode proposals，仅用于分段诊断 |
| `NativePipeline` | 以 Backbone、Stage 1、Stage 2 engine 路径构造完整推理管线 |
| `NativePipeline::Run` | 执行 `image + pc_dep + calibration -> PipelineResult`；传入非空 `debug_outputs` 时采集诊断中间结果 |

Backbone engine 含 DCNv2 时，调用方必须在构造 `NativePipeline` 前通过 `IPluginRegistry::loadLibrary` 注册 `centerfusion_dcn_plugin`；两个本模块 CLI 已完成该步骤。

## 构建与测试

目标设备需要 CUDA Toolkit 和 TensorRT 开发包。

```bash
cmake -S src/centerfusion_trt_runtime -B build/centerfusion_trt_runtime
cmake --build build/centerfusion_trt_runtime --parallel
ctest --test-dir build/centerfusion_trt_runtime --output-on-failure

# 单独执行 DCNv2 数值与动态插件注册测试
ctest --test-dir build/centerfusion_trt_runtime \
  -R 'centerfusion_dcn_plugin_(smoke|registry)_test' --output-on-failure
```

三个 engine 生成、单样本与批量验证命令，以及完整指标见仓库根目录 [SUMMARY.md](../../SUMMARY.md)。
