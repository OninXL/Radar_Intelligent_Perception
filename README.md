# Radar Intelligent Perception

面向 Jetson Orin 的 CenterFusion 雷达-相机 3D 目标检测移植与验证工程。部署链路覆盖完整推理路径：

```text
image -> Backbone -> features -> Stage 1 -> Frustum Association -> pc_hm -> Stage 2 -> decode/postprocess
```

Backbone、Stage 1 和 Stage 2 以 TensorRT FP32 engine 运行；Frustum Association 与 decode/postprocess 由 C++17 实现。Backbone 内的 16 个 DCNv2 算子由 TensorRT 自定义 plugin 执行。

## CenterFusion 参考环境

本工程的服务器端导出、PyTorch 参考结果和 nuScenes 评估依赖 [HengWeiBin/CenterFusionDetect3D](https://github.com/HengWeiBin/CenterFusionDetect3D)。该项目提供 CenterFusion 模型、配置、数据处理、权重加载和参考评估逻辑。

工作区未提供 `third_party/CenterFusionDetect3D/`，请下载该仓库：

```bash
git clone --recursive https://github.com/HengWeiBin/CenterFusionDetect3D \
  third_party/CenterFusionDetect3D
```

服务器环境、Python 依赖、nuScenes 数据、模型权重和配置应遵循 [CenterFusionDetect3D 的安装说明](https://github.com/HengWeiBin/CenterFusionDetect3D#installation) 配置。本 README 不重复维护该参考项目的环境配置步骤。

## 文档

- [SUMMARY.md](SUMMARY.md)：完整移植思路、验证流程、Orin engine 构建、运行命令和最终指标。
- [CPU 后处理 README](src/centerfusion_cpu_postprocess/README.md)：C++ Frustum/decode 的接口、构建与测试。
- [TensorRT Runtime README](src/centerfusion_trt_runtime/README.md)：Runtime 公共接口、张量契约、构建与测试。

## Orin 性能结果

在 Jetson Orin 上使用 FP32、`batch=1`、`448 x 800` 输入和 `workspace:1024` engine，完整运行
486 路 `mini_val_model_last`  fixture，成功率为 100%。前 10 路用于预热后，完整链路平均延迟
为 **498.48 ms/路**，P95 延迟为 **533.84 ms**，吞吐率为 **2.01 路/秒**。
按六路相机顺序处理时，等效处理率为 **0.334 sample/秒**。测试期间平均板级功耗为 **10.98 W**，
峰值为 **12.94 W**。

延迟统计包含 TensorRT 数据搬运、Backbone、Stage 1、C++ Frustum、Stage 2 和 decode，不包含输入
fixture 读取与结果写盘。

## 目录结构

```text
configs/                              项目配置
scripts/                              ONNX、fixture、结果导出与验证脚本
src/centerfusion_cpu_postprocess/     C++ Frustum 和 decode/postprocess
src/centerfusion_trt_runtime/         完整 TensorRT/C++ 推理运行时与 DCNv2 plugin
third_party/CenterFusionDetect3D/     CenterFusionDetect3D 参考实现和本地 nuScenes devkit
output/                               本地生成的 ONNX、engine、fixture、验证和评估结果
```

## 许可证与第三方组件

本项目自有代码采用 [Apache License 2.0](LICENSE)。第三方组件继续适用其原始许可证：

- `third_party/CenterFusionDetect3D/`：MIT License，见其 [LICENSE](third_party/CenterFusionDetect3D/LICENSE)。
- `third_party/CenterFusionDetect3D/src/nuscenes-devkit/`：Apache License 2.0，见其 [LICENSE.txt](third_party/CenterFusionDetect3D/src/nuscenes-devkit/LICENSE.txt)。
- nuScenes 数据集、模型权重和 TensorRT engine 分别受其提供方条款或运行环境约束，不随本项目的 Apache-2.0 授权重新分发。

完整归属说明见 [NOTICE](NOTICE)。
