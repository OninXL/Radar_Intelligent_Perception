# CenterFusion Orin 移植与验证摘要

## 移植思路

部署链路覆盖完整的 CenterFusion 推理路径：

```text
image -> Backbone -> features -> Stage 1 -> Frustum -> pc_hm -> Stage 2 -> decode/postprocess
```

- DLA-34 Backbone 导出为 ONNX；其中 16 个 DCNv2 调用以
  `com.centerfusion::ModulatedDeformConv` 表示，并由 Orin TensorRT plugin 执行。
- Stage 1 和 Stage 2 使用 TensorRT FP32 engine。
- Frustum Association 与 decode/postprocess 保持 C++17 实现，负责动态雷达关联和最终检测结果。

## 验证思路

1. 服务器端从同一 checkpoint 导出 PyTorch fixture、ONNX 和参考输出。
2. 单 fixture 分别验证 Backbone、Stage 1、Frustum、Stage 2、decode 的输入输出契约和数值结果。
3. Orin 对全部 `mini_val` 数据执行端到端 TensorRT/C++ 推理，并将 `detections.json` 转为官方
   nuScenes 格式。
4. 使用 nuScenes 官方 detection evaluator 比较 PyTorch、后半段 native 与完整 Backbone TRT。

## 验证结论

完整 `mini_val` 验证覆盖 486 路相机 fixture、81 个 sample；每个结果均保留每相机 Top-100
候选，再按 sample 合并并由官方 evaluator 评分。

| 实现 | mAP | NDS | mATE | mASE | mAOE | mAVE | mAAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PyTorch | 0.2897248 | 0.3554942 | 0.7058183 | 0.4865043 | 0.5953696 | 0.7919344 | 0.3140559 |
| 完整 TRT 推理 | 0.2898111 | 0.3556303 | 0.7050479 | 0.4862183 | 0.5954094 | 0.7920284 | 0.3140483 |

完整 TRT 相对 PyTorch 的 mAP/NDS 差值分别为 `+0.0000863`、`+0.0001361`。所有误差项的绝对变化
均小于 `0.0008`，未观察到由 Backbone、DCNv2 plugin 或后续链路造成的可观测精度退化。

## Orin 部署性能

在 Jetson Orin 上使用三个 TensorRT FP32 engine、`batch=1` 和 `448 x 800` 输入，运行完整的
Backbone -> Stage 1 -> Frustum -> Stage 2 -> decode 链路。Backbone、Stage 1 和 Stage 2 均使用
`--memPoolSize=workspace:1024` 构建。测试覆盖 `mini_val_model_last` 的 486 路 fixture，前
10 路用于预热，不计入稳态延迟统计。

| 指标 | 结果 |
| --- | ---: |
| 成功/失败 | 486 / 0 |
| 稳态平均延迟 | 198.48 ms/路 |
| 稳态中位数延迟 | 498.48 ms |
| P95 延迟 | 533.81 ms |
| 推理吞吐率 | 2.01 路/秒 |
| 六路相机 sample 等效处理率 | 0.334 sample/秒，约 2.99 秒/sample |
| 整批耗时（含输入读取和结果写盘） | 256.66 秒 |
| 平均板级功耗 `VDD_IN` | 10.98 W |
| 峰值板级功耗 `VDD_IN` | 12.94 W |
| 单路图像能耗估算 | 5.92 J |

延迟从 `NativePipeline::Run` 入口开始计时，包含 TensorRT H2D/D2H、CPU Frustum 和 decode，
不包含 fixture 文件读取和结果写盘。功耗由 `tegrastats` 以 1 秒间隔采集。完整汇总、逐路延迟和
原始功耗记录分别保存在
`output/orin/performance/mini_val_model_last_1024mb/benchmark_summary.json`、
`native_outputs/inference_timings.csv` 和 `tegrastats.log`。

## 脚本布局

```text
scripts/
  export/    fixture、ONNX 与官方 results.json 导出
  verify/    模块、流水线与批量回归验证
  benchmark/ Orin 端到端延迟、吞吐率与功耗统计
  _centerfusion.py  CenterFusion 与本地 nuScenes devkit 的共享路径引导
```

## 运行命令

所有服务器端命令均从仓库根目录、Conda 环境执行：

```bash
conda activate yourenv
```

### 服务器端导出（服务器端运行）

```bash
# 导出单个 fixture 参考样本（用于后续验证）
# 导出参考样本主要包括：
# calib.npy（模型输入的相机内参）、pc_dep.npy（模型输入的点云深度图）
# image.npy（npy 格式的输入图像）
# pytorch_outputs.npz（模型最终未解码的输出）、decoded_outputs.npz（模型最终解码输出）
# .yaml 配置文件、原始 .jpg 图像和 .json 导出结果
python scripts/export/export_single_reference_fixture.py \
  --sample-token <参考样本的 sample-token> \
  --sensor <参考样本所在的传感器> \
  --output-dir <fixture 导出目录>

# 从实际 PyTorch Backbone 前向导出 DCNv2 契约；修改 symbolic、plugin、模型或依赖版本后应重新生成
python scripts/export/export_backbone_dcn_contract.py \
  --fixture-dir <fixture 目录> \
  --output <xxx.json 契约导出路径（最终文件自己取名）> \
  --device cuda

# 利用同一 fixture 导出 Backbone、Stage 1 和 Stage 2 ONNX；Backbone 注册 DCNv2 自定义 symbolic
python scripts/export/export_onnx_modules.py \
  --cfg <centerfusion_debug.yaml 路径> \
  --fixture-dir <fixture 目录> \
  --output-dir <onnx 导出目录> \
  --attempt-backbone --register-dcn-symbolic --require-backbone --verify

# 导出完整 mini_val 的 PyTorch 批量参考 fixture，供 Orin 批量回归和官方评分使用
python scripts/export/export_batch_reference_fixtures.py \
  --split mini_val \
  --output-dir <批量 fixtures 导出目录>
```

服务器端导出的相关参考、onnx 文件需要手动存放至 Orin 硬盘中，以便后续验证。

### Orin Engine 构建与验证（Orin 运行）

#### 构建 TensorRT engine

三个 ONNX 输入均为静态 shape，不传 `--shapes`。仅 Backbone 含 DCNv2，因此仅构建 Backbone 时加载 plugin。

```bash
# 创建三个 FP32 engine 的输出目录
mkdir -p <engine 输出目录>

# Backbone：ONNX parser 动态加载 DCNv2 plugin
/usr/src/tensorrt/bin/trtexec \
  --dynamicPlugins=build/centerfusion_trt_runtime/libcenterfusion_dcn_plugin.so \
  --onnx=<ONNX 导出目录>/backbone.onnx \
  --memPoolSize=workspace:1024 --noTF32 --skipInference \
  --saveEngine=<engine 输出目录>/backbone.fp32.engine

# Stage 1：features -> 七个视觉检测头
/usr/src/tensorrt/bin/trtexec \
  --onnx=<ONNX 导出目录>/stage1.onnx \
  --memPoolSize=workspace:1024 --noTF32 --skipInference \
  --saveEngine=<engine 输出目录>/stage1.fp32.engine

# Stage 2：features + pc_hm -> 四个融合检测头
/usr/src/tensorrt/bin/trtexec \
  --onnx=<ONNX 导出目录>/stage2.onnx \
  --memPoolSize=workspace:1024 --noTF32 --skipInference \
  --saveEngine=<engine 输出目录>/stage2.fp32.engine
```

两个 native CLI 会在三个 engine 反序列化前通过 `IPluginRegistry::loadLibrary` 注册同一份 DCNv2 plugin。

#### 模块与单样本验证

```bash
# 对比 TensorRT Backbone 的 features 与 PyTorch 参考 features
python scripts/verify/verify_backbone_tensorrt.py \
  --engine <backbone engine 路径> \
  --image <image.npy 路径> \
  --reference <参考 features.npy 路径> \
  --plugin build/centerfusion_trt_runtime/libcenterfusion_dcn_plugin.so \
  --output-dir <backbone 输出 backbone_tensorrt_features.npy 及对比结果导出目录> \
  --fail-on-mismatch

# 对比 TensorRT Stage 1 的七个检测头与 PyTorch 参考
python scripts/verify/verify_stage1_tensorrt.py \
  --engine <stage1 engine 路径> \
  --features <features.npy 路径> \
  --fixture-dir <fixture 目录> \
  --output-dir <stage1 输出 stage1_tensorrt_outputs.npz 及对比结果导出目录> \
  --fail-on-mismatch

# 用 Stage 1 输出重建 Frustum pc_hm，并与 PyTorch 参考对比
python scripts/verify/verify_frustum_association.py \
  --fixture-dir <fixture 目录> \
  --stage1-outputs <stage1_tensorrt_outputs.npz 路径> \
  --output-dir <Frustum 输出 pc_hm_reconstructed.npy 及对比结果导出目录>

# 对比 TensorRT Stage 2 的四个检测头与 PyTorch 参考
python scripts/verify/verify_stage2_tensorrt.py \
  --engine <stage2 engine 路径> \
  --features <features.npy 路径> \
  --pc-hm <pc_hm_reconstructed.npy 路径> \
  --fixture-dir <fixture 目录> \
  --output-dir <stage2 输出 stage2_tensorrt_outputs.npz 及对比结果导出目录> \
  --fail-on-mismatch

# 用 TensorRT Stage 1/2 输出执行原始 decode，并与 PyTorch 最终检测对比
python scripts/verify/verify_decode_pipeline.py \
  --fixture-dir <fixture 目录> \
  --stage1-outputs <stage1_tensorrt_outputs.npz 路径> \
  --stage2-outputs <stage2_tensorrt_outputs.npz 路径> \
  --output-dir <decode 输出及其对比结果导出目录> \
  --visualize \
  --fail-on-mismatch

# 运行完整单 fixture 链路；--debug 额外导出原始 heads
build/centerfusion_trt_runtime/centerfusion_native_pipeline \
  <backbone.fp32.engine 路径> \
  <stage1.fp32.engine 路径> \
  <stage2.fp32.engine 路径> \
  <image.npy 路径> \
  <pc_dep.npy 路径> \
  <calib.npy 路径> \
  1600 900 \
  <导出目录> \
  build/centerfusion_trt_runtime/libcenterfusion_dcn_plugin.so \
  --debug

# 批量执行完整链路；--skip-complete 允许中断后续跑
build/centerfusion_trt_runtime/centerfusion_native_batch_pipeline \
  <backbone.fp32.engine 路径> \
  <stage1.fp32.engine 路径> \
  <stage2.fp32.engine 路径> \
  <批量 fixtures 目录> \
  <导出目录> \
  build/centerfusion_trt_runtime/libcenterfusion_dcn_plugin.so \
  --skip-complete
```

计算指标时，需将 Orin 批量验证导出结果手动存放至服务器硬盘，用于后续指标计算。

### 批量回归与官方指标（服务器端运行）

```bash
# 汇总每个 fixture 的字段级回归结果；用于定位数值差异，不以严格 Top-K 漂移单独判定端到端精度
python scripts/verify/verify_native_batch.py \
  --fixtures-dir <批量导出的 fixtures 目录> \
  --native-dir <批量样本完整 TRT 推理输出目录> \
  --output-dir <结果导出目录> \
  --max-samples <可选的 sample 数量>

# 将 Orin detections.json 转换为 nuScenes 官方 results.json
python scripts/export/export_nuscenes_batch_results.py \
  --fixtures-dir <批量导出的 fixtures 目录> \
  --native-dir <批量样本完整 TRT 推理输出目录> \
  --source native \
  --output <xxx.json 结果导出路径（最终文件自己取名）>

# 用仓库内 nuScenes devkit 对完整 Backbone TRT 结果计算 mAP、NDS 和 TP 误差
PYTHONPATH=third_party/CenterFusionDetect3D/src/nuscenes-devkit/python-sdk \
  python third_party/CenterFusionDetect3D/src/nuscenes-devkit/python-sdk/nuscenes/eval/detection/evaluate.py \
  <xxx.json 结果路径> \
  --output_dir <输出结果目录> \
  --eval_set mini_val \
  --dataroot third_party/CenterFusionDetect3D/data/nuscenes \
  --version v1.0-mini --plot_examples 0 --render_curves 0
```
