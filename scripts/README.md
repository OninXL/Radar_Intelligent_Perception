# CenterFusion 服务器端验证脚本

本目录保存 CenterFusion 的部署准备脚本，目的是在不改动
`third_party/CenterFusionDetect3D` 原工程的前提下，建立可重复的模型拆分、导出和数值验证流程。

## 已完成工作

- `select_fixture_candidates.py`：从 nuScenes mini-val 中筛选车辆、距离和雷达点分布具有代表性的样本。
- `export_fixture.py`：导出固定样本的图像、标定、原始投影雷达图、完整 PyTorch 输出和解码结果。该 fixture 是后续 TensorRT/Orin 输出的对照基线。
- `export_onnx_modules.py`：将模型拆分为 `stage1.onnx` 与 `stage2.onnx`，并分别用 ONNX Runtime 验证数值一致性。
- `verify_frustum_association.py`：使用 fixture 的 Stage 1 输出、`pc_dep` 与 `calib` 重建 Frustum Association 的 `pc_hm`，并与完整模型运行时捕获的结果逐元素比较。
- `_centerfusion.py`：处理根目录脚本到第三方工程的数据、配置、模型与导入路径，避免依赖启动时的当前工作目录。

模型的部署边界为：

```text
image -> Backbone -> features -> Stage 1 -> Frustum Association -> pc_hm -> Stage 2 -> decode
```

其中 `features` 的 shape 为 `[1, 64, 112, 200]`，`pc_hm` 的 shape 为 `[1, 3, 112, 200]`。

## 当前结果

固定样本为 `mini_val / CAM_FRONT / image_id=187`，使用短训练产生的 `model_last.pt`。

- 完整 PyTorch 模型与拆分后的 CUDA 包装器：Stage 1、Stage 2 最大误差均为 `0`。
- Stage 1 ONNX Runtime 验证最大误差约为 `1e-3`。
- Stage 2 ONNX Runtime 验证最大误差约为 `1e-3`。
- Frustum Association 重建与完整模型捕获的 `pc_hm`：最大误差为 `0`。

这说明当前 fixture、Stage 1、Frustum 输入输出边界和 Stage 2 都已建立可复现的数值基线。

## 输出位置

所有生成物写入仓库根目录 `output/`：

```text
output/fixture_candidates/   # 候选样本表和预览图
output/fixtures/             # 固定样本输入与 PyTorch 基线输出
output/onnx/                 # stage1.onnx、stage2.onnx、features.npy、验证报告
output/frustum/              # 重建 pc_hm 与 Frustum 验证报告
```

## 仍未完成

当前 DLA Backbone 包含 `torchvision::deform_conv2d`，无法直接导出为标准 ONNX，因此尚未有 `backbone.onnx`。完整 Orin 部署仍需要：

- 在 Orin 上将 `stage1.onnx` 和 `stage2.onnx` 构建为 TensorRT engine 并逐模块验证。
- 将 Frustum Association 重写为 C++/CUDA，并使用 fixture 的 `pc_hm` 基线验证。
- 为 Backbone 提供 DeformConv TensorRT plugin，或使用可部署骨干重新训练/微调。

## 常用命令

从仓库根目录执行：

```bash
python scripts/export_onnx_modules.py \
  --fixture-dir output/fixtures/mini_val_CAM_FRONT_187 \
  --verify

python scripts/verify_frustum_association.py \
  --fixture-dir output/fixtures/mini_val_CAM_FRONT_187
```