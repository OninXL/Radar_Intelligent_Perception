# CenterFusion 分阶段部署验证

本目录脚本将 CenterFusion 推理拆分为可独立验证的部署单元。当前以一个固定
nuScenes 样本作为参考 fixture，先在服务器导出和验证，再在 Orin 构建 TensorRT
engine 并验证数值和模块接口。

部署边界：

```text
image -> Backbone -> features -> Stage 1 -> Frustum Association -> pc_hm -> Stage 2 -> decode/postprocess
```

`features` 为 `float32 [1, 64, 112, 200]`，`pc_hm` 为
`float32 [1, 3, 112, 200]`。Stage 1 和 Stage 2 是静态 TensorRT 网络；
Frustum Association 与 decode/postprocess 是部署侧应用逻辑，不是 TensorRT
network。

## 当前状态

参考 fixture 为 `mini_val / CAM_FRONT / image_id=187`。

| 位置 | 验证项 | 结果 |
| --- | --- | --- |
| 服务器 | 完整 PyTorch 与拆分 CUDA wrapper | Stage 1、Stage 2 最大误差均为 `0` |
| 服务器 | Stage 1/Stage 2 ONNX Runtime | 已完成 ONNX 导出与数值基准 |
| 服务器 | PyTorch Stage 1 -> Frustum -> `pc_hm` | 最大误差 `0` |
| Orin | Stage 1 TensorRT engine | 已构建并导出七个输出 `.npz` |
| Orin | TensorRT Stage 1 -> Python Frustum -> `pc_hm` | 最大误差 `0`，非零元素数均为 `2364` |
| Orin | Stage 2 TensorRT engine | 已构建并导出四个输出 `.npz` |

Stage 1、Stage 2 的逐元素 TensorRT 报告使用 `atol=rtol=1e-3`。部分未被
Frustum/top-K 使用的位置会超出该严格门限，因此不能仅以整张 feature map
的 `allclose` 判定最终检测是否变化。Stage 1 经过 Frustum 后 `pc_hm` 完全
一致，说明当前 fixture 的候选框选择和雷达关联未受这些误差影响。

当前尚未完成完整模型 TensorRT 化：DLA-34 Backbone 使用
`torchvision::deform_conv2d`，需要 TensorRT DeformConv plugin 或替换骨干；
Frustum 和 decode 还需在最终 C++/CUDA 应用中实现并做端到端验证。

## 目录与交接文件

服务器端生成物应交给 Orin：

```text
output/server/fixtures/mini_val_CAM_FRONT_187/
  calib.npy
  pc_dep.npy
  pytorch_outputs.npz                 # PyTorch 真值，包括 layer0_pc_hm_full

output/server/onnx/mini_val_CAM_FRONT_187/
  features.npy                        # 固定 Backbone 输出
  stage1.onnx
  stage2.onnx
  export_manifest.json
```

Orin 端生成物：

```text
output/orin/tensorrt/mini_val_CAM_FRONT_187/
  stage1.fp32.engine
  stage1_tensorrt_outputs.npz
  stage1_tensorrt_verification.json
  stage2.fp32.engine
  stage2_tensorrt_outputs.npz
  stage2_tensorrt_verification.json

output/orin/frustum/mini_val_CAM_FRONT_187/
  pc_hm_reconstructed.npy
  verification.json
```

TensorRT serialized engine 与 Orin 的 GPU 架构、TensorRT/CUDA 版本相关，必须
在目标 Orin 从 ONNX 构建，不能将其他服务器生成的 `.engine` 直接部署过去。

## 服务器端

服务器端需要完整 CenterFusion/PyTorch/nuScenes 环境，用于导出 fixture 和
ONNX；不需要在 Orin 重建这套训练环境。

```bash
# 导出固定样本。sample token 和 checkpoint 根据实际运行替换。
python scripts/export_fixture.py \
  --sample-token <sample-token> \
  --sensor CAM_FRONT \
  --output-dir output/server/fixtures

# 导出 Stage 1、Stage 2 ONNX，并用 ONNX Runtime 做初步验证。
python scripts/export_onnx_modules.py \
  --fixture-dir output/server/fixtures/mini_val_CAM_FRONT_187 \
  --output-dir output/server/onnx/mini_val_CAM_FRONT_187 \
  --verify

# 验证原始 PyTorch Stage 1 输出进入 Frustum 的参考结果。
python scripts/verify_frustum_association.py \
  --fixture-dir output/server/fixtures/mini_val_CAM_FRONT_187 \
  --output-dir output/server/frustum/mini_val_CAM_FRONT_187 \
  --device cuda
```

## Orin

使用 JetPack/系统自带 TensorRT，不要用 conda 或 PyPI 重新安装 TensorRT/CUDA。
`trtexec` 位于 `/usr/src/tensorrt/bin/trtexec`。用于验证脚本的 venv 只继承
系统 Python binding，并安装 Frustum 所需的轻量依赖：

```bash
cd /home/nvidia/xdk/Radar_Intelligent_Perception
/usr/bin/python3 -m venv --system-site-packages .venv-rip
source .venv-rip/bin/activate
python -m pip install yacs pyquaternion

python - <<'PY'
import tensorrt as trt
import torch
print("TensorRT:", getattr(trt, "__version__"))
print("CUDA available:", torch.cuda.is_available())
PY
```

仓库已携带 nuScenes SDK；`_centerfusion.py` 会将它加入 Python import path，
因此不需要安装完整的 `nuscenes-devkit` 或 CenterFusion `requirements.txt`。

## Orin：Stage 1 TensorRT

以下命令使用 TensorRT 默认 FP32 构建策略，允许 TF32 Tensor Core tactic。服务器
fixture 使用 PyTorch/cuDNN 默认设置，其中 `cudnn.allow_tf32=True`，所以默认
TensorRT engine 是与该 fixture 更匹配的基线。不要先加 `--noTF32`；它只应用于
对照实验。

```bash
cd /home/nvidia/xdk/Radar_Intelligent_Perception
source .venv-rip/bin/activate
mkdir -p output/orin/tensorrt/mini_val_CAM_FRONT_187

# 将 .npy 导出为 FP32 精度 .bin 二进制文件
python - <<'PY'
import numpy as np

features = np.load("output/server/onnx/mini_val_CAM_FRONT_187/features.npy")
assert features.shape == (1, 64, 112, 200)
assert features.dtype == np.float32
features.tofile("output/orin/tensorrt/mini_val_CAM_FRONT_187/stage1_features.fp32.bin")
PY

# Tensor RT 基于 ONNX 编译生成 engine 引擎，不执行推理，导出内部层信息 JSON 
/usr/src/tensorrt/bin/trtexec \
  --onnx=output/server/onnx/mini_val_CAM_FRONT_187/stage1.onnx \
  --saveEngine=output/orin/tensorrt/mini_val_CAM_FRONT_187/stage1.fp32.engine \
  --memPoolSize=workspace:2048 \
  --profilingVerbosity=detailed \
  --exportLayerInfo=output/orin/tensorrt/mini_val_CAM_FRONT_187/stage1_layers.fp32.json \
  --skipInference

# 加载 engine 和固定 .bin 文件输入，验证 engine 可反序列化执行，采集推理性能指标
/usr/src/tensorrt/bin/trtexec \
  --loadEngine=output/orin/tensorrt/mini_val_CAM_FRONT_187/stage1.fp32.engine \
  --loadInputs=features:output/orin/tensorrt/mini_val_CAM_FRONT_187/stage1_features.fp32.bin \
  --warmUp=200 \
  --duration=3 \
  --exportTimes=output/orin/tensorrt/mini_val_CAM_FRONT_187/stage1_perf.fp32.json
```

`stage1_layers.fp32.json` 记录 engine 图、融合层、shape、数据类型和 CUDA tactic，
不是推理输出；`stage1_perf.fp32.json` 是 H2D/compute/D2H 时延记录。实际输出
由 Python 验证器读取 engine 后保存为 `.npz`：

```bash
python scripts/verify_stage1_tensorrt.py \
  --engine output/orin/tensorrt/mini_val_CAM_FRONT_187/stage1.fp32.engine \
  --features output/server/onnx/mini_val_CAM_FRONT_187/features.npy \
  --fixture-dir output/server/fixtures/mini_val_CAM_FRONT_187 \
  --output-dir output/orin/tensorrt/mini_val_CAM_FRONT_187
```

## Orin：Frustum 接口验证

该步骤用 Stage 1 TensorRT 的 `heatmap`、`widthHeight`、`depth`、`dimension`、
`rotation` 与服务器 fixture 的 `pc_dep`、`calib` 重建 `pc_hm`，并与完整 PyTorch
模型捕获的 `layer0_pc_hm_full` 比较。

```bash
python scripts/verify_frustum_association.py \
  --fixture-dir output/server/fixtures/mini_val_CAM_FRONT_187 \
  --stage1-outputs output/orin/tensorrt/mini_val_CAM_FRONT_187/stage1_tensorrt_outputs.npz \
  --output-dir output/orin/frustum/mini_val_CAM_FRONT_187 \
  --device cuda
```

当前 fixture 的结果为 `max_abs_error=0`、`elements_exceeding_atol=0`。

## Orin：Stage 2 TensorRT

Stage 2 的输入是同一份固定 `features` 和上一步重建的 `pc_hm`，输出为 `depth2`、
`rotation2`、`velocity`、`nuscenes_att`。

```bash
python - <<'PY'
import numpy as np

base = "output/orin/tensorrt/mini_val_CAM_FRONT_187"
features = np.load("output/server/onnx/mini_val_CAM_FRONT_187/features.npy")
pc_hm = np.load("output/orin/frustum/mini_val_CAM_FRONT_187/pc_hm_reconstructed.npy")

assert features.shape == (1, 64, 112, 200) and features.dtype == np.float32
assert pc_hm.shape == (1, 3, 112, 200) and pc_hm.dtype == np.float32
features.tofile(f"{base}/stage2_features.fp32.bin")
pc_hm.tofile(f"{base}/stage2_pc_hm.fp32.bin")
PY

/usr/src/tensorrt/bin/trtexec \
  --onnx=output/server/onnx/mini_val_CAM_FRONT_187/stage2.onnx \
  --saveEngine=output/orin/tensorrt/mini_val_CAM_FRONT_187/stage2.fp32.engine \
  --memPoolSize=workspace:2048 \
  --profilingVerbosity=detailed \
  --exportLayerInfo=output/orin/tensorrt/mini_val_CAM_FRONT_187/stage2.layers.fp32.json \
  --skipInference

/usr/src/tensorrt/bin/trtexec \
  --loadEngine=output/orin/tensorrt/mini_val_CAM_FRONT_187/stage2.fp32.engine \
  --loadInputs=features:output/orin/tensorrt/mini_val_CAM_FRONT_187/stage2_features.fp32.bin,pc_hm:output/orin/tensorrt/mini_val_CAM_FRONT_187/stage2_pc_hm.fp32.bin \
  --warmUp=200 \
  --duration=3 \
  --exportTimes=output/orin/tensorrt/mini_val_CAM_FRONT_187/stage2_perf.fp32.json

python scripts/verify_stage2_tensorrt.py \
  --engine output/orin/tensorrt/mini_val_CAM_FRONT_187/stage2.fp32.engine \
  --features output/server/onnx/mini_val_CAM_FRONT_187/features.npy \
  --pc-hm output/orin/frustum/mini_val_CAM_FRONT_187/pc_hm_reconstructed.npy \
  --fixture-dir output/server/fixtures/mini_val_CAM_FRONT_187 \
  --output-dir output/orin/tensorrt/mini_val_CAM_FRONT_187
```

## 下一步

1. 用 `Stage 1 TRT -> Frustum -> Stage 2 TRT` 的输出进入原始 decode，比较 top-K
   proposal、类别、2D/3D 框、深度、朝向、速度和属性，以判定局部 feature map
   误差是否影响真实检测。
2. 导出多个 fixture，至少覆盖无有效雷达点、低置信度、稀疏/密集目标等情况。
3. 将 Frustum Association 与 decode 迁移到部署侧 C++/CUDA，并复用 fixture 做
   输入输出验证。
4. 为 DLA-34 Backbone 解决 DeformConv TensorRT plugin，或替换可部署骨干；完成后
   才能从原始图像实现全 TensorRT/原生端到端推理。
