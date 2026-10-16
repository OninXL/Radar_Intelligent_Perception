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
| Orin | `Stage 1 TRT -> Frustum -> Stage 2 TRT -> 原始 decode` | 100 个 NMS/top-K proposal 的类别/位置完全一致；`score >= 0.3` 的 19 个检测集合一致；所有最终字段通过 |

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

## Orin：完整 decode 验证

`verify_decode_pipeline.py` 不执行 TensorRT engine，而是读取以上两个验证器保存的
Stage 1/Stage 2 输出，运行原始 CenterFusion `fusionDecode` 和 `postProcess`，再与
fixture 中完整 PyTorch 模型保存的 `decoded_outputs.npz` 比较。它先严格比较 NMS 后
top-K proposal 的类别和 feature-map 位置，再比较最终 2D/3D 框、深度、朝向、速度和
nuScenes 属性。`centers` 和 2D `bboxes` 使用 `0.1` 原图像素绝对容差，其余连续量
沿用 `atol=rtol=1e-3`。

```bash
python scripts/verify_decode_pipeline.py \
  --fixture-dir output/server/fixtures/mini_val_CAM_FRONT_187 \
  --stage1-outputs output/orin/tensorrt/mini_val_CAM_FRONT_187/stage1_tensorrt_outputs.npz \
  --stage2-outputs output/orin/tensorrt/mini_val_CAM_FRONT_187/stage2_tensorrt_outputs.npz \
  --output-dir output/orin/decode/mini_val_CAM_FRONT_187 \
  --fail-on-mismatch
```

当前 fixture 的结果：proposal source location 完全一致，`score >= 0.3` 的候选数均为
`19`；最大 2D 框误差为 `0.031` 原图像素。结果写入
`decoded_tensorrt_outputs.npz` 和 `decode_verification.json`。

命令加入 `--visualize` 会额外输出 `decoded_comparison_2d.jpg` 与
`decoded_comparison_bev.jpg`，分别左右比较 PyTorch/TRT 的原图 2D 检测框和 BEV 3D 框。

## C++ CPU 基线

`src/centerfusion_cpu_postprocess/` 是独立的 C++17 工程，当前不依赖 TensorRT、CUDA、
OpenCV、PyTorch 或 nuScenes SDK。它以连续 `float32` NCHW buffer 为接口，已实现单 batch
的 Stage 1 NMS/top-K、Frustum Association、Stage 2 采样和 decode/postprocess；Frustum
保留原始 Python 的候选遍历与覆盖顺序。其 synthetic smoke test 已通过：

```bash
cmake -S src/centerfusion_cpu_postprocess -B build/centerfusion_cpu_postprocess
cmake --build build/centerfusion_cpu_postprocess
ctest --test-dir build/centerfusion_cpu_postprocess --output-on-failure
```

## 下一步

1. 为 `src/centerfusion_cpu_postprocess/` 添加现有 fixture 的二进制输入适配器，逐项比较
   C++ 的 `pc_hm`、proposal 和最终 decoded 输出；不需要新增 fixture。
2. 在 C++ fixture 验证通过后，接入 TensorRT 的 device/host buffer；仅当 profile 证明
   Frustum 是瓶颈时，再将它替换为保持覆盖顺序的 CUDA 实现。
3. 为 DLA-34 Backbone 解决 DeformConv TensorRT plugin，或替换可部署骨干；完成后
   才能从原始图像实现全 TensorRT/原生端到端推理。
