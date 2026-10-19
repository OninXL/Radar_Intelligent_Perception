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
| Orin | `Stage 1 TRT -> Python Frustum -> Stage 2 TRT -> 原始 decode` | 100 个 NMS/top-K proposal 的类别/位置完全一致；`score >= 0.3` 的 19 个检测集合一致；所有最终字段通过 |
| Orin | `Stage 1 TRT -> C++ Frustum -> Stage 2 TRT -> C++ decode` | 原生 C++ 流水线已打通，CSV 与完整 PyTorch decode 的已导出字段全部通过 |

Stage 1、Stage 2 的逐元素 TensorRT 报告使用 `atol=rtol=1e-3`。部分未被
Frustum/top-K 使用的位置会超出该严格门限，因此不能仅以整张 feature map
的 `allclose` 判定最终检测是否变化。Stage 1 经过 Frustum 后 `pc_hm` 完全
一致，说明当前 fixture 的候选框选择和雷达关联未受这些误差影响。

当前原生 C++ 链路的边界是 `features`：Frustum 与 decode/postprocess 已完成并完成
fixture 验证。完整模型 TensorRT 化尚未完成，因为 DLA-34 Backbone 使用
`torchvision::deform_conv2d`，需要 TensorRT DeformConv plugin 或替换可部署骨干。

## 批量回归与分段定位

`mini_val_model_last` 的 486 路相机 batch 输出已使用增强验证器重新分析。验证结果必须
区分严格调试回归、最终检测输出和 Frustum 语义，不能只使用一个通过/失败计数：

| 验证层级 | 结果 | 含义 |
| --- | ---: | --- |
| 全 Top-K 严格回归 | 356 / 486 | 所有 100 个候选、所有字段及 `pc_hm` 均在当前容差内 |
| 最终阈值内检测 | 471 / 486 | `score >= 0.3` 的数量、类别、字段和属性类别均通过 |
| Frustum `pc_hm` | 458 / 486 | 28 个 fixture 仍需定位 C++ Frustum 或 Stage1 数值触发的离散选择 |

15 个最终检测失败中，`mini_val_CAM_FRONT_121` 的阈值内深度最大差约 `2.34 m`，应作为
首个分段定位样本。其余严格失败多数由低分 Top-K 候选重排或小幅连续值漂移造成，不能据此
宣称存在漏检、类别错误或 mAP/NDS 回归。

为定位差异，Native C++ 运行器支持 `--fixture <名称> --debug`。该模式只运行一个 fixture，
导出 Stage1/Stage2 原始 heads 及两组 proposal；服务器端
`scripts/diagnose_native_fixture.py` 会执行以下隔离链路：

```text
Native Stage1 -> Python Frustum  ┐
                                 ├-> 比较 C++ Frustum 与参考 pc_hm
Native Stage1 -> C++ Frustum    ┘

Native Stage1 + Native Stage2 -> Python decode
Native Stage1 + Native Stage2 -> C++ decode
```

这个对照可将问题分别归因到 Stage1 TensorRT、C++ Frustum、Stage2 对输入的响应或 C++ decode，
避免直接放宽容差掩盖语义差异。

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

output/orin/native_pipeline/mini_val_CAM_FRONT_187/
  pc_hm.f32.bin                         # C++ Frustum 输出，Stage 2 输入
  detections.csv                        # C++ 最终 Detection[] 的 CSV 序列化
  native_verification.json              # CSV 对完整 PyTorch decode 的验证报告
  native_comparison_2d.jpg              # PyTorch/C++ 原图检测框对照图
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

## C++ 原生流水线验证

`src/centerfusion_trt_runtime/` 已将两个 TensorRT engine 与 C++ Frustum、C++ decode
连接为 `NativePipeline`。固定 fixture 的 CLI 从预计算 `features`、`pc_dep` 与标定开始，
生成 `pc_hm.f32.bin` 和 `detections.csv`。

```bash
cmake -S src/centerfusion_trt_runtime -B build/centerfusion_trt_runtime
cmake --build build/centerfusion_trt_runtime --parallel
ctest --test-dir build/centerfusion_trt_runtime --output-on-failure

build/centerfusion_trt_runtime/centerfusion_native_pipeline \
  output/orin/tensorrt/mini_val_CAM_FRONT_187/stage1.fp32.engine \
  output/orin/tensorrt/mini_val_CAM_FRONT_187/stage2.fp32.engine \
  output/orin/tensorrt/mini_val_CAM_FRONT_187/stage1_features.fp32.bin \
  output/server/fixtures/mini_val_CAM_FRONT_187/pc_dep.npy \
  output/server/fixtures/mini_val_CAM_FRONT_187/calib.npy \
  1600 900 \
  output/orin/native_pipeline/mini_val_CAM_FRONT_187

python scripts/verify_native_pipeline.py \
  --fixture-dir output/server/fixtures/mini_val_CAM_FRONT_187 \
  --detections output/orin/native_pipeline/mini_val_CAM_FRONT_187/detections.csv \
  --visualize --fail-on-mismatch
```

该验证将 C++ CSV 与 PyTorch `decoded_outputs.npz` 逐排名对比。当前结果：100 个类别完全
一致；`score >= 0.3` 的检测集合均为 19 条；2D 框最大误差 `0.0347 px`；深度与 3D
中心最大误差 `0.0130 m`；朝向最大误差 `6.3e-05 rad`；速度最大误差 `2.83e-04`。
C++ Frustum 生成的 `pc_hm` 与 Python 参考最大绝对误差为 `5.96e-08`。

CSV 为可读的最终结果接口，但未覆盖 `Detection` 内的尺寸、amodal offset、属性 logits 和
3D 八角点。内存接口保留这些字段；若需要文件级全字段回归，应增加结构化 JSON 或二进制
调试导出。

## 推进顺序

1. 建立多样本**等价性回归集**：从已有候选样本中挑选不同类别、距离、遮挡和雷达点密度的
   样本，逐样本导出 fixture，复用当前 C++ 验证器检查 `pc_hm`、候选排序和最终字段。该步骤
   检查部署实现的泛化正确性，规模可先控制在 20 至 50 个样本。
2. 进行 Backbone TensorRT 化的可行性实现与逐层/最终 `features` 对齐验证。它是当前从原始
   图像端到端部署的唯一主链缺口；重点是 DLA-34 的 `torchvision::deform_conv2d` 对应的
   TensorRT plugin 或经过精度重新验证的可部署替代骨干。
3. Backbone 接通、图像预处理与雷达预处理纳入同一原生 runner 后，在完整验证集执行 nuScenes
   官方评测，报告 mAP、NDS 和各类别/距离分段指标。此时指标才代表完整部署系统，而不是
   “PyTorch Backbone + 原生后半段”的混合链路。
4. 基于端到端 profile 决定是否将 Frustum 改为 CUDA。当前 CPU 版本先保证了语义正确性，
   且 GPU/CPU 往返是否值得消除应由耗时数据决定。
