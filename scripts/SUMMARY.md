# CenterFusion 分阶段部署验证

本目录脚本已完成 CenterFusion 后半段部署链路的分段、批量与指标验证。验证使用服务器端
导出的 PyTorch Backbone `features`，在 Orin 执行 Stage 1 TensorRT、C++ Frustum、Stage 2
TensorRT 和 C++ decode/postprocess，并在服务器端完成数值归因和官方 nuScenes 评估。

部署边界：

```text
image -> Backbone -> features -> Stage 1 -> Frustum Association -> pc_hm -> Stage 2 -> decode/postprocess
```

`features` 为 `float32 [1, 64, 112, 200]`，`pc_hm` 为
`float32 [1, 3, 112, 200]`。Stage 1 和 Stage 2 是静态 TensorRT 网络；
Frustum Association 与 decode/postprocess 是部署侧应用逻辑，不是 TensorRT
network。

## 已完成验证结论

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
一致，说明固定 fixture 的候选框选择和雷达关联未受这些误差影响。

已完成的官方 Orin 原生指标验证仍从预计算的 `features` 开始：Frustum 与 decode/postprocess
已完成原生实现和批量验证。DLA-34 Backbone 的服务器端导出准备已完成；仓库也已包含 TensorRT
DeformConv plugin、FP32 CUDA 核心和 smoke test。尚待在目标 Orin 上以本节 ONNX 契约实际完成
parser、engine、feature 数值回归及端到端指标验证，因此本文既有 Orin 指标结论不包含 Backbone。

## Backbone：服务器端导出准备

针对 DLA-34 聚合层中的 `torchvision::deform_conv2d`，服务器端已完成自定义 ONNX 节点的
导出契约与结构验证。该工作只改变 Backbone 的 ONNX 表示，不改变 PyTorch 模型、checkpoint、
Stage 1/Stage 2 ONNX 或既有原生 C++ 后处理。

### 已完成内容

- 新增 `scripts/inspect_backbone_dcn.py`：加载与 fixture 一致的配置和 checkpoint，只执行
  `forwardBackbone`，通过 hook 记录全部 DeformConv 的静态参数和真实运行时张量 shape。
- 新增 `scripts/onnx_deform_conv.py`：为
  `torchvision::deform_conv2d` 注册 legacy TorchScript ONNX symbolic，映射为
  `com.centerfusion::ModulatedDeformConv`，自定义域版本为 `1`。
- 更新 `scripts/export_onnx_modules.py`：新增 `--register-dcn-symbolic`；导出后使用 ONNX
  checker 检查自定义域、节点数、输入数与属性集合。
- 参考 fixture `mini_val_CAM_FRONT_187` 已确认 Backbone 边界为
  `image float32 [1,3,448,800] -> features float32 [1,64,112,200]`；共有 `16` 个 DCNv2 调用。
- 当前环境的实际来源算子 schema 为：

  ```text
  torchvision::deform_conv2d(
    input, weight, offset, mask, bias,
    stride_h, stride_w, pad_h, pad_w,
    dilation_h, dilation_w, groups, offset_groups, use_mask
  ) -> Tensor
  ```

### ONNX / TensorRT 插件契约

每个 `com.centerfusion::ModulatedDeformConv` 节点有五个 NCHW 输入，顺序固定为：

```text
input, offset, mask, weight, bias
```

`conv_offset_mask`、`Split`、`Concat` 与 `Sigmoid` 仍为标准 ONNX 节点。`mask` 已是 Sigmoid
输出，TensorRT plugin 必须直接使用该 `[0,1]` mask，不能再次执行 Sigmoid。权重和 bias 是 ONNX
常量输入，plugin 不得将其硬编码到 `.so`。

每个节点还带有以下整数属性：

```text
kernel_h, kernel_w,
stride_h, stride_w,
pad_h, pad_w,
dilation_h, dilation_w,
groups, offset_groups, use_mask
```

`kernel_h/kernel_w` 从静态 `OIHW` weight shape 提取。当前 16 个节点均为 `kernel=3x3`、
`stride=1`、`pad=1`、`dilation=1`、`groups=1`、`offset_groups=1`、`use_mask=1`；实际运行时
`offset` 为 `[B,18,H,W]`，`mask` 为 `[B,9,H,W]`。

### 导出与验证

在服务器的 `centerfusion` 环境执行：

```bash
# 用于导出算子契约
python scripts/inspect_backbone_dcn.py \
  --fixture-dir output/server/fixtures/mini_val_CAM_FRONT_187 \
  --output output/server/onnx/mini_val_CAM_FRONT_187/backbone_probe/dcn_contract.json \
  --device cuda

# 导出各模型onnx图模型
python scripts/export_onnx_modules.py \
  --cfg third_party/CenterFusionDetect3D/configs/centerfusion_debug.yaml \
  --fixture-dir output/server/fixtures/mini_val_CAM_FRONT_187 \
  --output-dir output/server/onnx/mini_val_CAM_FRONT_187/backbone_symbolic \
  --attempt-backbone --register-dcn-symbolic --require-backbone --verify
```

成功导出的 `backbone.onnx` 包含 `16` 个 `com.centerfusion::ModulatedDeformConv` 节点，且
输出保持 `[1,64,112,200]`。`export_manifest.json` 会记录节点数量、域版本、输入顺序和
ONNX Runtime 验证状态。

ONNX Runtime 尚未实现 `com.centerfusion::ModulatedDeformConv` kernel，因此 Backbone 的
`--verify` 会有意跳过 ONNX Runtime 数值执行；这不是导出失败。Backbone 数值验证的正确位置是
Orin：加载同一契约的 TensorRT plugin、构建 engine 后，将其输出和 fixture 内的 PyTorch
`features.npy` 比较，再接入现有 Stage 1 -> Frustum -> Stage 2 -> decode 批量回归。

### 当前交接边界

以下服务器侧产物应随同 Orin plugin 开发交接：

```text
output/server/onnx/mini_val_CAM_FRONT_187/backbone_probe/
  dcn_contract.json                  # 16 个模块的真实参数和运行时 shape

output/server/onnx/mini_val_CAM_FRONT_187/backbone_symbolic/
  backbone.onnx                      # 含 16 个自定义 DCN 节点
  features.npy                       # 同图像的 PyTorch Backbone 基准输出
  export_manifest.json               # 导出及 ONNX 图结构检查结果
```

下一阶段在 Orin 使用仓库现有 plugin 实现完成 ONNX parser、engine 构建和 feature 数值回归。
构建 engine 与 C++ 运行时反序列化时均须加载并注册同一 plugin `.so`。

## 批量回归与分段定位

`mini_val_model_last` 的 486 路相机 batch 输出已使用增强验证器重新分析。验证结果必须
区分严格调试回归、最终检测输出和 Frustum 语义，不能只使用一个通过/失败计数：

| 验证层级 | 结果 | 含义 |
| --- | ---: | --- |
| 全 Top-K 严格回归 | 356 / 486 | 所有 100 个候选、所有字段及 `pc_hm` 均在当前容差内 |
| 最终阈值内检测 | 471 / 486 | `score >= 0.3` 的数量、类别、字段和属性类别均通过 |
| Frustum `pc_hm` | 458 / 486 | 28 个 fixture 出现离散关联差异，已由单样本诊断归因到 Stage 1 TensorRT 数值变化触发的候选选择变化 |

15 个阈值内检测差异中，`mini_val_CAM_FRONT_121` 已完成分段诊断。结论是 C++ Frustum 在
相同 Native Stage 1 heads 下与 Python 完全一致，C++ decode 在相同 Native heads 下也完全
一致；差异首先来自 Stage 1 TensorRT 的数值变化，并被 Frustum 的离散候选选择放大。其余
严格失败主要由低分 Top-K 候选重排或小幅连续值漂移造成，不能据此宣称存在漏检、类别错误或
mAP/NDS 回归。

本次定位使用 Native C++ 运行器的 `--fixture <名称> --debug`，导出 Stage1/Stage2 原始
heads 及两组 proposal；服务器端 `scripts/diagnose_native_fixture.py` 已执行以下隔离链路：

```text
Native Stage1 -> Python Frustum  ┐
                                 ├-> 比较 C++ Frustum 与参考 pc_hm
Native Stage1 -> C++ Frustum    ┘

Native Stage1 + Native Stage2 -> Python decode
Native Stage1 + Native Stage2 -> C++ decode
```

该对照已将差异归因到 Stage1 TensorRT 数值与其后的离散 Frustum 选择，而非 C++ Frustum 或
C++ decode 的逻辑复现错误。Stage2 输出存在上游 `pc_hm` 已变化的条件，不能据此单独判定
Stage2 TensorRT 存在独立错误。

## 全量官方指标

`mini_val_model_last` 的 486 路相机 fixture 对应 81 个 nuScenes `mini_val` sample。转换使用
项目现有的 `nuScenes.getEvalFormatItem` 坐标变换，保留每相机 Top-100 合法候选，按 sample
合并六路相机并按官方规则截取 Top-500。两侧均提交 40,500 个检测框；评估未使用
`CONF_THRESH=0.3`，因为该配置在项目中只用于可视化，不属于官方 mAP/NDS 计算。

| 指标 | PyTorch 参考 | Orin native | native - PyTorch |
| --- | ---: | ---: | ---: |
| mAP | 0.28972485 | 0.28972010 | -0.00000474 |
| NDS | 0.35549418 | 0.35548955 | -0.00000463 |
| mATE | 0.70581827 | 0.70591086 | +0.00009259 |
| mASE | 0.48650430 | 0.48647991 | -0.00002439 |
| mAOE | 0.59536961 | 0.59533749 | -0.00003212 |
| mAVE | 0.79193444 | 0.79192418 | -0.00001026 |
| mAAE | 0.31405586 | 0.31405262 | -0.00000324 |

因此，当前 `mini_val` 全量结果确认：局部数值和离散候选差异存在，但在已验证的后半段部署
边界内没有形成可观测的整体 mAP/NDS 退化。指标文件位于
`output/server/nuscenes_evaluation/mini_val_model_last/{pytorch,native}_metrics/metrics_summary.json`；
转换与复现入口为 `scripts/export_nuscenes_batch_results.py`。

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

固定 fixture 的结果为 `max_abs_error=0`、`elements_exceeding_atol=0`。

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

固定 fixture 的结果：proposal source location 完全一致，`score >= 0.3` 的候选数均为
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

