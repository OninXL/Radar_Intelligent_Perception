# Radar Intelligent Perception

面向 Jetson Orin 的 CenterFusion 雷达-相机 3D 目标检测部署与验证项目。本项目将
CenterFusion 的后半段推理拆分为 TensorRT 网络和原生 C++ 后处理模块，并以 nuScenes
`mini_val` 数据集验证部署结果与 PyTorch 参考的一致性。

## 项目范围

```text
image -> Backbone -> features -> Stage 1 -> Frustum Association -> pc_hm -> Stage 2 -> decode/postprocess
```

当前部署与验证边界从预计算的 Backbone `features` 开始：Stage 1 和 Stage 2 使用 TensorRT，
Frustum Association 与 decode/postprocess 使用 C++17 实现。图像预处理和 DLA-34 Backbone
不属于本轮 TensorRT 化范围。

## 已完成工作

- 完成 CenterFusion Frustum Association 与 decode/postprocess 的 C++17 实现，并通过独立
  smoke test 和固定 fixture 验证。
- 完成 Stage 1/Stage 2 ONNX 导出、Orin TensorRT engine 接入，以及 C++ 原生后半段推理链路。
- 完成 `mini_val` 批量验证：486 路相机 fixture，覆盖 81 个 sample 和六路相机。
- 完成坐标转换、六相机结果合并与官方 nuScenes Detection 评估。

在该验证边界内，PyTorch 参考与 Orin native 的官方指标如下：

| 指标 | PyTorch | Orin native | 差值（native - PyTorch） |
| --- | ---: | ---: | ---: |
| mAP | 0.28972485 | 0.28972010 | -0.00000474 |
| NDS | 0.35549418 | 0.35548955 | -0.00000463 |

局部 TensorRT 数值与 Frustum 离散候选差异已被观测到，但未形成可观测的整体 mAP/NDS 退化。
该结论不覆盖 Backbone 推理。

## 目录结构

```text
configs/                              项目配置
scripts/                              fixture 导出、模块验证、批量评估与诊断脚本
src/centerfusion_cpu_postprocess/     C++ Frustum 与 decode/postprocess 静态库
src/centerfusion_trt_runtime/         TensorRT Stage 1/2 与 C++ 后处理运行时
third_party/CenterFusionDetect3D/     CenterFusionDetect3D 参考实现与本地 nuScenes devkit
output/                               本地生成的 fixture、engine、验证与评估结果（不入库）
```

详细的部署验证记录见 [scripts/SUMMARY.md](scripts/SUMMARY.md)。模块接口、构建和批量运行说明
见 [C++ 后处理 README](src/centerfusion_cpu_postprocess/README.md) 与
[TensorRT Runtime README](src/centerfusion_trt_runtime/README.md)。

## 参考项目

本项目参考并本地集成以下开源项目：

- [HengWeiBin/CenterFusionDetect3D](https://github.com/HengWeiBin/CenterFusionDetect3D)：
  CenterFusion 模型、数据处理、配置和 PyTorch 参考实现。
- [nutonomy/nuscenes-devkit](https://github.com/nutonomy/nuscenes-devkit)：nuScenes 数据读取、
  坐标定义与官方 Detection 指标评估。

CenterFusion 的原始论文为 [CenterFusion: Center-based Radar and Camera Fusion for 3D Object Detection](https://arxiv.org/abs/2011.04841)。

## 开发环境

服务器端已验证环境：

| 组件 | 版本或配置 |
| --- | --- |
| OS | Ubuntu 22.04 系列，x86_64 |
| Python | 3.9.25（Conda 环境） |
| PyTorch | 2.7.1，CUDA 11.8 build |
| GPU | NVIDIA GeForce RTX 4090 |
| CMake / C++ | CMake 3.22.1，GCC 11.4，C++17 |

Orin 端使用 JetPack 随系统提供的 CUDA 与 TensorRT；TensorRT engine 与 GPU 架构、CUDA 和
TensorRT 版本绑定，必须在目标 Orin 从 ONNX 构建。C++ Runtime 要求 CMake 3.16+、C++17、
CUDA Runtime 和 TensorRT 开发包。

## 环境配置

### 服务器端

建议使用 Python 3.9 的 Conda 环境，并安装与本机 CUDA 驱动兼容的 PyTorch。以下命令提供与
当前验证环境相同的依赖方向；PyTorch 安装命令应按服务器实际 CUDA 版本调整。

```bash
conda create -n centerfusion python=3.9
conda activate centerfusion

conda install lightning pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia
pip install yacs numpy pycocotools opencv-python tqdm pyquaternion wandb fvcore thop colorama pypcd4
pip install cachetools descartes fire matplotlib Pillow scikit-learn scipy "Shapely~=2.0.3" parameterized
sudo apt-get install -y ffmpeg libsm6 libxext6
```

项目脚本通过 `scripts/_centerfusion.py` 优先导入仓库内的 nuScenes devkit。不要在该环境中额外
安装 PyPI 的 `nuscenes-devkit` 来替代它，否则可能与项目随附 evaluator 的接口版本不一致。

nuScenes 数据集不随仓库分发。下载并接受 nuScenes 使用条款后，将数据解压至：

```text
third_party/CenterFusionDetect3D/data/nuscenes/
  maps/
  samples/
  sweeps/
  v1.0-mini/
  v1.0-trainval/        # 使用完整训练/验证集时需要
```

数据转换、训练和原始 PyTorch 评估请使用 `third_party/CenterFusionDetect3D/` 中的配置与入口。
例如：

```bash
cd third_party/CenterFusionDetect3D
python src/convert_nuScenes.py
python src/main.py --cfg configs/centerfusion_debug.yaml
```

### Orin 端

使用 JetPack 自带 TensorRT，不要通过 Conda 或 PyPI 替换系统 CUDA/TensorRT 组件。用于运行
Python 验证工具的轻量环境可使用系统 Python：

```bash
/usr/bin/python3 -m venv --system-site-packages .venv-rip
source .venv-rip/bin/activate
python -m pip install yacs pyquaternion
```

## 构建

CPU 后处理库：

```bash
cmake -S src/centerfusion_cpu_postprocess -B build/centerfusion_cpu_postprocess
cmake --build build/centerfusion_cpu_postprocess --parallel
ctest --test-dir build/centerfusion_cpu_postprocess --output-on-failure
```

TensorRT Runtime（在安装 CUDA 与 TensorRT 开发包的 Orin 上）：

```bash
cmake -S src/centerfusion_trt_runtime -B build/centerfusion_trt_runtime
cmake --build build/centerfusion_trt_runtime --parallel
ctest --test-dir build/centerfusion_trt_runtime --output-on-failure
```

## 验证与评估

批量 fixture 由服务器端导出并在 Orin 运行 native pipeline。回传 `detections.json` 后，使用
以下脚本生成官方 nuScenes 结果：

```bash
python scripts/export_nuscenes_batch_results.py \
  --fixtures-root output/server/batch_fixtures/mini_val_model_last \
  --source pytorch \
  --output-path output/server/nuscenes_evaluation/mini_val_model_last/pytorch_results.json

python scripts/export_nuscenes_batch_results.py \
  --fixtures-root output/server/batch_fixtures/mini_val_model_last \
  --native-root output/orin/native_batch/mini_val_model_last \
  --source native \
  --output-path output/server/nuscenes_evaluation/mini_val_model_last/native_results.json
```

该脚本复用 CenterFusion 的 `nuScenes.getEvalFormatItem` 坐标转换。官方评估使用每相机
Top-100 候选、每 sample 合并后 Top-500 的结果；`CONF_THRESH=0.3` 仅用于可视化，不应用于
mAP/NDS 计算。

使用仓库内 devkit 执行官方 Detection evaluator：

```bash
PYTHONPATH=third_party/CenterFusionDetect3D/src/nuscenes-devkit/python-sdk \
python third_party/CenterFusionDetect3D/src/nuscenes-devkit/python-sdk/nuscenes/eval/detection/evaluate.py \
  output/server/nuscenes_evaluation/mini_val_model_last/native_results.json \
  --output_dir output/server/nuscenes_evaluation/mini_val_model_last/native_metrics \
  --eval_set mini_val \
  --dataroot third_party/CenterFusionDetect3D/data/nuscenes \
  --version v1.0-mini \
  --plot_examples 0 \
  --render_curves 0
```

将输入结果改为 `pytorch_results.json` 并使用独立的输出目录，可得到 PyTorch 基线指标。

## 许可证与第三方组件

本项目自有代码采用 [Apache License 2.0](LICENSE)。`third_party/` 中的组件继续适用各自的原始许可证，不因根目录许可证而改变：

- `third_party/CenterFusionDetect3D/`：MIT License，见其 [LICENSE](third_party/CenterFusionDetect3D/LICENSE)。
- `third_party/CenterFusionDetect3D/src/nuscenes-devkit/`：Apache License 2.0，见其
  [LICENSE.txt](third_party/CenterFusionDetect3D/src/nuscenes-devkit/LICENSE.txt)。
- nuScenes 数据集、模型权重和 TensorRT engine 分别受其提供方条款或运行环境约束，不随本项目
  的 Apache-2.0 授权重新分发。

完整归属说明见 [NOTICE](NOTICE)。
