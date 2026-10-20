# CenterFusion CPU 后处理基线

本目录提供独立的 C++17 静态库，复现 CenterFusion 部署链路中不属于 TensorRT
网络的后处理逻辑：

```text
Stage 1 输出 -> Frustum Association -> pc_hm -> Stage 2 输出 -> decode/postprocess -> Detection[]
```

它不依赖 TensorRT、CUDA、OpenCV、PyTorch 或 nuScenes SDK。运行时数据以
`centerfusion::Tensor` 表示连续 `float32` NCHW buffer；当前实现与导出的 engine
一致，仅支持 `batch=1`。

本模块的 C++ Frustum 和 decode/postprocess 已完成真实 TensorRT heads 的分段验证和
`mini_val` 批量指标验证。验证边界从预计算 Backbone `features` 开始，不包含 Backbone。

## 模块内容

- `DecodeProposals`：复现 heatmap 的逐类 3x3 NMS、逐类 top-K 及全类别 top-K 排序。
- `BuildFrustumHeatmap`：复现 Python `getPcFrustumHeatmap`，输出 `[3, H, W]` 的
  `pc_hm`，三个通道依次为归一化雷达深度、`vx`、`vz`。
- `DecodeAndPostprocess`：复现单层 Middle Fusion 的 `fusionDecode` 与 `postProcess`。
  它采样 Stage 1 和 Stage 2 各 head，生成 score、类别、2D 框、尺寸、相机坐标系 3D
  中心、深度、`alpha`、`yaw`、速度、属性 logits 与 3D 八角点。
- `Detection`：后处理的内存输出结构。除 CLI 当前导出的 CSV 字段外，还保留尺寸、
  amodal offset、属性 logits、中心点与 3D 八角点，供业务侧直接消费。

## 与原始 Python 的关键语义

- Frustum 候选来自**未执行 NMS**的 Stage 1 heatmap；最终 decode proposal 来自执行
  3x3 NMS 后的 heatmap。两者不能混用。
- Frustum 按 Python 的 top-K 遍历顺序写入 `pc_hm`。候选框重叠时，后写入的候选覆盖
  已有值。
- 最终类别 ID 从 `1` 开始，与 CenterFusion `postProcess` 及 nuScenes 类别表一致；
  heatmap 内部通道 ID 从 `0` 开始。
- 输入输出均为单层检测头的 batch=1 FP32 张量，固定 fixture 的空间大小为 `112 x 200`。

## 公开接口

头文件位于 `include/centerfusion_cpu_postprocess/centerfusion_cpu_postprocess.hpp`。

| 类型或函数 | 作用 |
| --- | --- |
| `Tensor` | 单 batch 的 `[C, H, W]` 连续 FP32 张量 |
| `Calibration` | 行优先的 `3 x 4` 相机投影矩阵 |
| `Stage1Outputs` / `Stage2Outputs` | 各检测头张量的非持有引用集合 |
| `DecodeConfig` | top-K、输出尺度、最大雷达距离、2D 归一化配置 |
| `BuildFrustumHeatmap` | Stage 1、雷达 `pc_dep` 与标定到 `pc_hm` |
| `DecodeAndPostprocess` | 两阶段 head 输出到 `std::vector<Detection>` |

## 构建与测试

```bash
cmake -S src/centerfusion_cpu_postprocess -B build/centerfusion_cpu_postprocess
cmake --build build/centerfusion_cpu_postprocess --parallel
ctest --test-dir build/centerfusion_cpu_postprocess --output-on-failure
```

`centerfusion_cpu_postprocess_smoke_test` 使用确定性合成数据，覆盖 proposal 提取、
Frustum heatmap 和 decode/postprocess 主路径。CTest 已通过。

## 已完成验证结果

本库已通过 `centerfusion_trt_runtime` 接入真实 Stage 1/Stage 2 TensorRT engine，使用
`mini_val_CAM_FRONT_187` fixture 完成原生链路验证：

| 验证项 | 对照 | 结果 |
| --- | --- | --- |
| Frustum `pc_hm` | Python 重建与完整 PyTorch 捕获值 | 最大绝对误差 `5.96e-08`，非零元素数均为 `2364` |
| 最终类别 | PyTorch `decoded_outputs.npz` | 100 个 top-K 候选完全一致 |
| 阈值检测集合 | `score >= 0.3` 的 PyTorch 结果 | 均为 19 条，成员一致 |
| 2D 框 | PyTorch 最终结果 | 最大绝对误差 `0.0347` 原图像素 |
| 深度与 3D 中心 | PyTorch 最终结果 | 最大绝对误差 `0.0130 m` |
| 朝向与速度 | PyTorch 最终结果 | 最大绝对误差分别为 `6.3e-05 rad`、`2.83e-04` |

以上误差包含 TensorRT 网络输出与原始 PyTorch 输出之间的 FP32/TF32 数值差异；它们不等同于
CPU 后处理单独引入的误差。完整报告由 `scripts/verify_native_pipeline.py` 生成。

批量 `mini_val_model_last` 诊断进一步完成了实现归因。对
`mini_val_CAM_FRONT_121`，Python Frustum 与 C++ Frustum 在相同 Native Stage 1 heads
下的 `pc_hm` 完全一致；Python decode 与 C++ decode 在相同 Native Stage 1/Stage 2 heads
下的最终字段也完全一致。该结果确认 CPU 后处理逻辑没有引入观测到的差异。局部差异首先来自
Stage 1 TensorRT 数值，并可通过 Frustum 的离散候选选择传递至 Stage 2。

在全部 486 个相机 fixture（81 个 `mini_val` sample）上，使用相同坐标转换和官方 nuScenes
评估，PyTorch 参考为 `mAP=0.28972485`、`NDS=0.35549418`，native 后半段为
`mAP=0.28972010`、`NDS=0.35548955`。差值分别为 `-4.74e-06` 和 `-4.63e-06`，确认当前
C++ 后处理与 TensorRT 后半段的局部数值差异没有形成可观测的整体指标退化。

## 模块边界

本库只负责后处理数值逻辑，不读取 `.npy/.npz` 文件，不分配 CUDA buffer，也不执行
TensorRT 推理。文件适配、GPU buffer 管理和 engine 调用由
`src/centerfusion_trt_runtime/` 负责。
