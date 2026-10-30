# CenterFusion CPU 后处理

该 C++17 静态库复现不属于 TensorRT 网络的 CenterFusion 后处理：

```text
Stage 1 heads -> Frustum Association -> pc_hm -> Stage 2 heads -> decode/postprocess -> Detection[]
```

运行时张量为连续的 FP32 NCHW buffer，仅支持 `batch=1`。本模块不依赖 TensorRT、CUDA、PyTorch、OpenCV 或 nuScenes SDK。

## 接口与语义

公共头文件为 `include/centerfusion_cpu_postprocess/centerfusion_cpu_postprocess.hpp`。

| 接口 | 作用 |
| --- | --- |
| `Tensor` / `Calibration` | 单 batch `[C,H,W]` 张量与 `3x4` 相机投影矩阵 |
| `Stage1Outputs` / `Stage2Outputs` | 两阶段检测头的非持有张量引用 |
| `DecodeConfig` | top-K、输出尺寸、最大雷达距离和 2D 坐标配置 |
| `BuildFrustumHeatmap` | 由 Stage 1、`pc_dep` 和标定生成 `pc_hm` |
| `DecodeAndPostprocess` | 两阶段 heads 解码为 `std::vector<Detection>` |

- Frustum 使用**未 NMS**的 Stage 1 heatmap；最终 decode 使用经 `3x3` NMS 的 heatmap，二者不可混用。
- Frustum 候选按 Python top-K 顺序写入，重叠区域由后写入候选覆盖。
- heatmap 的类别通道从 `0` 开始；最终 `Detection::class_id` 从 `1` 开始，与 CenterFusion 和 nuScenes 类别编号一致。

## 构建与测试

```bash
cmake -S src/centerfusion_cpu_postprocess -B build/centerfusion_cpu_postprocess
cmake --build build/centerfusion_cpu_postprocess --parallel
ctest --test-dir build/centerfusion_cpu_postprocess --output-on-failure
```

`centerfusion_cpu_postprocess_smoke_test` 使用确定性合成输入覆盖 proposal、Frustum 和 decode 主路径。

## 关键验证结果

通过 `centerfusion_trt_runtime` 接入真实 TensorRT heads 后，固定 fixture `mini_val_CAM_FRONT_187` 的结果如下：

| 项目 | 结果 |
| --- | --- |
| Frustum `pc_hm` | 与 Python 参考最大绝对误差 `5.96e-08` |
| Top-100 类别 | 完全一致 |
| `score >= 0.3` 检测 | `19 / 19`，成员一致 |
| 2D 框 | 最大绝对误差 `0.0347 px` |
| 深度和 3D 中心 | 最大绝对误差 `0.0130 m` |

这些数值包含网络 FP32/TF32 输出差异，不代表 CPU 后处理单独引入的误差。完整 Backbone TRT 的批量指标见仓库根目录 [SUMMARY.md](../../SUMMARY.md)。

## 边界

本库只实现 CPU 数值逻辑，不处理 `.npy/.npz` I/O、CUDA buffer 或 TensorRT engine。完整 `image -> Detection[]` 调度、插件加载和文件适配在 `src/centerfusion_trt_runtime/`。
