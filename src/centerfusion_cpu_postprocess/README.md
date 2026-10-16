# CenterFusion CPU 后处理基线

本目录是独立的 C++17 工程，用于实现当前 CenterFusion 部署链路中不属于
TensorRT 网络的部分：

```text
Stage 1 输出 -> Frustum Association -> pc_hm -> Stage 2 输出 -> decode/postprocess
```

该工程故意不依赖 TensorRT、CUDA、OpenCV、PyTorch 或 nuScenes SDK。输入为
`centerfusion::Tensor` 表示的连续 `float32` NCHW buffer；当前仅支持 batch=1，
与已有 fixture 和 TRT engine 保持一致。

## 当前实现

- `DecodeProposals`：复现单层 `heatmap` 的 3x3 NMS、按类别 top-K 和全类别 top-K。
- `BuildFrustumHeatmap`：复现 `getPcFrustumHeatmap`。它使用**未 NMS 的** Stage 1
  heatmap 取 top-K，并保留原 Python 逐候选覆盖 `pc_hm` 的顺序。
- `DecodeAndPostprocess`：复现当前 Middle Fusion 的单层 `fusionDecode` 和
  `postProcess`。它从 Stage 1 读取 proposal、2D 框、尺寸和 amodal offset，从 Stage 2
  读取 `depth2`、`rotation2`、velocity 与属性 logits，并计算最终的相机坐标、yaw、速度
  方向和 3D box。

因此它不只是 Frustum 实现，也包含部署侧完整 decode/postprocess 核心逻辑。

当前尚未实现的部分：

- 读取现有 `.npy/.npz` fixture 的二进制适配器与逐项数值回归测试。
- TensorRT 的 device/host buffer 绑定。
- CUDA Frustum kernel、批量推理、完整 Backbone TensorRT 化。

接口先保持 CPU 版本，后续 CUDA 实现应复用同一输入输出契约，以保证业务代码无需修改。

## 构建与测试

```bash
cmake -S src/centerfusion_cpu_postprocess -B build/centerfusion_cpu_postprocess
cmake --build build/centerfusion_cpu_postprocess
ctest --test-dir build/centerfusion_cpu_postprocess --output-on-failure
```

smoke test 使用确定性合成输入，覆盖候选提取、Frustum heatmap 生成和 decode/postprocess。
下一步将复用已有 fixture 的输出，比较 C++ 的 `pc_hm`、proposal 和最终检测结果。
