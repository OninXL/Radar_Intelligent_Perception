# CenterFusion TensorRT C++ Runtime

本目录连接已构建的 Stage 1/Stage 2 TensorRT engine 与
`centerfusion_cpu_postprocess`，提供 CenterFusion 后半段的原生 C++ 推理链路：

```text
features -> Stage 1 TensorRT -> C++ Frustum -> pc_hm -> Stage 2 TensorRT -> C++ decode -> Detection[]
```

当前边界从预计算的 Backbone `features` 开始，尚不包含图像预处理和 Backbone 推理。

## 模块内容

- `NativePipeline`：封装 Stage 1 engine、Frustum、Stage 2 engine 和最终 decode。
- 使用 TensorRT 10 的 `enqueueV3` 与命名 tensor 地址绑定，并在启动时检查静态 I/O
  名称、顺序、数据类型与 shape。
- 将 Stage 1 各 head 从设备端复制到主机，调用 C++ Frustum 构建 `pc_hm`；再将 `pc_hm`
  上传并执行 Stage 2，最后将两阶段结果交由 C++ decode/postprocess 转为 `Detection[]`。
- `centerfusion_native_pipeline`：固定 fixture 的命令行验证程序，负责读取 features、
  `pc_dep`、相机标定，写出中间 `pc_hm` 和最终检测 CSV。

## Tensor 契约

当前实现使用静态 FP32、NCHW、batch=1 engine。固定 fixture 的主张量 shape 为：

| 张量 | shape | 说明 |
| --- | --- | --- |
| `features` | `[1, 64, 112, 200]` | Backbone 输出，也是 Stage 1/2 输入 |
| `pc_dep` | `[1, 3, 112, 200]` | 雷达预处理结果，供 C++ Frustum 使用 |
| `pc_hm` | `[1, 3, 112, 200]` | C++ Frustum 输出，也是 Stage 2 输入 |
| `heatmap` | `[1, 10, 112, 200]` | Stage 1 分类输出 |

Stage 1 输入名为 `features`，输出为 `heatmap`、`reg`、`widthHeight`、`depth`、
`rotation`、`dimension`、`amodal_offset`。Stage 2 输入为 `features`、`pc_hm`，输出为
`depth2`、`rotation2`、`velocity`、`nuscenes_att`。

## 构建

目标设备需要 TensorRT 开发包与 CUDA Runtime：

```bash
cmake -S src/centerfusion_trt_runtime -B build/centerfusion_trt_runtime
cmake --build build/centerfusion_trt_runtime --parallel
ctest --test-dir build/centerfusion_trt_runtime --output-on-failure
```

此工程通过 `add_subdirectory` 构建并链接 CPU 后处理库；CTest 会运行其 smoke test。

## 运行固定 Fixture

```bash
build/centerfusion_trt_runtime/centerfusion_native_pipeline \
  output/orin/tensorrt/mini_val_CAM_FRONT_187/stage1.fp32.engine \
  output/orin/tensorrt/mini_val_CAM_FRONT_187/stage2.fp32.engine \
  output/orin/tensorrt/mini_val_CAM_FRONT_187/stage1_features.fp32.bin \
  output/server/fixtures/mini_val_CAM_FRONT_187/pc_dep.npy \
  output/server/fixtures/mini_val_CAM_FRONT_187/calib.npy \
  1600 900 \
  output/orin/native_pipeline/mini_val_CAM_FRONT_187
```

输出目录包含：

| 文件 | 内容 |
| --- | --- |
| `pc_hm.f32.bin` | C++ Frustum 输出，FP32 原始二进制，shape 为 `[1, 3, 112, 200]` |
| `detections.csv` | 最终 `Detection[]` 的 CSV 序列化，共 100 个 top-K 候选 |

`detections.csv` 每行字段依次为 `score`、`class_id`、原图 2D 框、最终深度、`alpha`、
`yaw`、相机坐标系 3D 中心和旋转后的相机坐标系速度。`class_id` 从 1 开始；该 CSV
未写出尺寸、amodal offset、属性 logits 和 3D 八角点，它们仍存在于内存中的 `Detection`。

## 最终结果验证

以下命令会将 CSV 与 fixture 内完整 PyTorch 模型保存的 `decoded_outputs.npz` 按 top-K
排名逐行比较，并生成原图 2D 对照图：

```bash
python scripts/verify_native_pipeline.py \
  --fixture-dir output/server/fixtures/mini_val_CAM_FRONT_187 \
  --detections output/orin/native_pipeline/mini_val_CAM_FRONT_187/detections.csv \
  --visualize \
  --fail-on-mismatch
```

`mini_val_CAM_FRONT_187` 的实际验证结果如下：

| 字段 | 最大绝对误差 | 结果 |
| --- | ---: | --- |
| `scores` | `1.84e-06` | 通过 |
| `classIds` | `0` | 100 个候选完全一致 |
| `bboxes` | `0.0347 px` | 通过 |
| `depth` / `locations` | `0.0130 m` | 通过 |
| `alpha` / `yaws` | `6.3e-05 rad` | 通过 |
| `velocity` | `2.83e-04` | 通过 |
| `score >= 0.3` | 19 / 19 条 | 成员一致 |

报告写入 `output/orin/native_pipeline/mini_val_CAM_FRONT_187/native_verification.json`，
可视化写入同目录 `native_comparison_2d.jpg`。该图左侧是 PyTorch 参考，右侧是 C++
原生流水线。

## 模块边界与当前实现方式

程序用于固定 shape 的 fixture 验证，生产集成应直接调用 `NativePipeline::Run`，从上层
接收 Backbone 生成的 `features` 与雷达预处理生成的 `pc_dep`。当前版本保留 Stage 1
输出 D2H 和 `pc_hm` H2D 传输，以保持 CPU Frustum 的实现简单并验证数值语义；这属于
实现方式，不改变 `NativePipeline` 的外部输入输出契约。

## 批量 Fixture 运行

`centerfusion_native_batch_pipeline` 为 batch fixture 复用同一对 TensorRT engine 和执行
上下文。它读取每个 fixture 的 `features.npy`、`pc_dep.npy`、`calib.npy` 与 `manifest.json`，
按 fixture 名写入结果目录。`--max-samples` 以 `sample_token` 为单位限制数量，选中的每个
时间戳会包含该批量导出中的全部相机；`--skip-complete` 可在中断后跳过已有完整输出。
`--fixture <名称>` 可只运行一个指定 fixture（可重复传入）；`--debug` 会额外导出原始
heads，仅应在单样本排查时使用。

```bash
# 先运行两个时间戳的六相机冒烟验证。
build/centerfusion_trt_runtime/centerfusion_native_batch_pipeline \
  output/orin/tensorrt/mini_val_CAM_FRONT_187/stage1.fp32.engine \
  output/orin/tensorrt/mini_val_CAM_FRONT_187/stage2.fp32.engine \
  output/server/batch_fixtures/mini_val_model_last \
  output/orin/native_batch/mini_val_model_last \
  --max-samples 2

# 冒烟验证通过后，继续完整 mini_val；已完成的 fixture 不会重复运行。
build/centerfusion_trt_runtime/centerfusion_native_batch_pipeline \
  output/orin/tensorrt/mini_val_CAM_FRONT_187/stage1.fp32.engine \
  output/orin/tensorrt/mini_val_CAM_FRONT_187/stage2.fp32.engine \
  output/server/batch_fixtures/mini_val_model_last \
  output/orin/native_batch/mini_val_model_last \
  --skip-complete
```

每个输出 fixture 包含：

| 文件 | 内容 |
| --- | --- |
| `pc_hm.f32.bin` | C++ Frustum 输出，shape 为 `[1, 3, 112, 200]` |
| `detections.csv` | 人工查看用的部分字段 CSV |
| `detections.json` | `Detection` 全字段，包括尺寸、属性 logits 和 3D 八角点 |

输出根目录还会写入 `batch_run_summary.json`，记录完成、跳过和失败的 fixture。`detections.json`
是后续逐字段批量回归及转换为官方 nuScenes `results.json` 的唯一检测结果输入；不要从 CSV
反推未导出的字段。

服务器端使用以下命令汇总逐 fixture 误差：

```bash
python scripts/verify_native_batch.py \
  --fixtures-root output/server/batch_fixtures/mini_val_model_last \
  --native-root output/orin/native_batch/mini_val_model_last \
  --output-dir output/server/batch_verification/mini_val_model_last \
  --max-samples 2 \
  --fail-on-mismatch
```

该验证会比较全部 decode 字段和 `pc_hm`，并在 `batch_verification.json` 中报告总体及按相机
分组的最大误差、最差 fixture 与失败列表。报告将结果分为三层：

- `strict_topk_passed`：全部 100 个 Top-K 候选的严格数值回归，包含低分候选；
- `final_detection_passed`：仅比较 `score >= CONF_THRESH` 的最终检测字段和属性类别；
- `frustum_passed`：独立比较 C++ `pc_hm` 与 Python 参考。

不要将 `strict_topk_passed=false` 直接解释为最终检测失败。低分候选发生排序或类别重排时，
最终阈值内结果可能仍保持一致。

## 单 Fixture 分段诊断

当批量报告出现 `frustum_passed=false` 或 `final_detection_passed=false` 时，先在 Orin
只重跑该 fixture 并导出诊断 heads。例如排查 `mini_val_CAM_FRONT_121`：

```bash
build/centerfusion_trt_runtime/centerfusion_native_batch_pipeline \
  output/orin/tensorrt/mini_val_CAM_FRONT_187/stage1.fp32.engine \
  output/orin/tensorrt/mini_val_CAM_FRONT_187/stage2.fp32.engine \
  output/server/batch_fixtures/mini_val_model_last \
  output/orin/native_diagnostics/mini_val_model_last \
  --fixture mini_val_CAM_FRONT_121 \
  --debug
```

该输出的 `debug/` 目录包含 Stage1/Stage2 的 FP32 原始 heads、Frustum 的无 NMS
proposal，以及最终 decode 的 NMS proposal。将该 fixture 输出带回服务器后运行：

```bash
python scripts/diagnose_native_fixture.py \
  --fixture-dir output/server/batch_fixtures/mini_val_model_last/mini_val_CAM_FRONT_121 \
  --native-dir output/orin/native_diagnostics/mini_val_model_last/mini_val_CAM_FRONT_121 \
  --output-dir output/server/native_diagnostics/mini_val_model_last/mini_val_CAM_FRONT_121
```

诊断报告会固定执行四组隔离对照：Native Stage1 与 PyTorch Stage1、同一 Native
Stage1 输入下 Python/C++ Frustum、Native Stage2 与 PyTorch Stage2、同一 Native
heads 输入下 Python/C++ decode。`findings` 字段据此指出差异首先出现的阶段。
