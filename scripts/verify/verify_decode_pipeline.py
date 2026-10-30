"""
使用 Stage1 和 Stage2 的 TensorRT 输出执行原始 CenterFusion 解码流程并验证结果
最终将解码结果与导出 fixture 时从完整 PyTorch 模型捕获的 decoded_outputs.npz 进行对比验证。

使用示例:
    python scripts/verify/verify_decode_pipeline.py \
        --fixture-dir <fixture 目录> \
        --stage1-outputs <stage1_tensorrt_outputs.npz 路径> \
        --stage2-outputs <stage2_tensorrt_outputs.npz 路径> \
        --output-dir <decode 输出及其对比结果导出目录> \
        --visualize \
        --fail-on-mismatch
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

SCRIPTS_ROOT = Path(__file__).resolve().parents[1]
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))

from _centerfusion import bootstrap_centerfusion, input_path, output_path

bootstrap_centerfusion()

from model import fusionDecode
from model.utils import nms, topk
from utils.postProcess import postProcess


# Stage1输出头列表：热图、偏移、宽高、深度、旋转角、尺寸、amodal偏移
STAGE1_NAMES = [
    "heatmap",
    "reg",
    "widthHeight",
    "depth",
    "rotation",
    "dimension",
    "amodal_offset",
]
# Stage2输出头列表：第二次深度估计、第二次旋转估计、速度、nuScenes属性
STAGE2_NAMES = ["depth2", "rotation2", "velocity", "nuscenes_att"]
# nuScenes 类别定义
VEHICLE_CLASSES = {1, 2, 3, 4, 5}  # 车辆类
CYCLE_CLASSES = {7, 8}  # 自行车/摩托车类
PEDESTRIAN_CLASSES = {6}  # 行人类
CLASS_NAMES = [
    "car",
    "truck",
    "bus",
    "trailer",
    "construction_vehicle",
    "pedestrian",
    "motorcycle",
    "bicycle",
    "traffic_cone",
    "barrier",
]
CLASS_COLORS = [
    (68, 114, 196),
    (92, 92, 205),
    (65, 184, 255),
    (110, 133, 237),
    (131, 89, 70),
    (113, 204, 46),
    (35, 142, 107),
    (86, 180, 233),
    (114, 128, 250),
    (128, 128, 128),
]


def parse_args():
    """解析命令行入参"""
    parser = argparse.ArgumentParser(
        description="Run original CenterFusion decode on TensorRT outputs and compare it with a fixture."
    )
    parser.add_argument("--fixture-dir", required=True)
    parser.add_argument("--stage1-outputs", required=True)
    parser.add_argument("--stage2-outputs", required=True)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--atol", type=float, default=1e-3)
    parser.add_argument("--rtol", type=float, default=1e-3)
    parser.add_argument(
        "--pixel-atol",
        type=float,
        default=0.1,
        help="Absolute tolerance for decoded centers and 2D boxes in original-image pixels.",
    )
    parser.add_argument(
        "--fail-on-mismatch",
        action="store_true",
        help="Exit with status 1 when proposal or decoded-output verification fails.",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Write side-by-side 2D and BEV comparisons above CONF_THRESH.",
    )
    return parser.parse_args()


def load_named_arrays(path, names):
    """从 .npz 文件加载指定名称的数组"""
    with np.load(path) as archive:
        missing = [name for name in names if name not in archive]
        if missing:
            raise KeyError(f"{path} is missing tensors: {missing}")
        return {name: archive[name].copy() for name in names}


def load_fixture_stage1(path):
    """从 fixture 加载 PyTorch Stage1 真值输出（带 layer0_ 前缀）"""
    with np.load(path / "pytorch_outputs.npz") as archive:
        missing = [f"layer0_{name}" for name in STAGE1_NAMES if f"layer0_{name}" not in archive]
        if missing:
            raise KeyError(f"Fixture lacks Stage 1 tensors: {missing}")
        return {name: archive[f"layer0_{name}"].copy() for name in STAGE1_NAMES}


def load_decode_settings(fixture_dir):
    """从 fixture 配置文件加载解码所需的模型参数"""
    config_path = fixture_dir / "config.yaml"
    if not config_path.is_file():
        raise FileNotFoundError(f"Fixture config not found: {config_path}")
    config = yaml.safe_load(config_path.read_text())
    model = config["MODEL"]
    return {
        "output_size": tuple(model["OUTPUT_SIZE"]),
        "k": int(model["K"]),
        "norm2d": bool(model["NORM_2D"]),
        "conf_thresh": float(config["CONF_THRESH"]),
    }


def load_original_image_size(fixture_dir):
    """从 fixture manifest 和原始图像读取图像尺寸"""
    manifest = json.loads((fixture_dir / "manifest.json").read_text())
    image_path = fixture_dir / Path(manifest["source_image"]).name
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Fixture source image not found or unreadable: {image_path}")
    height, width = image.shape[:2]
    return width, height


@torch.no_grad()
def proposals_from_heatmap(heatmap, k):
    """从热图提取 NMS 后的 top-K 候选框源位置（与 fusionDecode 内部使用的相同逻辑）"""
    suppressed = nms(heatmap)
    scores, indices, class_ids, ys, xs = topk(suppressed, K=k)
    return {
        "scores": scores.cpu().numpy(),
        "indices": indices.cpu().numpy(),
        "class_ids": class_ids.cpu().numpy(),
        "xs": xs.cpu().numpy(),
        "ys": ys.cpu().numpy(),
    }


def proposal_report(expected, actual, atol, rtol):
    """生成候选框对比报告（比较源位置、类别、得分）"""
    exact_names = ["indices", "class_ids", "xs", "ys"]
    exact = {name: bool(np.array_equal(expected[name], actual[name])) for name in exact_names}
    score_error = np.abs(expected["scores"] - actual["scores"])
    score_matches = bool(np.allclose(expected["scores"], actual["scores"], atol=atol, rtol=rtol))
    changed = np.flatnonzero(
        (expected["indices"].reshape(-1) != actual["indices"].reshape(-1))
        | (expected["class_ids"].reshape(-1) != actual["class_ids"].reshape(-1))
    )
    differences = []
    for flat_index in changed[:10]:
        batch, rank = np.unravel_index(flat_index, expected["indices"].shape)
        differences.append(
            {
                "batch": int(batch),
                "rank": int(rank),
                "expected": {
                    "class_id": int(expected["class_ids"][batch, rank]),
                    "x": int(expected["xs"][batch, rank]),
                    "y": int(expected["ys"][batch, rank]),
                    "score": float(expected["scores"][batch, rank]),
                },
                "actual": {
                    "class_id": int(actual["class_ids"][batch, rank]),
                    "x": int(actual["xs"][batch, rank]),
                    "y": int(actual["ys"][batch, rank]),
                    "score": float(actual["scores"][batch, rank]),
                },
            }
        )
    return {
        "exact_fields": exact,
        "score_max_abs_error": float(score_error.max()),
        "score_mean_abs_error": float(score_error.mean()),
        "scores_passed": score_matches,
        "source_locations_passed": all(exact.values()),
        "first_differences": differences,
        "passed": all(exact.values()) and score_matches,
    }


def wrapped_angle_error(expected, actual):
    """计算角度误差（处理角度的周期性）"""
    return np.abs(np.arctan2(np.sin(actual - expected), np.cos(actual - expected)))


def array_report(name, expected, actual, atol, rtol, pixel_atol):
    """生成单个数组对比报告（计算误差统计并判断是否通过）"""
    if expected.shape != actual.shape:
        raise ValueError(f"{name}: expected shape {expected.shape}, got {actual.shape}")
    effective_atol = max(atol, pixel_atol) if name in {"centers", "bboxes"} else atol
    # 对于角度类型（alpha、yaws），使用角度误差计算
    if name in {"alpha", "yaws"}:
        error = wrapped_angle_error(expected, actual)
        matches = bool(np.all(error <= effective_atol + rtol * np.abs(expected)))
    elif name == "classIds":
        error = np.abs(expected - actual)
        matches = bool(np.array_equal(expected, actual))  # 类别ID必须完全匹配
    else:
        error = np.abs(expected - actual)
        matches = bool(np.allclose(expected, actual, atol=effective_atol, rtol=rtol))
    return {
        "shape": list(actual.shape),
        "atol": effective_atol,
        "max_abs_error": float(error.max()),
        "mean_abs_error": float(error.mean()),
        "matching_elements": int(
            np.count_nonzero(error <= effective_atol + rtol * np.abs(expected))
        ),
        "total_elements": int(error.size),
        "passed": matches,
    }


def attribute_ids(class_ids, logits):
    """根据类别ID解码 nuScenes 属性（不同类别取 logits 不同部分的 argmax）"""
    attributes = np.full(class_ids.shape, -1, dtype=np.int64)
    for index in np.ndindex(class_ids.shape):
        class_id = int(class_ids[index])
        values = logits[index]
        if class_id in CYCLE_CLASSES:  # 自行车/摩托车：属性ID 1-2
            attributes[index] = int(np.argmax(values[:2]) + 1)
        elif class_id in PEDESTRIAN_CLASSES:  # 行人：属性ID 3-5
            attributes[index] = int(np.argmax(values[2:5]) + 3)
        elif class_id in VEHICLE_CLASSES:  # 车辆：属性ID 6-8
            attributes[index] = int(np.argmax(values[5:8]) + 6)
    return attributes


def threshold_report(expected, actual, threshold):
    """生成置信度阈值过滤报告（比较阈值过滤前后的检测数量是否一致）"""
    expected_keep = expected["scores"] >= threshold
    actual_keep = actual["scores"] >= threshold
    changed = np.flatnonzero(expected_keep.reshape(-1) != actual_keep.reshape(-1))
    return {
        "threshold": threshold,
        "expected_count": int(np.count_nonzero(expected_keep)),
        "actual_count": int(np.count_nonzero(actual_keep)),
        "same_membership": bool(np.array_equal(expected_keep, actual_keep)),
        "changed_ranks": [int(value) for value in changed[:20]],
    }


def draw_title(image, title):
    """在图像顶部绘制标题栏"""
    cv2.rectangle(image, (0, 0), (image.shape[1], 42), (25, 25, 25), -1)
    cv2.putText(image, title, (14, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return image


def draw_2d_detections(image, detections, threshold):
    """在图像上绘制 2D 检测框和类别"""
    canvas = image.copy()
    scores = detections["scores"][0]
    class_ids = detections["classIds"][0].astype(np.int64)

    # 绘制每个置信度大于阈值的检测框
    for index in np.flatnonzero(scores >= threshold):
        class_id = int(class_ids[index])
        color = CLASS_COLORS[class_id - 1] if 1 <= class_id <= len(CLASS_COLORS) else (255, 255, 255)
        x1, y1, x2, y2 = np.rint(detections["bboxes"][0, index]).astype(np.int32)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        name = CLASS_NAMES[class_id - 1] if 1 <= class_id <= len(CLASS_NAMES) else str(class_id)
        cv2.putText(
            canvas,
            f"{name} {scores[index]:.2f}",
            (x1, max(14, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )
    return canvas


def render_bev(detections, threshold, title, extent=50.0, scale=8):
    """渲染 BEV视图，绘制 3D 检测框的投影"""
    size = int(extent * 2 * scale)
    canvas = np.full((size, size, 3), 245, dtype=np.uint8)
    origin = np.array([size // 2, size - 40], dtype=np.float32)
    for distance in range(0, int(extent) + 1, 10):
        y = int(origin[1] - distance * scale)
        cv2.line(canvas, (0, y), (size - 1, y), (215, 215, 215), 1)
        cv2.putText(canvas, f"{distance}m", (6, max(15, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (90, 90, 90), 1)
    cv2.line(canvas, (int(origin[0]), 42), (int(origin[0]), size - 1), (180, 180, 180), 1)
    cv2.circle(canvas, tuple(origin.astype(np.int32)), 6, (0, 0, 0), -1)

    scores = detections["scores"][0]
    class_ids = detections["classIds"][0].astype(np.int64)
    for index in np.flatnonzero(scores >= threshold):
        corners = detections["bboxes3d"][0, index, :4, :][:, [0, 2]]
        pixels = np.empty_like(corners)
        pixels[:, 0] = origin[0] + corners[:, 0] * scale
        pixels[:, 1] = origin[1] - corners[:, 1] * scale
        pixels = np.rint(pixels).astype(np.int32)
        class_id = int(class_ids[index])
        color = CLASS_COLORS[class_id - 1] if 1 <= class_id <= len(CLASS_COLORS) else (255, 255, 255)
        cv2.polylines(canvas, [pixels.reshape(-1, 1, 2)], True, color, 2, cv2.LINE_AA)
        cv2.putText(canvas, f"{scores[index]:.2f}", tuple(pixels.mean(axis=0).astype(np.int32)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1)
    return draw_title(canvas, title)


def write_visualizations(fixture_dir, expected, actual, threshold, output_dir):
    """生成 2D 和 BEV 对比图并保存"""
    manifest = json.loads((fixture_dir / "manifest.json").read_text())
    image_path = fixture_dir / Path(manifest["source_image"]).name
    source = cv2.imread(str(image_path))
    if source is None:
        raise FileNotFoundError(f"Fixture source image not found or unreadable: {image_path}")

    expected_2d = draw_title(draw_2d_detections(source, expected, threshold), "PyTorch reference")
    actual_2d = draw_title(draw_2d_detections(source, actual, threshold), "TensorRT pipeline")
    two_d_path = output_dir / "decoded_comparison_2d.jpg"
    cv2.imwrite(str(two_d_path), cv2.hconcat([expected_2d, actual_2d]))

    expected_bev = render_bev(expected, threshold, "PyTorch reference BEV")
    actual_bev = render_bev(actual, threshold, "TensorRT pipeline BEV")
    bev_path = output_dir / "decoded_comparison_bev.jpg"
    cv2.imwrite(str(bev_path), cv2.hconcat([expected_bev, actual_bev]))
    return [str(two_d_path), str(bev_path)]


def main():
    args = parse_args()
    fixture_dir = input_path(args.fixture_dir)
    stage1_path = input_path(args.stage1_outputs)
    stage2_path = input_path(args.stage2_outputs)
    # 检查所有必需的文件是否存在
    required_files = [
        fixture_dir / "pytorch_outputs.npz",
        fixture_dir / "decoded_outputs.npz",
        fixture_dir / "calib.npy",
        fixture_dir / "manifest.json",
        stage1_path,
        stage2_path,
    ]
    for path in required_files:
        if not path.is_file():
            raise FileNotFoundError(path)

    # 加载解码参数和各阶段输出
    settings = load_decode_settings(fixture_dir)
    reference_stage1 = load_fixture_stage1(fixture_dir)  # PyTorch 真值
    actual_stage1 = load_named_arrays(stage1_path, STAGE1_NAMES)  # TensorRT Stage1
    actual_stage2 = load_named_arrays(stage2_path, STAGE2_NAMES)  # TensorRT Stage2
    # 从真值和实际热图分别提取候选框位置
    expected_proposals = proposals_from_heatmap(torch.from_numpy(reference_stage1["heatmap"]), settings["k"])
    actual_proposals = proposals_from_heatmap(torch.from_numpy(actual_stage1["heatmap"]), settings["k"])

    if actual_stage1["heatmap"].shape[0] != 1:
        raise ValueError("This fixture verifier currently supports batch size 1 only")

    # 将 Stage1 和 Stage2 输出合并并转为 torch tensor
    outputs = {
        name: torch.from_numpy(value)
        for name, value in {**actual_stage1, **actual_stage2}.items()
    }
    # 执行 CenterFusion fusionDecode（解码检测头输出）
    decoded = fusionDecode(
        [outputs],
        outputSize=settings["output_size"],
        K=settings["k"],
        norm2d=settings["norm2d"],
    )

    # 执行后处理（将输出映射到原图坐标和相机坐标系）
    width, height = load_original_image_size(fixture_dir)
    decoded = postProcess(
        decoded,
        np.array([width / 2.0, height / 2.0], dtype=np.float32),
        float(max(width, height)),
        *settings["output_size"],
        torch.from_numpy(np.load(fixture_dir / "calib.npy")).float(),
    )
    actual_decoded = {name: value.detach().cpu().numpy() for name, value in decoded.items()}

    # 加载 PyTorch 导出的真值解码结果
    with np.load(fixture_dir / "decoded_outputs.npz") as archive:
        expected_decoded = {name: archive[name].copy() for name in archive.files}

    # 检查解码结果的键是否一致
    missing = sorted(set(expected_decoded) - set(actual_decoded))
    unexpected = sorted(set(actual_decoded) - set(expected_decoded))
    if missing or unexpected:
        raise KeyError(f"Decoded keys differ. Missing={missing}, unexpected={unexpected}")

    # 构建验证报告
    report = {
        "fixture": str(fixture_dir),
        "stage1_outputs": str(stage1_path),
        "stage2_outputs": str(stage2_path),
        "settings": settings,
        "image_size": {"width": width, "height": height},
        "atol": args.atol,
        "rtol": args.rtol,
        "pixel_atol": args.pixel_atol,
        "proposals": proposal_report(expected_proposals, actual_proposals, args.atol, args.rtol),
        "decoded_outputs": {},
    }
    decoded_passed = True
    # 逐个字段对比解码输出
    for name in expected_decoded:
        entry = array_report(
            name,
            expected_decoded[name],
            actual_decoded[name],
            args.atol,
            args.rtol,
            args.pixel_atol,
        )
        report["decoded_outputs"][name] = entry
        decoded_passed = decoded_passed and entry["passed"]

    # 验证 nuScenes 属性解码是否正确
    expected_attributes = attribute_ids(expected_decoded["classIds"], expected_decoded["nuscenes_att"])
    actual_attributes = attribute_ids(actual_decoded["classIds"], actual_decoded["nuscenes_att"])
    report["attributes"] = {
        "same_ids": bool(np.array_equal(expected_attributes, actual_attributes)),
        "checked_detections": int(np.count_nonzero(expected_attributes >= 0)),
        "expected_ids": expected_attributes.tolist(),
        "actual_ids": actual_attributes.tolist(),
    }
    # 验证置信度阈值过滤后的检测数量是否一致
    report["confidence_threshold"] = threshold_report(expected_decoded, actual_decoded, settings["conf_thresh"])
    # 综合判断是否通过验证
    report["passed"] = (
        report["proposals"]["passed"]
        and decoded_passed
        and report["attributes"]["same_ids"]
        and report["confidence_threshold"]["same_membership"]
    )

    # 保存 TensorRT 解码结果和验证报告
    output_dir = output_path(args.output_dir or f"output/orin/decode/{fixture_dir.name}")
    output_dir.mkdir(parents=True, exist_ok=True)

    # 如果启用可视化，则生成 2D 和 BEV 对比图
    if args.visualize:
        report["visualizations"] = write_visualizations(
            fixture_dir,
            expected_decoded,
            actual_decoded,
            settings["conf_thresh"],
            output_dir,
        )
    np.savez_compressed(output_dir / "decoded_tensorrt_outputs.npz", **actual_decoded)
    (output_dir / "decode_verification.json").write_text(json.dumps(report, indent=2))

    # 打印验证结果摘要
    print(f"Proposal source locations: {'PASS' if report['proposals']['source_locations_passed'] else 'FAIL'}")
    print(f"Proposal scores: {'PASS' if report['proposals']['scores_passed'] else 'FAIL'}")
    for name, entry in report["decoded_outputs"].items():
        print(
            f"{name:16s} max_abs={entry['max_abs_error']:.6g} "
            f"mean_abs={entry['mean_abs_error']:.6g} {'PASS' if entry['passed'] else 'FAIL'}"
        )
    print(f"Saved decoded outputs: {output_dir / 'decoded_tensorrt_outputs.npz'}")
    print(f"Saved report: {output_dir / 'decode_verification.json'}")
    for path in report.get("visualizations", []):
        print(f"Saved visualization: {path}")
    print(f"Verification: {'PASS' if report['passed'] else 'FAIL'}")
    if args.fail_on_mismatch and not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
