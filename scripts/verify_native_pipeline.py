"""
验证 C++ 原生流水线导出的最终检测结果
将 native_pipeline 的 detections.csv 与导出 fixture 中完整 PyTorch 模型保存的
decoded_outputs.npz 按 top-K 排名逐行对比，并可生成原图上的 2D 检测框对比图

示例：
    python scripts/verify_native_pipeline.py \
        --fixture-dir <由 export_fixture 导出的目录 (内部包含 .npy 文件及 PyTorch 的导出参考值)> \
        --detections <由 native_pipeline 导出的检测结果 (.csv)> \
        --visualize --fail-on-mismatch
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import yaml

from _centerfusion import input_path, output_path


# 与 CenterFusion nuScenes 数据集类别顺序一致，class_id 从 1 开始。
CLASS_NAMES = [
    "car", "truck", "bus", "trailer", "construction_vehicle", "pedestrian",
    "motorcycle", "bicycle", "traffic_cone", "barrier",
]
CLASS_COLORS = [
    (68, 114, 196), (92, 92, 205), (65, 184, 255), (110, 133, 237),
    (131, 89, 70), (113, 204, 46), (35, 142, 107), (86, 180, 233),
    (114, 128, 250), (128, 128, 128),
]
REQUIRED_COLUMNS = [
    "score", "class_id", "x1", "y1", "x2", "y2", "depth", "alpha", "yaw",
    "location_x", "location_y", "location_z", "vx", "vy", "vz",
]


def parse_args():
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="Compare native C++ detections.csv with PyTorch fixture.")
    parser.add_argument("--fixture-dir", required=True, help="包含 decoded_outputs.npz 的 fixture 目录")
    parser.add_argument("--detections", required=True, help="C++ 原生流水线写出的 detections.csv")
    parser.add_argument("--output-dir", default=None, help="报告和可视化输出目录")
    parser.add_argument("--atol", type=float, default=1e-3, help="非像素连续字段绝对误差")
    parser.add_argument("--rtol", type=float, default=1e-3, help="非像素连续字段相对误差")
    parser.add_argument("--pixel-atol", type=float, default=0.1, help="2D 框坐标绝对误差，单位为原图像素")
    parser.add_argument("--visualize", action="store_true", help="生成 PyTorch 与 C++ 的 2D 框对比图")
    parser.add_argument("--fail-on-mismatch", action="store_true", help="有不一致时返回非零退出码")
    return parser.parse_args()


def load_threshold(fixture_dir):
    """从 fixture 配置读取 CenterFusion 的最终置信度阈值。"""
    config = yaml.safe_load((fixture_dir / "config.yaml").read_text())
    return float(config["CONF_THRESH"])


def load_native_csv(path):
    """读取 CSV，并转换为与 decoded_outputs 对齐的 numpy 数组。"""
    with path.open(newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None:
            raise ValueError(f"CSV 缺少表头: {path}")
        missing = [name for name in REQUIRED_COLUMNS if name not in reader.fieldnames]
        if missing:
            raise ValueError(f"CSV 缺少字段: {missing}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"CSV 不包含检测记录: {path}")

    def column(name):
        try:
            return np.asarray([float(row[name]) for row in rows], dtype=np.float32)
        except ValueError as error:
            raise ValueError(f"CSV 字段 {name} 存在非浮点值") from error

    # CSV 的每一行保持 C++ DecodeAndPostprocess 的 top-K 顺序。
    return {
        "scores": column("score")[None, :],
        "classIds": column("class_id")[None, :],
        "bboxes": np.stack([column(name) for name in ("x1", "y1", "x2", "y2")], axis=1)[None, :, :],
        "depth": column("depth")[None, :],
        "alpha": column("alpha")[None, :],
        "yaws": column("yaw")[None, :],
        "locations": np.stack(
            [column(name) for name in ("location_x", "location_y", "location_z")], axis=1
        )[None, :, :],
        "velocity": np.stack([column(name) for name in ("vx", "vy", "vz")], axis=1)[None, :, :],
    }


def wrapped_angle_error(expected, actual):
    """计算周期角度的最短差值，避免 pi/-pi 边界产生伪大误差。"""
    return np.abs(np.arctan2(np.sin(actual - expected), np.cos(actual - expected)))


def comparison_report(name, expected, actual, atol, rtol, pixel_atol):
    """给单个 CSV 已导出字段生成误差统计。"""
    if expected.shape != actual.shape:
        return {
            "expected_shape": list(expected.shape),
            "actual_shape": list(actual.shape),
            "passed": False,
            "reason": "shape_mismatch",
        }
    if name == "classIds":
        error = np.abs(expected - actual)
        passed = bool(np.array_equal(expected, actual))
        tolerance = 0.0
    else:
        error = wrapped_angle_error(expected, actual) if name in {"alpha", "yaws"} else np.abs(expected - actual)
        tolerance = pixel_atol if name == "bboxes" else atol
        passed = bool(np.all(error <= tolerance + rtol * np.abs(expected)))
    max_per_rank = error.reshape(error.shape[0], error.shape[1], -1).max(axis=2)
    return {
        "shape": list(actual.shape),
        "atol": tolerance,
        "max_abs_error": float(error.max()),
        "mean_abs_error": float(error.mean()),
        "worst_rank": int(np.argmax(max_per_rank[0])),
        "passed": passed,
    }


def draw_title(image, title):
    """为可视化图添加标题栏。"""
    cv2.rectangle(image, (0, 0), (image.shape[1], 42), (25, 25, 25), -1)
    cv2.putText(image, title, (14, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return image


def draw_detections(image, detections, threshold):
    """在原图绘制超过阈值的 CSV 可表示检测结果。"""
    canvas = image.copy()
    scores = detections["scores"][0]
    class_ids = detections["classIds"][0].astype(np.int64)
    for index in np.flatnonzero(scores >= threshold):
        class_id = int(class_ids[index])
        color = CLASS_COLORS[class_id - 1] if 1 <= class_id <= len(CLASS_COLORS) else (255, 255, 255)
        x1, y1, x2, y2 = np.rint(detections["bboxes"][0, index]).astype(np.int32)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        name = CLASS_NAMES[class_id - 1] if 1 <= class_id <= len(CLASS_NAMES) else str(class_id)
        cv2.putText(
            canvas, f"{name} {scores[index]:.2f}", (x1, max(14, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA,
        )
    return canvas


def write_visualization(fixture_dir, expected, actual, threshold, output_dir):
    """生成 PyTorch 参考与 C++ 原生结果并排的 2D 检测框图。"""
    manifest = json.loads((fixture_dir / "manifest.json").read_text())
    image_path = fixture_dir / Path(manifest["source_image"]).name
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"无法读取 fixture 原图: {image_path}")
    reference = draw_title(draw_detections(image, expected, threshold), "PyTorch reference")
    native = draw_title(draw_detections(image, actual, threshold), "C++ native pipeline")
    path = output_dir / "native_comparison_2d.jpg"
    if not cv2.imwrite(str(path), cv2.hconcat([reference, native])):
        raise RuntimeError(f"无法写入可视化图: {path}")
    return str(path)


def main():
    args = parse_args()
    fixture_dir = input_path(args.fixture_dir)
    detections_path = input_path(args.detections)
    for path in (fixture_dir / "decoded_outputs.npz", fixture_dir / "config.yaml", fixture_dir / "manifest.json", detections_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    with np.load(fixture_dir / "decoded_outputs.npz") as archive:
        expected = {name: archive[name].copy() for name in archive.files}
    actual = load_native_csv(detections_path)
    compared_fields = ["scores", "classIds", "bboxes", "depth", "alpha", "yaws", "locations", "velocity"]
    report = {
        "fixture": str(fixture_dir),
        "detections": str(detections_path),
        "candidate_order": "C++ CSV rows and PyTorch decoded top-K ranks are compared one-to-one.",
        "csv_limitations": [
            "CSV 未导出 centers、dimension、amodal_offset、nuscenes_att、bboxes3d。",
            "这些字段需扩展 C++ 导出格式后才能在文件层验证。",
        ],
        "confidence_threshold": load_threshold(fixture_dir),
        "atol": args.atol,
        "rtol": args.rtol,
        "pixel_atol": args.pixel_atol,
        "fields": {},
    }
    passed = True
    for name in compared_fields:
        entry = comparison_report(name, expected[name], actual[name], args.atol, args.rtol, args.pixel_atol)
        report["fields"][name] = entry
        passed = passed and entry["passed"]

    threshold = report["confidence_threshold"]
    expected_keep = expected["scores"] >= threshold
    actual_keep = actual["scores"] >= threshold
    report["threshold_filter"] = {
        "threshold": threshold,
        "expected_count": int(np.count_nonzero(expected_keep)),
        "actual_count": int(np.count_nonzero(actual_keep)),
        "same_membership": bool(np.array_equal(expected_keep, actual_keep)),
    }
    report["passed"] = passed and report["threshold_filter"]["same_membership"]

    output_dir = output_path(args.output_dir or f"output/orin/native_pipeline/{fixture_dir.name}")
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.visualize:
        report["visualization"] = write_visualization(fixture_dir, expected, actual, threshold, output_dir)
    report_path = output_dir / "native_verification.json"
    report_path.write_text(json.dumps(report, indent=2))

    for name, entry in report["fields"].items():
        if "max_abs_error" in entry:
            print(f"{name:12s} max_abs={entry['max_abs_error']:.6g} mean_abs={entry['mean_abs_error']:.6g} {'PASS' if entry['passed'] else 'FAIL'}")
        else:
            print(f"{name:12s} {entry['reason']} FAIL")
    print(
        "Threshold filter: "
        f"{report['threshold_filter']['actual_count']}/{report['threshold_filter']['expected_count']} "
        f"{'PASS' if report['threshold_filter']['same_membership'] else 'FAIL'}"
    )
    print(f"Saved report: {report_path}")
    if "visualization" in report:
        print(f"Saved visualization: {report['visualization']}")
    print(f"Verification: {'PASS' if report['passed'] else 'FAIL'}")
    if args.fail_on_mismatch and not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
