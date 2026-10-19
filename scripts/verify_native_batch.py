"""批量验证 CenterFusion 原生后半段输出与 PyTorch fixture 参考的一致性。

输入是服务器端批量 fixture 与 Orin C++ batch runner 的输出目录。每个 fixture 对比：
1. C++ Frustum 的 pc_hm.f32.bin 与 pc_hm_reference.npy；
2. C++ detections.json 的全部 Detection 字段与 decoded_outputs.npz。

示例：
    python scripts/verify_native_batch.py \
        --fixtures-root output/server/batch_fixtures/mini_val_model_last \
        --native-root output/orin/native_batch/mini_val_model_last \
        --output-dir output/server/batch_verification/mini_val_model_last \
        --fail-on-mismatch
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

from _centerfusion import input_path, output_path


# PyTorch decode 字段到 C++ detections.json 字段的映射。
DETECTION_FIELDS = {
    "scores": "score",
    "classIds": "class_id",
    "centers": "center",
    "bboxes": "bbox",
    "dimension": "dimension",
    "amodal_offset": "amodal_offset",
    "nuscenes_att": "attribute_logits",
    "velocity": "velocity",
    "depth": "depth",
    "alpha": "alpha",
    "locations": "location",
    "yaws": "yaw",
    "bboxes3d": "bbox3d",
}
PIXEL_FIELDS = {"centers", "bboxes"}
ANGLE_FIELDS = {"alpha", "yaws"}


def parse_args():
    """解析批量验证参数。"""
    parser = argparse.ArgumentParser(description="Verify native batch outputs against PyTorch fixtures.")
    parser.add_argument("--fixtures-root", required=True, help="服务器端 batch_manifest.json 所在目录")
    parser.add_argument("--native-root", required=True, help="C++ batch runner 的输出根目录")
    parser.add_argument("--output-dir", required=True, help="验证报告目录")
    parser.add_argument("--max-samples", type=int, default=None, help="只检查前 N 个 sample_token")
    parser.add_argument("--atol", type=float, default=1e-3, help="非像素字段绝对误差")
    parser.add_argument("--rtol", type=float, default=1e-3, help="非像素字段相对误差")
    parser.add_argument("--pixel-atol", type=float, default=0.1, help="2D 框和中心坐标的像素绝对误差")
    parser.add_argument("--pc-atol", type=float, default=1e-5, help="pc_hm 的绝对误差")
    parser.add_argument("--fail-on-mismatch", action="store_true", help="存在失败 fixture 时返回非零退出码")
    return parser.parse_args()


def wrapped_angle_error(expected, actual):
    """计算周期角度最短差，避免 pi 与 -pi 边界造成伪差异。"""
    return np.abs(np.arctan2(np.sin(actual - expected), np.cos(actual - expected)))


def select_entries(batch_manifest, max_samples):
    """按 manifest 原始顺序选择完整 sample_token，避免拆开同一时刻的六路相机。"""
    entries = batch_manifest["fixtures"]
    if max_samples is None:
        return entries
    if max_samples <= 0:
        raise ValueError("--max-samples 必须为正数")
    selected_tokens = []
    for entry in entries:
        token = entry["sample_token"]
        if token not in selected_tokens:
            if len(selected_tokens) == max_samples:
                break
            selected_tokens.append(token)
    allowed = set(selected_tokens)
    return [entry for entry in entries if entry["sample_token"] in allowed]


def load_actual_detections(path, expected_count):
    """读取完整 C++ Detection JSON，恢复成与 decoded_outputs 相同的张量形状。"""
    content = json.loads(path.read_text())
    rows = content.get("detections")
    if not isinstance(rows, list):
        raise ValueError("detections.json 缺少 detections 数组")
    if len(rows) != expected_count:
        raise ValueError(f"Detection 数量不匹配，期望 {expected_count}，实际 {len(rows)}")
    ranks = [int(row.get("rank", -1)) for row in rows]
    if ranks != list(range(expected_count)):
        raise ValueError("detections.json rank 必须是连续的 top-K 顺序")

    actual = {}
    for expected_name, json_name in DETECTION_FIELDS.items():
        try:
            values = [row[json_name] for row in rows]
        except KeyError as error:
            raise ValueError(f"detections.json 缺少字段: {json_name}") from error
        array = np.asarray(values, dtype=np.float32)
        actual[expected_name] = array[None, ...]
    return actual


def field_report(name, expected, actual, atol, rtol, pixel_atol):
    """生成一个解码字段的误差报告。"""
    if expected.shape != actual.shape:
        return {
            "expected_shape": list(expected.shape),
            "actual_shape": list(actual.shape),
            "passed": False,
            "reason": "shape_mismatch",
        }
    if name == "classIds":
        error = np.abs(expected - actual)
        tolerance = 0.0
        passed = bool(np.array_equal(expected, actual))
    else:
        error = wrapped_angle_error(expected, actual) if name in ANGLE_FIELDS else np.abs(expected - actual)
        tolerance = pixel_atol if name in PIXEL_FIELDS else atol
        passed = bool(np.all(error <= tolerance + rtol * np.abs(expected)))
    per_rank = error.reshape(error.shape[0], error.shape[1], -1).max(axis=2)
    return {
        "shape": list(actual.shape),
        "max_abs_error": float(error.max()),
        "mean_abs_error": float(error.mean()),
        "worst_rank": int(np.argmax(per_rank[0])),
        "atol": tolerance,
        "passed": passed,
    }


def pc_hm_report(reference_path, native_path, atol):
    """验证 C++ Frustum 输出与 PyTorch pc_hm 参考。"""
    expected = np.load(reference_path)
    actual_flat = np.fromfile(native_path, dtype=np.float32)
    if actual_flat.size != expected.size:
        return {
            "expected_shape": list(expected.shape),
            "actual_elements": int(actual_flat.size),
            "passed": False,
            "reason": "shape_mismatch",
        }
    actual = actual_flat.reshape(expected.shape)
    error = np.abs(expected - actual)
    return {
        "shape": list(expected.shape),
        "max_abs_error": float(error.max()),
        "mean_abs_error": float(error.mean()),
        "nonzero_expected": int(np.count_nonzero(expected)),
        "nonzero_actual": int(np.count_nonzero(actual)),
        "atol": atol,
        "passed": bool(np.all(error <= atol)),
    }


def load_threshold(fixture_dir):
    """从每个 fixture 配置读取最终置信度阈值。"""
    return float(yaml.safe_load((fixture_dir / "config.yaml").read_text())["CONF_THRESH"])


def update_aggregate(aggregate, sensor, field_name, report, fixture_name):
    """维护总体与按相机分组的最大误差、失败计数。"""
    if "max_abs_error" not in report:
        aggregate[field_name]["shape_errors"] += 1
        return
    entry = aggregate[field_name]
    entry["checked"] += 1
    if not report["passed"]:
        entry["failed"] += 1
    if report["max_abs_error"] > entry["max_abs_error"]:
        entry["max_abs_error"] = report["max_abs_error"]
        entry["worst_fixture"] = fixture_name
        entry["worst_rank"] = report.get("worst_rank")
    sensor_entry = entry["by_sensor"][sensor]
    sensor_entry["checked"] += 1
    sensor_entry["max_abs_error"] = max(sensor_entry["max_abs_error"], report["max_abs_error"])
    if not report["passed"]:
        sensor_entry["failed"] += 1


def new_aggregate_entry():
    """构造字段汇总的初始状态。"""
    return {
        "checked": 0,
        "failed": 0,
        "shape_errors": 0,
        "max_abs_error": 0.0,
        "worst_fixture": None,
        "worst_rank": None,
        "by_sensor": defaultdict(lambda: {"checked": 0, "failed": 0, "max_abs_error": 0.0}),
    }


def main():
    args = parse_args()
    fixtures_root = input_path(args.fixtures_root)
    native_root = input_path(args.native_root)
    output_dir = output_path(args.output_dir)
    batch_manifest_path = fixtures_root / "batch_manifest.json"
    if not batch_manifest_path.is_file():
        raise FileNotFoundError(batch_manifest_path)
    if not native_root.is_dir():
        raise FileNotFoundError(native_root)
    batch_manifest = json.loads(batch_manifest_path.read_text())
    entries = select_entries(batch_manifest, args.max_samples)

    aggregate = defaultdict(new_aggregate_entry)
    fixture_reports = []
    failed_fixtures = []
    for index, entry in enumerate(entries, start=1):
        fixture_name = entry["fixture"]
        fixture_dir = fixtures_root / fixture_name
        native_dir = native_root / fixture_name
        report = {
            "fixture": fixture_name,
            "sample_token": entry["sample_token"],
            "sensor": entry["sensor"],
            "passed": False,
        }
        try:
            with np.load(fixture_dir / "decoded_outputs.npz") as archive:
                expected = {name: archive[name].copy() for name in DETECTION_FIELDS}
            actual = load_actual_detections(native_dir / "detections.json", expected["scores"].shape[1])
            report["decoded_fields"] = {}
            decoded_passed = True
            for field_name in DETECTION_FIELDS:
                field = field_report(
                    field_name, expected[field_name], actual[field_name], args.atol, args.rtol, args.pixel_atol
                )
                report["decoded_fields"][field_name] = field
                update_aggregate(aggregate, entry["sensor"], field_name, field, fixture_name)
                decoded_passed = decoded_passed and field["passed"]

            report["pc_hm"] = pc_hm_report(
                fixture_dir / "pc_hm_reference.npy", native_dir / "pc_hm.f32.bin", args.pc_atol
            )
            update_aggregate(aggregate, entry["sensor"], "pc_hm", report["pc_hm"], fixture_name)
            threshold = load_threshold(fixture_dir)
            expected_keep = expected["scores"] >= threshold
            actual_keep = actual["scores"] >= threshold
            report["threshold_filter"] = {
                "threshold": threshold,
                "expected_count": int(np.count_nonzero(expected_keep)),
                "actual_count": int(np.count_nonzero(actual_keep)),
                "same_membership": bool(np.array_equal(expected_keep, actual_keep)),
            }
            report["passed"] = decoded_passed and report["pc_hm"]["passed"] and report["threshold_filter"]["same_membership"]
        except (FileNotFoundError, KeyError, ValueError, json.JSONDecodeError) as error:
            report["error"] = str(error)
        fixture_reports.append(report)
        if not report["passed"]:
            failed_fixtures.append(fixture_name)
        status = "PASS" if report["passed"] else "FAIL"
        print(f"[{index}/{len(entries)}] {status} {fixture_name}")

    # defaultdict 无法直接 JSON 序列化，显式转为普通字典。
    aggregate_json = {}
    for field_name, entry in aggregate.items():
        aggregate_json[field_name] = {**entry, "by_sensor": dict(entry["by_sensor"])}
    summary = {
        "fixtures_root": str(fixtures_root),
        "native_root": str(native_root),
        "selected_fixture_count": len(entries),
        "passed_fixture_count": len(entries) - len(failed_fixtures),
        "failed_fixture_count": len(failed_fixtures),
        "failed_fixtures": failed_fixtures,
        "atol": args.atol,
        "rtol": args.rtol,
        "pixel_atol": args.pixel_atol,
        "pc_atol": args.pc_atol,
        "fields": aggregate_json,
        "passed": not failed_fixtures,
        "fixtures": fixture_reports,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "batch_verification.json"
    report_path.write_text(json.dumps(summary, indent=2))
    print(
        f"批量验证结束: 通过={summary['passed_fixture_count']} "
        f"失败={summary['failed_fixture_count']} 报告={report_path}"
    )
    if args.fail_on_mismatch and not summary["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
