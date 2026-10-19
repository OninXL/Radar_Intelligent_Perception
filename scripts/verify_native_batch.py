"""批量验证 CenterFusion 原生后半段输出与 PyTorch fixture 参考的一致性。

输入是服务器端批量 fixture 与 Orin C++ batch runner 的输出目录。每个 fixture 输出三类结论：
1. 全部 Top-K 的严格回归结果，用于发现低分候选重排和浮点漂移；
2. score >= CONF_THRESH 的最终检测结果，用于判断实际业务输出是否变化；
3. C++ Frustum 的 pc_hm.f32.bin 与 pc_hm_reference.npy 的独立结果。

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
VEHICLE_CLASSES = {1, 2, 3, 4, 5}
CYCLE_CLASSES = {7, 8}
PEDESTRIAN_CLASSES = {6}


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


def field_report(name, expected, actual, atol, rtol, pixel_atol, rank_indices=None):
    """生成一个解码字段的误差报告，可只检查指定的 top-K rank。"""
    if expected.shape != actual.shape:
        return {
            "expected_shape": list(expected.shape),
            "actual_shape": list(actual.shape),
            "passed": False,
            "reason": "shape_mismatch",
        }
    if rank_indices is not None:
        expected = expected[:, rank_indices, ...]
        actual = actual[:, rank_indices, ...]
    if expected.shape[1] == 0:
        return {
            "shape": list(actual.shape),
            "checked_rank_count": 0,
            "max_abs_error": 0.0,
            "mean_abs_error": 0.0,
            "worst_rank": None,
            "atol": 0.0 if name == "classIds" else (pixel_atol if name in PIXEL_FIELDS else atol),
            "passed": True,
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
    worst_rank = int(np.argmax(per_rank[0]))
    if rank_indices is not None:
        worst_rank = int(rank_indices[worst_rank])
    return {
        "shape": list(actual.shape),
        "checked_rank_count": int(expected.shape[1]),
        "max_abs_error": float(error.max()),
        "mean_abs_error": float(error.mean()),
        "worst_rank": worst_rank,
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


def attribute_ids(class_ids, logits):
    """按 nuScenes 类别选择属性 logits 子区间，得到最终属性类别。"""
    attributes = np.full(class_ids.shape, -1, dtype=np.int64)
    for index in np.ndindex(class_ids.shape):
        class_id = int(class_ids[index])
        values = logits[index]
        if class_id in CYCLE_CLASSES:
            attributes[index] = int(np.argmax(values[:2]) + 1)
        elif class_id in PEDESTRIAN_CLASSES:
            attributes[index] = int(np.argmax(values[2:5]) + 3)
        elif class_id in VEHICLE_CLASSES:
            attributes[index] = int(np.argmax(values[5:8]) + 6)
    return attributes


def active_attribute_report(expected, actual, rank_indices):
    """只比较最终保留检测的属性类别，而不是未归一化 logits 数值。"""
    expected_ids = attribute_ids(expected["classIds"], expected["nuscenes_att"])
    actual_ids = attribute_ids(actual["classIds"], actual["nuscenes_att"])
    expected_ids = expected_ids[:, rank_indices]
    actual_ids = actual_ids[:, rank_indices]
    changed = np.flatnonzero(expected_ids.reshape(-1) != actual_ids.reshape(-1))
    return {
        "checked_rank_count": int(len(rank_indices)),
        "same_ids": bool(np.array_equal(expected_ids, actual_ids)),
        "changed_ranks": [int(rank_indices[index]) for index in changed[:20]],
    }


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
    active_aggregate = defaultdict(new_aggregate_entry)
    fixture_reports = []
    strict_failed_fixtures = []
    final_detection_failed_fixtures = []
    frustum_failed_fixtures = []
    pipeline_failed_fixtures = []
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
            strict_decoded_passed = True
            for field_name in DETECTION_FIELDS:
                field = field_report(
                    field_name, expected[field_name], actual[field_name], args.atol, args.rtol, args.pixel_atol
                )
                report["decoded_fields"][field_name] = field
                update_aggregate(aggregate, entry["sensor"], field_name, field, fixture_name)
                strict_decoded_passed = strict_decoded_passed and field["passed"]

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
            # 阈值内按 rank 对齐；一旦阈值成员不同，使用并集保留具体差异供排查。
            active_ranks = np.flatnonzero((expected_keep | actual_keep)[0])
            report["active_decoded_fields"] = {}
            active_decoded_passed = True
            for field_name in DETECTION_FIELDS:
                field = field_report(
                    field_name,
                    expected[field_name],
                    actual[field_name],
                    args.atol,
                    args.rtol,
                    args.pixel_atol,
                    active_ranks,
                )
                report["active_decoded_fields"][field_name] = field
                update_aggregate(active_aggregate, entry["sensor"], field_name, field, fixture_name)
                active_decoded_passed = active_decoded_passed and field["passed"]
            report["active_attributes"] = active_attribute_report(expected, actual, active_ranks)
            report["strict_topk_passed"] = strict_decoded_passed
            report["final_detection_passed"] = (
                report["threshold_filter"]["same_membership"]
                and active_decoded_passed
                and report["active_attributes"]["same_ids"]
            )
            report["frustum_passed"] = report["pc_hm"]["passed"]
            # 保持旧 passed 语义：只有全 Top-K、Frustum、阈值成员都严格一致才通过。
            report["passed"] = (
                report["strict_topk_passed"]
                and report["frustum_passed"]
                and report["threshold_filter"]["same_membership"]
            )
        except (FileNotFoundError, KeyError, ValueError, json.JSONDecodeError) as error:
            report["error"] = str(error)
        fixture_reports.append(report)
        if not report.get("strict_topk_passed", False):
            strict_failed_fixtures.append(fixture_name)
        if not report.get("final_detection_passed", False):
            final_detection_failed_fixtures.append(fixture_name)
        if not report.get("frustum_passed", False):
            frustum_failed_fixtures.append(fixture_name)
        if not report["passed"]:
            pipeline_failed_fixtures.append(fixture_name)
        status = "PASS" if report["passed"] else "DEBUG_FAIL"
        final_status = "PASS" if report.get("final_detection_passed", False) else "FAIL"
        print(f"[{index}/{len(entries)}] {status} final={final_status} {fixture_name}")

    # defaultdict 无法直接 JSON 序列化，显式转为普通字典。
    aggregate_json = {}
    for field_name, entry in aggregate.items():
        aggregate_json[field_name] = {**entry, "by_sensor": dict(entry["by_sensor"])}
    active_aggregate_json = {}
    for field_name, entry in active_aggregate.items():
        active_aggregate_json[field_name] = {**entry, "by_sensor": dict(entry["by_sensor"])}
    summary = {
        "fixtures_root": str(fixtures_root),
        "native_root": str(native_root),
        "selected_fixture_count": len(entries),
        "passed_fixture_count": len(entries) - len(pipeline_failed_fixtures),
        "failed_fixture_count": len(pipeline_failed_fixtures),
        "failed_fixtures": pipeline_failed_fixtures,
        "strict_topk_failed_fixture_count": len(strict_failed_fixtures),
        "strict_topk_failed_fixtures": strict_failed_fixtures,
        "final_detection_passed_fixture_count": len(entries) - len(final_detection_failed_fixtures),
        "final_detection_failed_fixture_count": len(final_detection_failed_fixtures),
        "final_detection_failed_fixtures": final_detection_failed_fixtures,
        "frustum_failed_fixture_count": len(frustum_failed_fixtures),
        "frustum_failed_fixtures": frustum_failed_fixtures,
        "atol": args.atol,
        "rtol": args.rtol,
        "pixel_atol": args.pixel_atol,
        "pc_atol": args.pc_atol,
        "fields": aggregate_json,
        "active_fields": active_aggregate_json,
        "passed": not pipeline_failed_fixtures,
        "fixtures": fixture_reports,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "batch_verification.json"
    report_path.write_text(json.dumps(summary, indent=2))
    print(
        f"批量验证结束: 通过={summary['passed_fixture_count']} "
        f"严格失败={summary['failed_fixture_count']} "
        f"最终检测失败={summary['final_detection_failed_fixture_count']} 报告={report_path}"
    )
    if args.fail_on_mismatch and not summary["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
