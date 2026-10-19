"""定位单个 CenterFusion Native Pipeline fixture 的分阶段差异。

输入是 --debug 导出的 C++ 原始 heads 与服务器 batch fixture。脚本复用原始
Python Frustum 和 decode，以相同输入分别驱动 Python/C++ 实现，从而区分：
Stage1 TensorRT、C++ Frustum、Stage2 输入/推理、C++ decode 中的哪一段引入差异。

示例：
    python scripts/diagnose_native_fixture.py \
        --fixture-dir output/server/batch_fixtures/mini_val_model_last/mini_val_CAM_FRONT_121 \
        --native-dir output/orin/native_diagnostics/mini_val_CAM_FRONT_121 \
        --output-dir output/server/native_diagnostics/mini_val_CAM_FRONT_121
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml

from _centerfusion import (
    CENTERFUSION_ROOT,
    bootstrap_centerfusion,
    configure_centerfusion_paths,
    input_path,
    output_path,
)

bootstrap_centerfusion()

from config import config, updateConfig
from model import fusionDecode
from model.utils import nms, topk
from utils.pointcloud import getPcFrustumHeatmap
from utils.postProcess import postProcess


STAGE1_NAMES = [
    "heatmap",
    "reg",
    "widthHeight",
    "depth",
    "rotation",
    "dimension",
    "amodal_offset",
]
STAGE2_NAMES = ["depth2", "rotation2", "velocity", "nuscenes_att"]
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
    """解析单 fixture 诊断参数。"""
    parser = argparse.ArgumentParser(description="Diagnose one CenterFusion Native Pipeline fixture.")
    parser.add_argument("--fixture-dir", required=True, help="服务器端 batch fixture 目录")
    parser.add_argument("--native-dir", required=True, help="C++ --debug 运行产生的 fixture 输出目录")
    parser.add_argument("--output-dir", required=True, help="诊断报告输出目录")
    parser.add_argument(
        "--cfg",
        default=str(CENTERFUSION_ROOT / "configs" / "centerfusion_debug.yaml"),
        help="原 CenterFusion 配置，用于复现 Python Frustum",
    )
    parser.add_argument("--atol", type=float, default=1e-3, help="非像素字段绝对容差")
    parser.add_argument("--rtol", type=float, default=1e-3, help="非像素字段相对容差")
    parser.add_argument("--pixel-atol", type=float, default=0.1, help="原图坐标字段绝对容差")
    parser.add_argument("--pc-atol", type=float, default=1e-5, help="pc_hm 绝对容差")
    return parser.parse_args()


def load_debug_tensors(native_dir):
    """读取 C++ debug 目录的原始 float32 heads，并依据 manifest 恢复 shape。"""
    debug_dir = native_dir / "debug"
    manifest_path = debug_dir / "debug_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    tensors = {}
    for name, metadata in manifest["tensors"].items():
        values = np.fromfile(debug_dir / metadata["file"], dtype=np.float32)
        shape = tuple(metadata["shape"])
        if values.size != int(np.prod(shape)):
            raise ValueError(f"诊断张量尺寸不匹配: {name}")
        tensors[name] = values.reshape(shape)
    stage1 = {name: tensors[f"stage1_{name}"] for name in STAGE1_NAMES}
    stage2 = {name: tensors[f"stage2_{name}"] for name in STAGE2_NAMES}
    return stage1, stage2, manifest


def load_native_detections(path, expected_count):
    """将 C++ 全字段 Detection JSON 恢复为 PyTorch decode 的张量布局。"""
    rows = json.loads(path.read_text()).get("detections")
    if not isinstance(rows, list) or len(rows) != expected_count:
        raise ValueError("detections.json 的 top-K 数量不匹配")
    if [int(row.get("rank", -1)) for row in rows] != list(range(expected_count)):
        raise ValueError("detections.json rank 必须连续")
    return {
        expected_name: np.asarray([row[json_name] for row in rows], dtype=np.float32)[None, ...]
        for expected_name, json_name in DETECTION_FIELDS.items()
    }


def wrapped_angle_error(expected, actual):
    """返回周期角度的最短差，避免 pi/-pi 边界造成伪差异。"""
    return np.abs(np.arctan2(np.sin(actual - expected), np.cos(actual - expected)))


def array_report(name, expected, actual, atol, rtol, pixel_atol):
    """生成数组误差报告；类别和 proposal 来源位置要求完全一致。"""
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
        error = wrapped_angle_error(expected, actual) if name in ANGLE_FIELDS else np.abs(expected - actual)
        tolerance = pixel_atol if name in PIXEL_FIELDS else atol
        passed = bool(np.all(error <= tolerance + rtol * np.abs(expected)))
    return {
        "shape": list(actual.shape),
        "max_abs_error": float(error.max()),
        "mean_abs_error": float(error.mean()),
        "atol": tolerance,
        "passed": passed,
    }


def pc_hm_report(expected, actual, atol):
    """生成 pc_hm 误差报告。"""
    error = np.abs(expected - actual)
    return {
        "shape": list(actual.shape),
        "max_abs_error": float(error.max()),
        "mean_abs_error": float(error.mean()),
        "expected_nonzero": int(np.count_nonzero(expected)),
        "actual_nonzero": int(np.count_nonzero(actual)),
        "passed": bool(np.all(error <= atol)),
    }


@torch.no_grad()
def decode_proposals(heatmap, top_k_value):
    """使用原 CenterFusion NMS/topk，恢复最终 decode 的 proposal 来源。"""
    scores, indices, class_ids, ys, xs = topk(nms(heatmap), K=top_k_value)
    return {
        "scores": scores.cpu().numpy(),
        "indices": indices.cpu().numpy(),
        "class_ids": class_ids.cpu().numpy(),
        "xs": xs.cpu().numpy(),
        "ys": ys.cpu().numpy(),
    }


def proposal_report(expected, actual, native_manifest):
    """同时比较 PyTorch/Native 热图产生的 proposal 与 C++ 导出的 proposal。"""
    same_source = all(
        np.array_equal(expected[name], actual[name]) for name in ("indices", "class_ids", "xs", "ys")
    )
    score_error = np.abs(expected["scores"] - actual["scores"])
    native_rows = native_manifest.get("decode_proposals", [])
    native_source_matches = len(native_rows) == actual["scores"].shape[1]
    if native_source_matches:
        for rank, row in enumerate(native_rows):
            if (
                int(row["class_id"]) != int(actual["class_ids"][0, rank])
                or int(row["x"]) != int(actual["xs"][0, rank])
                or int(row["y"]) != int(actual["ys"][0, rank])
            ):
                native_source_matches = False
                break
    changed = np.flatnonzero(
        (expected["indices"].reshape(-1) != actual["indices"].reshape(-1))
        | (expected["class_ids"].reshape(-1) != actual["class_ids"].reshape(-1))
    )
    return {
        "reference_vs_native_head_source_locations_passed": same_source,
        "native_cpp_vs_native_head_source_locations_passed": native_source_matches,
        "score_max_abs_error": float(score_error.max()),
        "first_changed_ranks": [int(rank) for rank in changed[:20]],
    }


def reconstruct_python_decode(stage1, stage2, fixture_dir, config_data):
    """以 Native 原始 heads 执行原 Python decode，作为 C++ decode 的同输入基线。"""
    outputs = {name: torch.from_numpy(value.copy()) for name, value in {**stage1, **stage2}.items()}
    decoded = fusionDecode(
        [outputs],
        outputSize=tuple(config_data["MODEL"]["OUTPUT_SIZE"]),
        K=int(config_data["MODEL"]["K"]),
        norm2d=bool(config_data["MODEL"]["NORM_2D"]),
    )
    manifest = json.loads((fixture_dir / "manifest.json").read_text())
    image_size = manifest["original_image_size"]
    decoded = postProcess(
        decoded,
        np.array([image_size["width"] / 2.0, image_size["height"] / 2.0], dtype=np.float32),
        float(max(image_size["width"], image_size["height"])),
        *tuple(config_data["MODEL"]["OUTPUT_SIZE"]),
        torch.from_numpy(np.load(fixture_dir / "calib.npy")).float(),
    )
    return {name: value.detach().cpu().numpy() for name, value in decoded.items()}


def classify(report):
    """根据隔离实验生成可执行的定位结论，不以全 Top-K 浮点差异误判最终结果。"""
    findings = []
    if not report["proposal_comparison"]["reference_vs_native_head_source_locations_passed"]:
        findings.append("Stage1 TensorRT 热图已改变最终 decode proposal 来源位置。")
    if not report["frustum"]["python_from_native_stage1_vs_cpp"]["passed"]:
        findings.append("同一份 Native Stage1 heads 下，C++ Frustum 与原 Python Frustum 不一致。")
    elif not report["frustum"]["reference_vs_python_from_native_stage1"]["passed"]:
        findings.append("C++ Frustum 与 Python 一致，但 Stage1 TensorRT 的数值变化触发了 Frustum 离散选择变化。")
    if not report["cpp_decode_from_native_heads"]["passed"]:
        findings.append("同一份 Native Stage1/Stage2 heads 下，C++ decode 与原 Python decode 不一致。")
    if not report["stage2_native_heads_vs_reference"]["passed"]:
        if report["frustum"]["reference_vs_cpp"]["passed"]:
            findings.append("Stage2 输入 pc_hm 已对齐，Stage2 原始 heads 差异来自 TensorRT 推理数值。")
        else:
            findings.append("Stage2 原始 heads 存在差异，其中至少一部分可能由上游 pc_hm 差异传入。")
    if not findings:
        findings.append("所有分段检查均在当前容差内通过。")
    return findings


def main():
    args = parse_args()
    fixture_dir = input_path(args.fixture_dir)
    native_dir = input_path(args.native_dir)
    destination = output_path(args.output_dir)
    required = [
        fixture_dir / "pytorch_outputs.npz",
        fixture_dir / "decoded_outputs.npz",
        fixture_dir / "pc_hm_reference.npy",
        fixture_dir / "pc_dep.npy",
        fixture_dir / "calib.npy",
        fixture_dir / "config.yaml",
        fixture_dir / "manifest.json",
        native_dir / "pc_hm.f32.bin",
        native_dir / "detections.json",
        native_dir / "debug" / "debug_manifest.json",
    ]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)

    config_path = input_path(args.cfg)
    updateConfig(config, SimpleNamespace(cfg=str(config_path), opts=[]))
    configure_centerfusion_paths(config)
    config_data = yaml.safe_load((fixture_dir / "config.yaml").read_text())
    stage1, stage2, debug_manifest = load_debug_tensors(native_dir)
    with np.load(fixture_dir / "pytorch_outputs.npz") as archive:
        reference_stage1 = {name: archive[f"layer0_{name}"].copy() for name in STAGE1_NAMES}
        reference_stage2 = {name: archive[f"layer0_{name}"].copy() for name in STAGE2_NAMES}
    with np.load(fixture_dir / "decoded_outputs.npz") as archive:
        reference_decoded = {name: archive[name].copy() for name in DETECTION_FIELDS}

    output_size = tuple(config_data["MODEL"]["OUTPUT_SIZE"])
    expected_proposals = decode_proposals(torch.from_numpy(reference_stage1["heatmap"]), int(config_data["MODEL"]["K"]))
    actual_proposals = decode_proposals(torch.from_numpy(stage1["heatmap"]), int(config_data["MODEL"]["K"]))
    pc_hm_reference = np.load(fixture_dir / "pc_hm_reference.npy")
    pc_hm_cpp = np.fromfile(native_dir / "pc_hm.f32.bin", dtype=np.float32).reshape(pc_hm_reference.shape)

    # 同一份 Native Stage1 输出送入原 Python Frustum，隔离 C++ Frustum 的实现语义。
    with torch.no_grad():
        python_frustum = getPcFrustumHeatmap(
            {name: torch.from_numpy(value) for name, value in stage1.items()},
            torch.from_numpy(np.load(fixture_dir / "pc_dep.npy")),
            torch.from_numpy(np.load(fixture_dir / "calib.npy")),
            config,
        ).cpu().numpy()
    python_decoded = reconstruct_python_decode(stage1, stage2, fixture_dir, config_data)
    cpp_decoded = load_native_detections(native_dir / "detections.json", reference_decoded["scores"].shape[1])

    report = {
        "fixture": str(fixture_dir),
        "native_output": str(native_dir),
        "tolerances": {
            "atol": args.atol,
            "rtol": args.rtol,
            "pixel_atol": args.pixel_atol,
            "pc_atol": args.pc_atol,
        },
        "stage1_native_heads_vs_reference": {
            name: array_report(name, reference_stage1[name], stage1[name], args.atol, args.rtol, args.pixel_atol)
            for name in STAGE1_NAMES
        },
        "proposal_comparison": proposal_report(expected_proposals, actual_proposals, debug_manifest),
        "frustum": {
            "reference_vs_python_from_native_stage1": pc_hm_report(pc_hm_reference, python_frustum, args.pc_atol),
            "python_from_native_stage1_vs_cpp": pc_hm_report(python_frustum, pc_hm_cpp, args.pc_atol),
            "reference_vs_cpp": pc_hm_report(pc_hm_reference, pc_hm_cpp, args.pc_atol),
        },
        "stage2_native_heads_vs_reference": {
            name: array_report(name, reference_stage2[name], stage2[name], args.atol, args.rtol, args.pixel_atol)
            for name in STAGE2_NAMES
        },
        "cpp_decode_from_native_heads": {
            name: array_report(name, python_decoded[name], cpp_decoded[name], args.atol, args.rtol, args.pixel_atol)
            for name in DETECTION_FIELDS
        },
        "cpp_final_vs_reference": {
            name: array_report(name, reference_decoded[name], cpp_decoded[name], args.atol, args.rtol, args.pixel_atol)
            for name in DETECTION_FIELDS
        },
        "output_size": list(output_size),
    }
    report["stage2_native_heads_vs_reference"]["passed"] = all(
        value["passed"] for value in report["stage2_native_heads_vs_reference"].values()
    )
    report["cpp_decode_from_native_heads"]["passed"] = all(
        value["passed"] for key, value in report["cpp_decode_from_native_heads"].items() if key != "passed"
    )
    report["findings"] = classify(report)

    destination.mkdir(parents=True, exist_ok=True)
    np.save(destination / "python_frustum_from_native_stage1.npy", python_frustum)
    np.savez_compressed(destination / "python_decode_from_native_heads.npz", **python_decoded)
    report_path = destination / "diagnosis.json"
    report_path.write_text(json.dumps(report, indent=2))
    print(f"诊断报告: {report_path}")
    for finding in report["findings"]:
        print(f"- {finding}")


if __name__ == "__main__":
    main()
