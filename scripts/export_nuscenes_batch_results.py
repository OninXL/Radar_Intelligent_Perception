"""
将批量fixture测试数据转换为nuScenes官方检测结果格式
fixture清单保存了CenterFusion评估器使用的相机内参与自车位姿元数据。
本工具复用 ``nuScenes.getEvalFormatItem``，保证PyTorch推理结果与C++原生推理结果
使用同一套相机到全局坐标系的转换逻辑

示例：
    python scripts/export_nuscenes_batch_results.py \
        --fixtures-root <批量 fixture 根目录> \
        --source pytorch \
        --output-path <文件导出路径>/results.json

    python scripts/export_nuscenes_batch_results.py \
        --fixtures-root <批量 fixture 根目录> \
        --native-root <原生 C++ detections.json 根目录> \
        --source native \
        --output-path <文件导出路径>/native_results.json
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import torch
from _centerfusion import bootstrap_centerfusion, input_path, output_path
bootstrap_centerfusion()
from dataset.datasets.nuscenes import nuScenes

# nuScenes评估元配置，与数据集加载保持一致
METADATA = {
    "use_camera": True,
    "use_lidar": False,
    "use_radar": True,
    "use_map": False,
    "use_external": False,
}

# 解码输出必须包含的字段列表
REQUIRED_DECODED_FIELDS = (
    "scores",
    "classIds",
    "dimension",
    "locations",
    "yaws",
    "velocity",
    "nuscenes_att",
)

def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="导出PyTorch或C++原生批量检测结果，生成nuScenes官方results.json文件。"
    )
    parser.add_argument("--fixtures-root", required=True, help="batch_manifest.json 所在的 fixture 根目录")
    parser.add_argument("--source", required=True, choices=("pytorch", "native"))
    parser.add_argument("--native-root", help="原生 C++ detections.json 根目录；--source native 时必填")
    parser.add_argument("--output-path", required=True, help="输出官方 nuScenes results.json 文件")
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=None,
        help="可选的分数过滤阈值；默认不过滤，匹配 CenterFusion 官方评估路径",
    )
    return parser.parse_args()

def pytorch_items(fixture_dir):
    """读取PyTorch导出的npz解码结果，提取检测框信息"""
    decoded_path = fixture_dir / "decoded_outputs.npz"
    with np.load(decoded_path) as archive:
        missing = set(REQUIRED_DECODED_FIELDS) - set(archive.files)
        if missing:
            raise ValueError(f"{decoded_path} 缺少字段: {sorted(missing)}")
        values = {name: archive[name].copy() for name in REQUIRED_DECODED_FIELDS}
        count = values["scores"].shape[1]
        # 仅支持batch size=1的fixture样本
        if values["scores"].shape[0] != 1:
            raise ValueError(f"{decoded_path} 只支持 batch size 1")
    return [
        {
            "score": float(values["scores"][0, rank]),
            "class_id": int(values["classIds"][0, rank]),
            "dimension": values["dimension"][0, rank],
            "location": values["locations"][0, rank],
            "yaw": float(values["yaws"][0, rank]),
            "velocity": values["velocity"][0, rank],
            "attribute_logits": values["nuscenes_att"][0, rank],
        }
        for rank in range(count)
    ]

def native_items(native_dir):
    """读取C++原生推理输出的detections.json，解析检测结果"""
    detection_path = native_dir / "detections.json"
    data = json.loads(detection_path.read_text())
    rows = data.get("detections")
    if not isinstance(rows, list):
        raise ValueError(f"{detection_path} 缺少 detections 数组")
    ranks = [int(row.get("rank", -1)) for row in rows]
    # rank必须是0起始连续序号，代表topK顺序
    if ranks != list(range(len(rows))):
        raise ValueError(f"{detection_path} 的 rank 必须是从 0 开始的连续 top-K 顺序")
    required = {"score", "class_id", "dimension", "location", "yaw", "velocity", "attribute_logits"}
    items = []
    for rank, row in enumerate(rows):
        missing = required - set(row)
        if missing:
            raise ValueError(f"{detection_path} rank {rank} 缺少字段: {sorted(missing)}")
        items.append(
            {
                "score": float(row["score"]),
                "class_id": int(row["class_id"]),
                "dimension": np.asarray(row["dimension"], dtype=np.float32),
                "location": np.asarray(row["location"], dtype=np.float32),
                "yaw": float(row["yaw"]),
                "velocity": np.asarray(row["velocity"], dtype=np.float32),
                "attribute_logits": np.asarray(row["attribute_logits"], dtype=np.float32),
            }
        )
    return items

def centerfusion_item(row):
    """将单条检测结果整理为CenterFusion评估接口所需内部格式"""
    dimension = np.asarray(row["dimension"], dtype=np.float32)
    location = np.asarray(row["location"], dtype=np.float32)
    velocity = np.asarray(row["velocity"], dtype=np.float32)
    attributes = np.asarray(row["attribute_logits"], dtype=np.float32)
    # 校验各输出字段维度
    if dimension.shape != (3,) or location.shape != (3,) or velocity.shape != (3,) or attributes.shape != (8,):
        raise ValueError(
            "检测字段形状必须分别为 dimension/location/velocity=(3,), attribute_logits=(8,), "
            f"实际为 {dimension.shape}/{location.shape}/{velocity.shape}/{attributes.shape}"
        )
    class_id = int(row["class_id"])
    if class_id not in range(1, len(nuScenes.class_name) + 1):
        raise ValueError(f"无效 class_id: {class_id}")
    return {
        "class": class_id,
        "score": float(row["score"]),
        "dimension": dimension,
        "location": torch.from_numpy(location.copy()),
        "yaw": float(row["yaw"]),
        "velocity": velocity,
        "nuscenes_att": torch.from_numpy(attributes.copy()),
    }

def convert_item(row, fixture_manifest):
    """调用评估接口，转换为nuScenes官方评估格式"""
    return nuScenes.getEvalFormatItem(
        {
            "item": centerfusion_item(row),
            "image_info": fixture_manifest,
            "trans_matrix": np.asarray(fixture_manifest["trans_matrix"], dtype=np.float32),
            "velocity_mat": np.asarray(fixture_manifest["velocity_trans_matrix"], dtype=np.float32),
            "sensor_id": int(fixture_manifest["sensor_id"]),
            "sample_token": fixture_manifest["sample_token"],
        }
    )

def main():
    """主逻辑：读取批量fixture，过滤检测结果，转换并输出nuScenes评估json"""
    args = parse_args()
    fixtures_root = input_path(args.fixtures_root)
    native_root = input_path(args.native_root) if args.native_root else None
    destination = output_path(args.output_path)
    manifest_path = fixtures_root / "batch_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    # native模式校验目录参数
    if args.source == "native" and (native_root is None or not native_root.is_dir()):
        raise ValueError("--source native 时 --native-root 必须指向有效目录")
    # 置信度阈值范围校验
    if args.confidence_threshold is not None and not 0.0 <= args.confidence_threshold <= 1.0:
        raise ValueError("--confidence-threshold 必须在 [0, 1] 内")

    batch_manifest = json.loads(manifest_path.read_text())
    entries = batch_manifest.get("fixtures")
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"{manifest_path} 缺少非空 fixtures 数组")

    results = defaultdict(list)
    # 统计汇总信息
    summary = {
        "source": args.source,
        "fixtures_root": str(fixtures_root),
        "native_root": str(native_root) if native_root else None,
        "confidence_threshold_override": args.confidence_threshold,
        "fixture_count": len(entries),
        "sample_count": 0,
        "input_topk_count": 0,
        "kept_count_before_sample_cap": 0,
        "kept_count": 0,
        "dropped_by_confidence": 0,
        "dropped_by_sample_top500": 0,
        "by_sensor": defaultdict(lambda: {"fixture_count": 0, "input_topk_count": 0, "kept_count": 0}),
    }

    for ordinal, entry in enumerate(entries, start=1):
        fixture_name = entry["fixture"]
        fixture_dir = fixtures_root / fixture_name
        fixture_manifest = json.loads((fixture_dir / "manifest.json").read_text())
        # 校验fixture元数据与batch清单一致性
        if fixture_manifest["sample_token"] != entry["sample_token"]:
            raise ValueError(f"{fixture_name} 的 sample_token 与 batch_manifest 不一致")
        if fixture_manifest["sensor"] != entry["sensor"]:
            raise ValueError(f"{fixture_name} 的 sensor 与 batch_manifest 不一致")
        # 根据数据源选择读取方式
        rows = pytorch_items(fixture_dir) if args.source == "pytorch" else native_items(native_root / fixture_name)
        # 置信度过滤
        kept_rows = (
            [row for row in rows if row["score"] >= args.confidence_threshold]
            if args.confidence_threshold is not None
            else rows
        )
        sample_token = fixture_manifest["sample_token"]
        results[sample_token].extend(convert_item(row, fixture_manifest) for row in kept_rows)
        # 按传感器统计计数
        sensor_summary = summary["by_sensor"][fixture_manifest["sensor"]]
        sensor_summary["fixture_count"] += 1
        sensor_summary["input_topk_count"] += len(rows)
        sensor_summary["kept_count"] += len(kept_rows)
        summary["input_topk_count"] += len(rows)
        summary["kept_count_before_sample_cap"] += len(kept_rows)
        summary["dropped_by_confidence"] += len(rows) - len(kept_rows)
        # 进度打印
        if ordinal == 1 or ordinal % 50 == 0 or ordinal == len(entries):
            filter_label = (
                f"score >= {args.confidence_threshold:g}"
                if args.confidence_threshold is not None
                else "no score filter"
            )
            print(f"[{ordinal}/{len(entries)}] {fixture_name}: {len(kept_rows)}/{len(rows)} ({filter_label})")

    # 校验全部样本token均已处理
    expected_tokens = {entry["sample_token"] for entry in entries}
    if set(results) != expected_tokens:
        raise RuntimeError("内部错误：合并后的 sample_token 集合不完整")

    # nuScenes限制：每个sample最多保留500条检测，按置信度降序截取
    for sample_token, detections in results.items():
        ordered = sorted(detections, key=lambda detection: -detection["detection_score"])
        results[sample_token] = ordered[:500]
        summary["dropped_by_sample_top500"] += len(ordered) - len(results[sample_token])
        summary["kept_count"] += len(results[sample_token])
    summary["sample_count"] = len(results)
    summary["by_sensor"] = dict(summary["by_sensor"])

    # 写入nuScenes结果json
    payload = {"meta": METADATA, "results": dict(results)}
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2))
    # 输出转换统计报告
    summary_path = destination.with_name(f"{destination.stem}_conversion_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2))
    print(
        f"已导出 {args.source} nuScenes 结果: samples={summary['sample_count']} "
        f"detections={summary['kept_count']} results={destination} summary={summary_path}"
    )

if __name__ == "__main__":
    main()
