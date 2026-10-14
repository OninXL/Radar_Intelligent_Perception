"""
nuScenes 相机‑雷达代表性样本筛选脚本，用于导出部署测试用例
脚本复用项目原生Dataset类完成雷达覆盖度打分，因此真值视锥热力图完全对齐训练流水线。

说明：
- 同时支持 MODEL.FRUSTUM=True(Pillar‑Frustum) 与 MODEL.FRUSTUM=False(heatmap) 两种模式

使用示例：
    # 筛选CAM_FRONT摄像头mini_val子集，近距15‑40m，中距40‑60m，输出Top20候选样本
    python scripts/select_fixture_candidates.py \
        --cfg third_party/CenterFusionDetect3D/configs/centerfusion_debug.yaml \
        --split mini_val \
        --sensor CAM_FRONT \
        --top-k 20 \
        --near-min 15 \
        --near-max 40 \
        --mid-max 60
"""
import argparse
import csv
import json
import os
import pickle
from pathlib import Path
from types import SimpleNamespace
import cv2
import numpy as np
from _centerfusion import (
    CENTERFUSION_ROOT,
    OUTPUT_ROOT,
    bootstrap_centerfusion,
    configure_centerfusion_paths,
    input_path,
    output_path,
)

bootstrap_centerfusion()

from config import config, updateConfig, updateDatasetAndModelConfig
from lib.config.utils import updateConfigHeadsWeights
from dataset import getDataset
from utils.pointcloud import map_pointcloud_to_image

# nuScenes 需要过滤的有效车辆类别集合
VEHICLE_NAMES = {
    "car",
    "truck",
    "bus",
    "trailer",
    "construction_vehicle",
}


def parse_args():
    """解析样本筛选脚本的命令行参数
    返回:
        args: 命名空间对象，包含过滤阈值、配置文件路径、输出路径等参数
    """
    parser = argparse.ArgumentParser(
        description="为部署测试用例筛选具有代表性的相机‑雷达样本"
    )
    parser.add_argument(
        "--cfg", default=str(CENTERFUSION_ROOT / "configs" / "centerfusion_debug.yaml")
    )
    parser.add_argument("--split", default="mini_val")
    parser.add_argument("--sensor", default="CAM_FRONT")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--radar-pool", type=int, default=100)
    parser.add_argument("--near-min", type=float, default=15.0)
    parser.add_argument("--near-max", type=float, default=40.0)
    parser.add_argument("--mid-max", type=float, default=60.0)
    parser.add_argument("--min-area", type=float, default=1500.0)
    parser.add_argument("--output-dir", default=None)
    return parser.parse_args()


def is_clean(ann, min_area):
    """判断单条标注是否适合作为评估的干净样本
    干净样本定义：无截断、低遮挡、2D像素框面积足够。
    说明：truncated / occluded 为coco转换后的字段，visibility_token作为兜底判断。
    参数:
        ann: coco格式单条标注字典
        min_area: bbox最小像素面积阈值
    返回:
        bool: True代表该目标为合格车辆目标
    """
    truncated = ann.get("truncated", 0)
    occluded = ann.get("occluded", 1.0)
    area = ann.get("area", 0)
    # nuScenes visibility_token：0代表完全不可见，直接过滤
    visibility = int(ann.get("visibility_token", 1))
    return (
        truncated == 0
        and occluded <= 0.25
        and area >= min_area
        and visibility > 0
    )


def annotation_stats(anns, categories, args):
    """计算单张图像的标注统计信息与元数据打分
    将车辆划分为近距[near‑min, near‑max] / 中距(near‑max, mid‑max]。
    打分公式：score = 3*干净近距目标 + 干净中距目标 +0.5*目标类别数 ‑0.5*脏样本数量
    参数:
        anns: 单张图片全部标注列表
        categories: {category_id: category_name}类别映射字典
        args: 运行时过滤参数
    返回:
        dict: 各类目标计数 + metadata_score打分
    """
    vehicles = [ann for ann in anns if categories[ann["category_id"]] in VEHICLE_NAMES]
    clean_vehicles = [ann for ann in vehicles if is_clean(ann, args.min_area)]
    clean_near = [
        ann for ann in clean_vehicles
        if args.near_min <= ann["depth"] < args.near_max
    ]
    clean_mid = [
        ann for ann in clean_vehicles
        if args.near_max <= ann["depth"] <= args.mid_max
    ]
    classes = {categories[ann["category_id"]] for ann in clean_vehicles}
    dirty = len(vehicles) - len(clean_vehicles)
    metadata_score = 3.0 * len(clean_near) + len(clean_mid) + 0.5 * len(classes) - 0.5 * dirty
    return {
        "vehicles": len(vehicles),
        "clean_vehicles": len(clean_vehicles),
        "clean_near": len(clean_near),
        "clean_mid": len(clean_mid),
        "vehicle_classes": ",".join(sorted(classes)),
        "metadata_score": metadata_score,
    }


def draw_candidate(image, image_info, anns, categories, args):
    """绘制候选样本可视化图：目标框 + 投影到图像上的雷达红点
    颜色约定：绿色‑近距干净目标；黄色‑中距干净目标；橙红色‑脏样本/高遮挡目标。
    参数:
        image: cv2读取原始BGR图像
        image_info: 图像元数据字典
        anns: 标注列表
        categories: id‑类别名映射
        args: 运行参数
    返回:
        canvas: 绘制完成BGR可视化画布
    """
    canvas = image.copy()
    for ann in anns:
        name = categories[ann["category_id"]]
        if name not in VEHICLE_NAMES:
            continue
        x, y, w, h = (int(v) for v in ann["bbox"])
        clean = is_clean(ann, args.min_area)
        if clean and args.near_min <= ann["depth"] < args.near_max:
            color = (0, 220, 0)
        elif clean and args.near_max <= ann["depth"] <= args.mid_max:
            color = (0, 220, 220)
        else:
            color = (0, 130, 255)
        cv2.rectangle(canvas, (x, y), (x + w, y + h), color, 2)
        cv2.putText(
            canvas,
            f"{name} {ann['depth']:.0f}m",
            (x, max(16, y - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )
    # 绘制投影后的雷达点
    radar_file = image_info.get("radar_pcs_file")
    if radar_file and os.path.exists(radar_file):
        with open(radar_file, "rb") as handle:
            radar = np.asarray(pickle.load(handle))
            radar = radar[:, radar[2] <= args.mid_max]
            points, _ = map_pointcloud_to_image(
                radar,
                np.asarray(image_info["camera_intrinsic"]),
                (image_info["width"], image_info["height"]),
            )
            pts_xy = points[:2, :].T.astype(np.int32)
            for x, y in pts_xy:
                cv2.circle(canvas, (x, y), 2, (0, 0, 255), -1)
    return canvas


def contact_sheet(entries, output_file, categories, args):
    """生成候选样本拼接预览大图，供人工审阅
    参数:
        entries: 候选样本字典列表
        output_file: 输出图片路径
        categories: 类别id‑name映射
        args: 运行参数
    """
    tile_w, tile_h, columns = 480, 270, 4
    rows = int(np.ceil(len(entries) / columns))
    sheet = np.zeros((rows * tile_h, columns * tile_w, 3), dtype=np.uint8)
    for rank, entry in enumerate(entries, start=1):
        image = cv2.imread(entry["image_path"])
        if image is None:
            continue
        visual = draw_candidate(image, entry["image_info"], entry["anns"], categories, args)
        visual = cv2.resize(visual, (tile_w, tile_h))
        text = (
            f"#{rank} id={entry['image_id']} score={entry['score']:.2f} "
            f"near={entry['clean_near']} mid={entry['clean_mid']} radar={entry['radar_pixels']}"
        )
        cv2.rectangle(visual, (0, 0), (tile_w, 26), (0, 0, 0), -1)
        cv2.putText(visual, text, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        row, col = divmod(rank - 1, columns)
        sheet[row * tile_h : (row + 1) * tile_h, col * tile_w : (col + 1) * tile_w] = visual
    cv2.imwrite(str(output_file), sheet)


def main():
    """主工作流程：
    1. 加载配置，补全PYRAMID_OUT_SIZE配置，实现Dataset独立实例化
    2. 遍历目标传感器帧，计算元数据打分
    3. 预筛选候选池，读取dataset样本完成雷达统计
    4. 融合元数据分数+雷达覆盖度得到最终排序
    5. 导出csv表格、json清单、拼接预览图
    """
    args = parse_args()
    updateConfig(config, SimpleNamespace(cfg=str(input_path(args.cfg)), opts=[]))
    configure_centerfusion_paths(config)
    dataset_class = getDataset(config.DATASET.DATASET)
    config.defrost()
    out_size = [128, 128]
    config.MODEL.PYRAMID_OUT_SIZE = [out_size]
    updateConfigHeadsWeights(config)
    config.freeze()

    dataset = dataset_class(config, args.split)
    updateDatasetAndModelConfig(config, dataset_class)

    sensor_ids = {name: sensor_id for sensor_id, name in dataset.SENSOR_NAME.items()}
    if args.sensor not in sensor_ids:
        raise ValueError(f"Unknown sensor {args.sensor}. Choices: {sorted(sensor_ids)}")
    sensor_id = sensor_ids[args.sensor]
    categories = {item["id"]: item["name"] for item in dataset.coco.dataset["categories"]}

    output_dir = output_path(
        args.output_dir or OUTPUT_ROOT / "fixture_candidates" / f"{args.split}_{args.sensor}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    candidates = []
    for index, image_id in enumerate(dataset.images):
        image_info = dataset.coco.loadImgs(ids=[image_id])[0]
        if image_info["sensor_id"] != sensor_id:
            continue
        anns = dataset.coco.loadAnns(ids=dataset.coco.getAnnIds(imgIds=[image_id]))
        stats = annotation_stats(anns, categories, args)
        if stats["clean_near"] == 0:
            continue
        candidates.append({
            "index": index,
            "image_id": image_id,
            "sample_token": image_info["sample_token"],
            "image_path": os.path.join(dataset.img_dir, image_info["file_name"]),
            "image_info": image_info,
            "anns": anns,
            **stats,
        })

    candidates.sort(key=lambda item: item["metadata_score"], reverse=True)
    candidates = candidates[: args.radar_pool]
    print(f"Scoring GT radar coverage for {len(candidates)} {args.sensor} candidates...")

    for entry in candidates:
        item = dataset[entry["index"]]
        entry["radar_points"] = int(item["pc_N"])
        # 分支兼容FRUSTUM开关：True取pc_2d；False取pc_hm热力图
        if config.MODEL.FRUSTUM:
            pc2d = item["pc_2d"]
            radar_pixel_cnt = int(np.count_nonzero(np.any(pc2d != 0, axis=-1)))
        else:
            pc_hm = item["pc_hm"]
            radar_pixel_cnt = int(np.count_nonzero(pc_hm[0]))
        entry["radar_pixels"] = radar_pixel_cnt
        # 除数控制雷达点权重；10.0会让雷达点丰富样本获得更高分数
        entry["score"] = entry["metadata_score"] + min(entry["radar_pixels"], 80) / 10.0

    candidates.sort(key=lambda item: item["score"], reverse=True)
    selected = candidates[: args.top_k]

    csv_fields = [
        "rank",
        "score",
        "image_id",
        "sample_token",
        "image_path",
        "vehicles",
        "clean_vehicles",
        "clean_near",
        "clean_mid",
        "vehicle_classes",
        "radar_points",
        "radar_pixels",
    ]
    with open(output_dir / "candidates.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_fields)
        writer.writeheader()
        for rank, entry in enumerate(selected, start=1):
            row = {"rank": rank}
            for f in csv_fields:
                row[f] = entry.get(f, "")
            writer.writerow(row)

    manifest = []
    for rank, entry in enumerate(selected, start=1):
        manifest.append({
            "rank": rank,
            "image_id": entry["image_id"],
            "sample_token": entry["sample_token"],
            "sensor": args.sensor,
            "file_name": entry["image_info"]["file_name"],
            "score": entry["score"],
            "clean_near": entry["clean_near"],
            "clean_mid": entry["clean_mid"],
            "radar_pixels": entry["radar_pixels"],
        })
    with open(output_dir / "candidates.json", "w") as handle:
        json.dump(manifest, handle, indent=2)

    contact_sheet(selected, output_dir / "contact_sheet.jpg", categories, args)
    print(f"Wrote {len(selected)} candidates to {output_dir}")
    print(f"Review: {output_dir / 'contact_sheet.jpg'}")


if __name__ == "__main__":
    main()
