"""
批量导出 CenterFusion 原生后半段的 PyTorch 参考 fixture。
一个 fixture 对应一个 sample_token 下的一路相机。默认遍历指定 split 的全部关键帧和六路
相机，导出 Orin 原生后半段运行、逐样本等价性验证，以及后续生成 nuScenes results.json
所需的输入和元数据。

示例：
    # 先以两个 sample_token 验证目录结构和磁盘占用。
    python scripts/export_batch_reference_fixtures.py \
        --checkpoint <CenterFusion 的模型权重路径 (.pt/.pth)> \
        --split mini_val --max-samples 2 \
        --output-dir <生成 fixture 文件导出路径>

    # 导出整个 mini_val，并额外保存 Stage 1/2 的 PyTorch head 输出用于深度排障。
    python scripts/export_batch_reference_fixtures.py \
        --checkpoint <CenterFusion 的模型权重路径 (.pt/.pth)> \
        --split mini_val \
        --output-dir <生成 fixture 文件导出路径> \
        --save-head-outputs

注意：本脚本只在具备完整 CenterFusion、checkpoint 和 nuScenes 数据集的服务器端运行；
它不构建 TensorRT engine，也不应在 Orin 上运行。
"""
import argparse
import json
import shutil
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from _centerfusion import (
    CENTERFUSION_ROOT,
    bootstrap_centerfusion,
    configure_centerfusion_paths,
    input_path,
    output_path,
)

bootstrap_centerfusion()

from config import config, updateConfig, updateDatasetAndModelConfig
from lib.config.utils import updateConfigHeadsWeights
from dataset import getDataset
from model import fusionDecode, getModel, loadModel
from utils.postProcess import postProcess


# 与已导出的 Stage 1/2 TensorRT engine 及 C++ Runtime 保持相同的检测头名称。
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
DEFAULT_SENSORS = [
    "CAM_FRONT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_FRONT_LEFT",
]


def parse_args():
    """解析批量导出参数。"""
    parser = argparse.ArgumentParser(
        description="Export PyTorch reference fixtures for the native CenterFusion tail."
    )
    parser.add_argument(
        "--cfg", default=str(CENTERFUSION_ROOT / "configs" / "centerfusion_debug.yaml")
    )
    parser.add_argument("--checkpoint", default=None, help="CenterFusion checkpoint；未指定时使用配置中的路径")
    parser.add_argument("--split", choices=["mini_train", "mini_val", "train", "val"], default="mini_val")
    parser.add_argument(
        "--sensors",
        nargs="+",
        choices=DEFAULT_SENSORS,
        default=DEFAULT_SENSORS,
        help="每个 sample_token 需要导出的相机，默认六路全部导出",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="最多导出多少个 sample_token；省略则导出整个 split",
    )
    parser.add_argument("--output-dir", required=True, help="批量 fixture 根目录")
    parser.add_argument(
        "--save-head-outputs",
        action="store_true",
        help="额外保存完整 PyTorch 检测 head 输出，用于定位 Stage 1/2 或 Frustum 误差",
    )
    parser.add_argument(
        "--copy-source-image",
        action="store_true",
        help="额外复制原始 JPG，便于离线可视化；网络输入 image.npy 始终会导出",
    )
    return parser.parse_args()


def to_numpy(value):
    """将 torch 张量安全转为独立的 CPU numpy 数组。"""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy().copy()
    return np.asarray(value).copy()


def configure_model(args):
    """加载与 fixture 一致的配置、数据集和推理模型。"""
    updateConfig(config, SimpleNamespace(cfg=str(input_path(args.cfg)), opts=[]))
    configure_centerfusion_paths(config)
    dataset_class = getDataset(config.DATASET.DATASET)

    config.defrost()
    out_size = [128, 128]
    config.MODEL.PYRAMID_OUT_SIZE = [out_size]
    # Initialize weights before dataset instantiation
    updateConfigHeadsWeights(config)

    checkpoint = args.checkpoint or config.MODEL.LOAD_DIR
    if not checkpoint:
        raise ValueError("未提供 checkpoint；请传入 --checkpoint 或在配置中设置 MODEL.LOAD_DIR")
    checkpoint = input_path(checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"checkpoint 不存在: {checkpoint}")
    if str(checkpoint) != config.MODEL.LOAD_DIR:
        config.MODEL.LOAD_DIR = str(checkpoint)
    config.freeze()

    dataset = dataset_class(config, args.split)
    updateDatasetAndModelConfig(config, dataset)
    model = getModel(config)
    _, model, _ = loadModel(model, config)
    model.eval().cuda()
    return dataset, model


def selected_records(dataset, sensors, max_samples):
    """以 sample_token 为单位选择记录，保证同一时刻的多相机结果可用于合并评测。"""
    selected_sensors = set(sensors)
    grouped = OrderedDict()
    for dataset_index, image_id in enumerate(dataset.images):
        image_info = dataset.coco.loadImgs(ids=[image_id])[0]
        sensor = dataset.SENSOR_NAME[image_info["sensor_id"]]
        if sensor not in selected_sensors:
            continue
        grouped.setdefault(image_info["sample_token"], []).append((dataset_index, image_info, sensor))

    records = []
    for sample_index, (sample_token, cameras) in enumerate(grouped.items()):
        if max_samples is not None and sample_index >= max_samples:
            break
        available = {sensor for _, _, sensor in cameras}
        missing = selected_sensors - available
        if missing:
            raise RuntimeError(f"sample_token {sample_token} 缺少相机: {sorted(missing)}")
        records.extend(cameras)
    return records


def fixture_name(split, sensor, image_id):
    """生成稳定且可读的 fixture 目录名。"""
    return f"{split}_{sensor}_{image_id}"


def make_manifest(split, dataset_index, image_info, sensor, checkpoint, item, features):
    """生成 Orin 批量运行和服务器端 nuScenes 格式转换需要的元数据。"""
    return {
        "schema_version": 1,
        "split": split,
        "dataset_index": int(dataset_index),
        "image_id": int(image_info["id"]),
        "sample_token": image_info["sample_token"],
        "sensor": sensor,
        "sensor_id": int(image_info["sensor_id"]),
        "source_image": image_info["file_name"],
        "checkpoint": str(checkpoint),
        "original_image_size": {
            "width": int(image_info["width"]),
            "height": int(image_info["height"]),
        },
        # 坐标变换用于将 C++ Detection 的相机坐标系结果变为 nuScenes global 坐标系。
        "trans_matrix": image_info["trans_matrix"],
        "velocity_trans_matrix": image_info["velocity_trans_matrix"],
        "cs_record_trans": image_info["cs_record_trans"],
        "cs_record_rot": image_info["cs_record_rot"],
        "pose_record_trans": image_info["pose_record_trans"],
        "pose_record_rot": image_info["pose_record_rot"],
        "input_shapes": {
            "image": list(item["image"].shape),
            "pc_dep": list(item["pc_dep"].shape),
            "calib": list(item["calib"].shape),
            "features": list(features.shape),
        },
        "tensor_dtype": "float32",
        "files": {
            "image": "image.npy",
            "features": "features.npy",
            "pc_dep": "pc_dep.npy",
            "calib": "calib.npy",
            "decoded_outputs": "decoded_outputs.npz",
            "pc_hm_reference": "pc_hm_reference.npy",
        },
    }


def save_fixture(dataset, model, split, dataset_index, image_info, sensor, output_dir, args):
    """执行一次完整 PyTorch 前向，并写入一个相机 fixture。"""
    destination = output_dir / fixture_name(split, sensor, image_info["id"])
    if destination.exists():
        raise FileExistsError(f"拒绝覆盖已有 fixture: {destination}")
    destination.mkdir(parents=True)

    # Dataset 已完成与 CenterFusion 训练/推理一致的图像和雷达预处理。
    item = dataset[dataset_index]
    image = item["image"].unsqueeze(0).cuda(non_blocking=True)
    pc_dep = torch.from_numpy(item["pc_dep"]).unsqueeze(0).cuda(non_blocking=True)
    calib = torch.from_numpy(item["calib"]).unsqueeze(0).cuda(non_blocking=True)
    captured = {}

    def capture_combiner_input(_, inputs, __):
        """捕获完整 PyTorch 路径实际传入 Stage 2 的 pc_hm。"""
        captured["pc_hm"] = inputs[1].detach().cpu().clone()

    fusion_hook = model.detectHead_0.combiner.register_forward_hook(capture_combiner_input)
    try:
        with torch.no_grad():
            # 复用同一份 Backbone 特征执行完整检测头，避免二次 Backbone 前向。
            features = model.forwardBackbone(image, None, None, None)
            outputs = model.forwardHead(features, None, pc_dep, calib)
            decoded = fusionDecode(
                [dict(output) for output in outputs],
                outputSize=config.MODEL.OUTPUT_SIZE,
                K=config.MODEL.K,
                norm2d=config.MODEL.NORM_2D,
            )
            decoded = postProcess(
                decoded,
                np.array([image_info["width"] / 2.0, image_info["height"] / 2.0], dtype=np.float32),
                float(max(image_info["width"], image_info["height"])),
                config.MODEL.OUTPUT_SIZE[0],
                config.MODEL.OUTPUT_SIZE[1],
                calib,
            )
    finally:
        fusion_hook.remove()

    if "pc_hm" not in captured:
        raise RuntimeError("未捕获到 pc_hm；当前模型可能不是 Middle Fusion Frustum 配置")
    if len(features) != 1 or len(outputs) != 1:
        raise RuntimeError("批量 fixture 导出目前仅支持单层检测头")

    # 必需输入与最终参考输出：这是 Orin 后半段批量等价性验证的最小集合。
    np.save(destination / "image.npy", to_numpy(image))
    np.save(destination / "features.npy", to_numpy(features[0]))
    np.save(destination / "pc_dep.npy", to_numpy(pc_dep))
    np.save(destination / "calib.npy", to_numpy(calib))
    np.save(destination / "pc_hm_reference.npy", to_numpy(captured["pc_hm"]))
    np.savez_compressed(
        destination / "decoded_outputs.npz",
        **{name: to_numpy(value) for name, value in decoded.items()},
    )

    manifest = make_manifest(
        split,
        dataset_index,
        image_info,
        sensor,
        config.MODEL.LOAD_DIR,
        item,
        features[0],
    )
    if args.save_head_outputs:
        # 该可选文件较大，仅在需要拆分定位 Stage 1/2 误差时传输到 Orin。
        head_outputs = {
            f"layer0_{name}": to_numpy(value)
            for name, value in outputs[0].items()
            if isinstance(value, torch.Tensor)
        }
        head_outputs["layer0_pc_hm_full"] = to_numpy(captured["pc_hm"])
        np.savez_compressed(destination / "pytorch_outputs.npz", **head_outputs)
        manifest["files"]["pytorch_outputs"] = "pytorch_outputs.npz"
    if args.copy_source_image:
        source = Path(dataset.img_dir) / image_info["file_name"]
        target = destination / Path(image_info["file_name"]).name
        shutil.copy2(source, target)
        manifest["files"]["source_image"] = target.name

    (destination / "config.yaml").write_text(config.dump())
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return destination, manifest


def main():
    args = parse_args()
    if args.max_samples is not None and args.max_samples <= 0:
        raise ValueError("--max-samples 必须为正数")
    output_dir = output_path(args.output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"输出目录必须为空，避免混入不同 checkpoint 的 fixture: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset, model = configure_model(args)
    records = selected_records(dataset, args.sensors, args.max_samples)
    if not records:
        raise RuntimeError("未选择到任何图像记录")
    if len(records) % len(args.sensors) != 0:
        raise RuntimeError("选中的记录数与相机数不匹配")

    index_entries = []
    for ordinal, (dataset_index, image_info, sensor) in enumerate(records, start=1):
        fixture_dir, manifest = save_fixture(
            dataset, model, args.split, dataset_index, image_info, sensor, output_dir, args
        )
        index_entries.append(
            {
                "fixture": fixture_dir.name,
                "sample_token": manifest["sample_token"],
                "sensor": sensor,
                "image_id": manifest["image_id"],
            }
        )
        print(f"[{ordinal}/{len(records)}] exported {fixture_dir.name}")

    batch_manifest = {
        "schema_version": 1,
        "split": args.split,
        "checkpoint": config.MODEL.LOAD_DIR,
        "sensors": args.sensors,
        "sample_count": len(records) // len(args.sensors),
        "camera_fixture_count": len(records),
        "save_head_outputs": args.save_head_outputs,
        "copy_source_image": args.copy_source_image,
        "fixtures": index_entries,
    }
    (output_dir / "batch_manifest.json").write_text(json.dumps(batch_manifest, indent=2))
    print(f"批量导出完成: {output_dir}")


if __name__ == "__main__":
    main()
