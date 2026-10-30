"""
导出 CenterFusion 单样本推理 fixture，用于部署一致性校验
加载 nuScenes 指定样本，执行前向推理，导出输入张量、中间特征、模型输出与元数据

使用示例：
    python scripts/export/export_single_reference_fixture.py \
        --sample-token <参考样本的 sample-token> \
        --sensor <参考样本所在的传感器> \
        --output-dir <fixture 导出目录>
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch

SCRIPTS_ROOT = Path(__file__).resolve().parents[1]
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))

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
from dataset import getDataset
from model import fusionDecode, getModel, loadModel
from utils.postProcess import postProcess


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="Export one CenterFusion deployment fixture from a nuScenes sample"
    )
    parser.add_argument(
        "--cfg", default=str(CENTERFUSION_ROOT / "configs" / "centerfusion_debug.yaml")
    )
    parser.add_argument("--split", default="mini_val")
    parser.add_argument("--sample-token", required=True)
    parser.add_argument("--sensor", default="CAM_FRONT", choices=["CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_RIGHT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_FRONT_LEFT"])
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--output-dir", default=str(OUTPUT_ROOT / "fixtures"))
    return parser.parse_args()


def to_numpy(value):
    """torch.Tensor转cpu numpy数组，兼容普通ndarray输入"""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def find_image(dataset, sample_token, sensor):
    """根据sample_token与sensor名称查找dataset内对应的图像索引与图像信息"""
    sensor_ids = {name: sensor_id for sensor_id, name in dataset.SENSOR_NAME.items()}
    if sensor not in sensor_ids:
        raise ValueError(f"Unknown sensor {sensor}. Choices: {sorted(sensor_ids)}")
    for index, image_id in enumerate(dataset.images):
        image_info = dataset.coco.loadImgs(ids=[image_id])[0]
        if image_info["sample_token"] == sample_token and image_info["sensor_id"] == sensor_ids[sensor]:
            return index, image_info
    raise ValueError(f"No {sensor} image for sample token {sample_token} in {dataset.split}")


def main():
    """主流程：加载配置、模型、数据集样本，执行推理，导出fixture文件集合"""
    args = parse_args()
    updateConfig(config, SimpleNamespace(cfg=str(input_path(args.cfg)), opts=[]))
    configure_centerfusion_paths(config)
    dataset_class = getDataset(config.DATASET.DATASET)
    updateDatasetAndModelConfig(config, dataset_class)

    if args.checkpoint:
        config.defrost()
        config.MODEL.LOAD_DIR = str(input_path(args.checkpoint))
        config.freeze()

    if not config.MODEL.LOAD_DIR:
        raise ValueError("A model checkpoint is required via MODEL.LOAD_DIR or --checkpoint")

    model = getModel(config)
    _, model, _ = loadModel(model, config)
    model.eval().cuda()

    dataset = dataset_class(config, args.split)
    index, image_info = find_image(dataset, args.sample_token, args.sensor)
    item = dataset[index]

    image = item["image"].unsqueeze(0).cuda()
    calib = torch.from_numpy(item["calib"]).unsqueeze(0).cuda()
    pc_dep = torch.from_numpy(item["pc_dep"]).unsqueeze(0).cuda()

    captured = {}

    def capture_fusion_input(_, inputs, __):
        """forward hook：捕获combiner输入frustum雷达‑图像融合特征图"""
        captured["pc_hm_full"] = inputs[1].detach().cpu()

    fusion_hook = model.detectHead_0.combiner.register_forward_hook(capture_fusion_input)
    with torch.no_grad():
        outputs = model(image, pc_dep=pc_dep, calib=calib)
    fusion_hook.remove()

    decoded = fusionDecode(
        [dict(output) for output in outputs],
        outputSize=config.MODEL.OUTPUT_SIZE,
        K=config.MODEL.K,
        norm2d=config.MODEL.NORM_2D,
    )
    center = np.array([image_info["width"] / 2.0, image_info["height"] / 2.0], dtype=np.float32)
    scale = float(max(image_info["width"], image_info["height"]))
    decoded = postProcess(
        decoded,
        center,
        scale,
        config.MODEL.OUTPUT_SIZE[0],
        config.MODEL.OUTPUT_SIZE[1],
        calib,
    )

    base_out = output_path(args.output_dir)
    fixture_dir = base_out / f"{args.split}_{args.sensor}_{image_info['id']}"
    fixture_dir.mkdir(parents=True, exist_ok=True)

    config_path = fixture_dir / "config.yaml"
    config_path.write_text(config.dump())

    np.save(fixture_dir / "image.npy", to_numpy(image))
    np.save(fixture_dir / "calib.npy", to_numpy(calib))
    np.save(fixture_dir / "pc_dep.npy", to_numpy(pc_dep))

    output_arrays = {}
    for layer_index, output in enumerate(outputs):
        for name, value in output.items():
            if isinstance(value, torch.Tensor):
                output_arrays[f"layer{layer_index}_{name}"] = to_numpy(value)
    output_arrays["layer0_pc_hm_full"] = to_numpy(captured["pc_hm_full"])
    np.savez_compressed(fixture_dir / "pytorch_outputs.npz", **output_arrays)

    decoded_arrays = {name: to_numpy(value) for name, value in decoded.items()}
    np.savez_compressed(fixture_dir / "decoded_outputs.npz", **decoded_arrays)

    source_image = os.path.join(dataset.img_dir, image_info["file_name"])
    shutil.copy2(source_image, fixture_dir / Path(source_image).name)

    metadata = {
        "split": args.split,
        "sensor": args.sensor,
        "dataset_index": index,
        "image_id": image_info["id"],
        "sample_token": image_info["sample_token"],
        "source_image": image_info["file_name"],
        "checkpoint": config.MODEL.LOAD_DIR,
        "input_shapes": {
            "image": list(image.shape),
            "calib": list(calib.shape),
            "pc_dep": list(pc_dep.shape),
        },
        "output_arrays": sorted(output_arrays),
        "decoded_arrays": sorted(decoded_arrays),
    }
    (fixture_dir / "manifest.json").write_text(json.dumps(metadata, indent=2))

    print(f"Exported fixture: {fixture_dir}")
    print(f"Input tensors: image={tuple(image.shape)}, calib={tuple(calib.shape)}, pc_dep={tuple(pc_dep.shape)}")


if __name__ == "__main__":
    main()
