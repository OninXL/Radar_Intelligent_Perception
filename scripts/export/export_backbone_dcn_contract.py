"""
从单样本参考 fixture 导出实际执行的 Backbone DCNv2 契约
报告记录 PyTorch Backbone 前向实际执行的 DeformConv 模块参数和运行时张量 shape
作为自定义 ONNX symbolic 与 TensorRT plugin 的独立对照

使用示例：
    python scripts/export/export_backbone_dcn_contract.py \
        --fixture-dir <fixture 目录> \
        --output <xxx.json 契约导出路径（最终文件自己取名）> \
        --device cuda
"""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torchvision

# 让位于 scripts/export/ 的脚本能复用 scripts/_centerfusion.py。
SCRIPTS_ROOT = Path(__file__).resolve().parents[1]
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))

from _centerfusion import (
    CENTERFUSION_ROOT,
    bootstrap_centerfusion,
    configure_centerfusion_paths,
    input_path,
    output_path,
)

bootstrap_centerfusion()

from config import config, updateConfig, updateDatasetAndModelConfig
from dataset import getDataset
from model import getModel, loadModel
from model.networks.dla import DeformConv


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="Export the executed CenterFusion DLA DeformConv contract from one fixture."
    )
    parser.add_argument(
        "--cfg", default=str(CENTERFUSION_ROOT / "configs" / "centerfusion_debug.yaml")
    )
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--fixture-dir", required=True)
    parser.add_argument(
        "--output",
        default=None,
        help="JSON report path; defaults to <fixture-dir>/backbone_dcn_contract.json",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def shape_of(tensor):
    """返回张量的 shape 列表，方便 JSON 序列化"""
    return list(tensor.shape)


def resolve_device(requested):
    """解析 --device 参数，返回 torch.device 对象"""
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda was requested, but CUDA is unavailable")
        return torch.device("cuda")
    if requested == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def configure_model(args, fixture_dir):
    """加载模型并返回已加载的模型和实际使用的 checkpoint 路径"""
    manifest = json.loads((fixture_dir / "manifest.json").read_text())
    updateConfig(config, SimpleNamespace(cfg=str(input_path(args.cfg)), opts=[]))
    configure_centerfusion_paths(config)
    dataset_class = getDataset(config.DATASET.DATASET)
    updateDatasetAndModelConfig(config, dataset_class)

    checkpoint = args.checkpoint or manifest.get("checkpoint") or config.MODEL.LOAD_DIR
    if not checkpoint:
        raise ValueError("No checkpoint specified by --checkpoint, fixture manifest, or config")
    checkpoint = input_path(checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint}")
    if str(checkpoint) != config.MODEL.LOAD_DIR:
        config.defrost()
        config.MODEL.LOAD_DIR = str(checkpoint)
        config.freeze()

    model = getModel(config)
    _, model, _ = loadModel(model, config)
    return model.eval(), checkpoint


def module_contract(name, module):
    """从 DeformConv 模块本身提取 plugin 所需的静态卷积参数"""
    kernel_h, kernel_w = module.kernel_size
    mask_channels = kernel_h * kernel_w
    offset_groups = module.conv_offset_mask.out_channels // (3 * mask_channels)
    return {
        "name": name,
        "operator": "torchvision::deform_conv2d",
        "input_layout": "NCHW",
        "kernel_size": list(module.kernel_size),
        "stride": list(module.stride),
        "padding": list(module.padding),
        "dilation": list(module.dilation),
        "groups": module.groups,
        "offset_groups": offset_groups,
        "use_mask": True,
        "offset_mask_conv": {
            "weight_shape": shape_of(module.conv_offset_mask.weight),
            "bias_shape": shape_of(module.conv_offset_mask.bias),
            "output_channels": module.conv_offset_mask.out_channels,
        },
        "deformable_conv": {
            "weight_shape": shape_of(module.weight),
            "bias_shape": shape_of(module.bias) if module.bias is not None else None,
        },
        "onnx_boundary": {
            "standard_nodes_before_plugin": ["Conv", "Split", "Concat", "Sigmoid"],
            "plugin_inputs": ["input", "offset", "mask", "weight", "bias"],
            "mask_is_sigmoid_output": True,
        },
    }


def add_runtime_hooks(modules, records):
    """通过 hook 记录真实前向中的特征、offset、mask 和输出 shape"""
    handles = []
    for name, module in modules.items():
        record = records[name]

        def input_hook(_, inputs, record=record):
            record["observed_input_shape"] = shape_of(inputs[0])

        def offset_mask_hook(_, __, output, record=record):
            batch, channels, height, width = shape_of(output)
            if channels % 3 != 0:
                raise RuntimeError(f"{record['name']}: invalid offset/mask channel count {channels}")
            # conv_offset_mask 按 offset_x、offset_y、mask 三部分拼接通道
            part_channels = channels // 3
            record["observed_offset_mask_shape"] = [batch, channels, height, width]
            record["observed_offset_shape"] = [batch, 2 * part_channels, height, width]
            record["observed_mask_shape"] = [batch, part_channels, height, width]

        def output_hook(_, __, output, record=record):
            record["observed_output_shape"] = shape_of(output)

        handles.append(module.register_forward_pre_hook(input_hook))
        handles.append(module.conv_offset_mask.register_forward_hook(offset_mask_hook))
        handles.append(module.register_forward_hook(output_hook))
    return handles


def main():
    args = parse_args()
    fixture_dir = input_path(args.fixture_dir)
    if not fixture_dir.is_dir():
        raise FileNotFoundError(f"Fixture directory does not exist: {fixture_dir}")

    model, checkpoint = configure_model(args, fixture_dir)
    device = resolve_device(args.device)
    # 使用 fixture 固定保存的 NCHW 图像，避免重新预处理带来的变量
    image = torch.from_numpy(np.load(fixture_dir / "image.npy")).float()
    if image.ndim != 4:
        raise ValueError(f"Expected image.npy in NCHW format, got shape {tuple(image.shape)}")

    # 收集 DLA Backbone 的所有可变形卷积模块及其静态契约
    modules = {
        name: module for name, module in model.named_modules() if isinstance(module, DeformConv)
    }
    if not modules:
        raise RuntimeError("No DeformConv modules found in the loaded model")
    records = {name: module_contract(name, module) for name, module in modules.items()}

    model.to(device)
    image = image.to(device)
    # 仅运行 Backbone，hook 会填充每个 DCNv2 的运行时信息
    handles = add_runtime_hooks(modules, records)
    try:
        with torch.inference_mode():
            features = model.forwardBackbone(image, None, None, None)[0]
    finally:
        for handle in handles:
            handle.remove()

    # 所有静态模块都必须实际执行过，契约才可交给 ONNX/plugin 使用
    missing = [name for name, record in records.items() if "observed_output_shape" not in record]
    if missing:
        raise RuntimeError(f"DeformConv modules were not executed: {missing}")

    report = {
        "schema_version": 1,
        "fixture": str(fixture_dir),
        "checkpoint": str(checkpoint),
        "execution_device": str(device),
        "versions": {
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "cuda": torch.version.cuda,
            "torchvision_deform_conv2d_schema": str(
                torch.ops.torchvision.deform_conv2d.default._schema
            ),
        },
        "numeric_settings": {
            "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        },
        "backbone": {
            "input_name": "image",
            "input_shape": shape_of(image),
            "output_name": "features",
            "output_shape": shape_of(features),
            "output_dtype": str(features.dtype).replace("torch.", ""),
        },
        "deform_conv_count": len(records),
        "deform_convs": list(records.values()),
    }
    # 显式输出路径相对仓库根目录解析；未指定时写回 fixture 目录
    report_path = output_path(args.output) if args.output else fixture_dir / "backbone_dcn_contract.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n")

    print(f"DCNv2 contract: {report_path}")
    print(f"DeformConv calls: {len(records)}")
    print(f"Backbone: {report['backbone']['input_shape']} -> {report['backbone']['output_shape']}")


if __name__ == "__main__":
    main()
