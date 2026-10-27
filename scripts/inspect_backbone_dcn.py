"""
捕获CenterFusion骨干网络fixture使用的DCNv2算子契约
本报告在引入ONNX符号推导或TensorRT自定义插件之前生成
记录部署导出所用的同一骨干前传链路中，观测到的模块参数与张量信息

使用示例：
    python scripts/inspect_backbone_dcn.py \
        --cfg <CenterFusion 配置文件路径> \
        --fixture-dir <由 export_fixture 导出的目录 (内部包含 .npy 文件及 PyTorch 的导出参考值)> \
        --output <生成文件导出路径> \
        --device cuda
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import torchvision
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
    """解析命令行参数：读取fixture，导出DCN算子契约报告"""
    parser = argparse.ArgumentParser(
        description="针对单个fixture，检查CenterFusion DLA骨干中所有DeformConv调用"
    )
    parser.add_argument(
        "--cfg", default=str(CENTERFUSION_ROOT / "configs" / "centerfusion_debug.yaml")
    )
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--fixture-dir", required=True)
    parser.add_argument(
        "--output",
        default=None,
        help="JSON报告输出路径；默认保存到 <fixture-dir>/dcn_contract.json",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()

def shape_of(tensor):
    """返回张量shape转为list，方便json序列化"""
    return list(tensor.shape)

def resolve_device(requested):
    """自动解析运行设备：auto优先cuda，回退cpu；cuda不可用时抛异常"""
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda was requested, but CUDA is unavailable")
        return torch.device("cuda")
    if requested == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def configure_model(args, fixture_dir):
    """加载配置、数据集、模型权重；返回eval模式模型与checkpoint路径"""
    manifest = json.loads((fixture_dir / "manifest.json").read_text())
    updateConfig(config, SimpleNamespace(cfg=str(input_path(args.cfg)), opts=[]))
    configure_centerfusion_paths(config)
    dataset_class = getDataset(config.DATASET.DATASET)
    updateDatasetAndModelConfig(config, dataset_class)
    # 权重优先级：命令行参数 > fixture清单 > 配置文件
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
    """静态提取DeformConv模块的算子参数，生成算子契约静态描述（不跑前向）"""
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
    """注册forward钩子：捕获前向推理时真实输入、offset/mask、输出张量shape"""
    handles = []
    for name, module in modules.items():
        record = records[name]
        # 前向预处理钩子：捕获输入特征图shape
        def input_hook(_, inputs, record=record):
            record["observed_input_shape"] = shape_of(inputs[0])
        # offset_mask卷积输出钩子：拆分offset、mask通道，记录各部分shape
        def offset_mask_hook(_, __, output, record=record):
            offset_mask_shape = shape_of(output)
            batch, channels, height, width = offset_mask_shape
            if channels % 3 != 0:
                raise RuntimeError(f"{record['name']}: offset_mask has invalid channel count {channels}")
            part_channels = channels // 3
            record["observed_offset_mask_shape"] = offset_mask_shape
            record["observed_offset_shape"] = [batch, 2 * part_channels, height, width]
            record["observed_mask_shape"] = [batch, part_channels, height, width]
        # 可变形卷积输出钩子：记录最终输出特征图shape
        def output_hook(_, __, output, record=record):
            record["observed_output_shape"] = shape_of(output)
        handles.append(module.register_forward_pre_hook(input_hook))
        handles.append(module.conv_offset_mask.register_forward_hook(offset_mask_hook))
        handles.append(module.register_forward_hook(output_hook))
    return handles

def main():
    """主流程：加载fixture图像，执行骨干前传，通过钩子采集DCN算子静态+运行时shape，输出json契约文件"""
    args = parse_args()
    fixture_dir = input_path(args.fixture_dir)
    if not fixture_dir.is_dir():
        raise FileNotFoundError(f"Fixture directory does not exist: {fixture_dir}")
    model, checkpoint = configure_model(args, fixture_dir)
    device = resolve_device(args.device)
    # 读取fixture内预存的NCHW图像张量
    image = torch.from_numpy(np.load(fixture_dir / "image.npy")).float()
    if image.ndim != 4:
        raise ValueError(f"Expected image.npy in NCHW format, got shape {tuple(image.shape)}")
    # 筛选模型中全部DeformConv模块（DLA骨干里的DCNv2）
    modules = {
        name: module for name, module in model.named_modules() if isinstance(module, DeformConv)
    }
    if not modules:
        raise RuntimeError("No DeformConv modules found in the loaded model")
    # 预先提取每个DCN模块静态参数
    records = {name: module_contract(name, module) for name, module in modules.items()}
    model.to(device)
    image = image.to(device)
    # 注册钩子，采集运行时张量信息
    handles = add_runtime_hooks(modules, records)
    try:
        with torch.inference_mode():
            # 只跑骨干网络，不跑后面检测头/融合分支
            features = model.forwardBackbone(image, None, None, None)[0]
    finally:
        # 无论是否异常，都移除钩子，防止污染后续模型使用
        for handle in handles:
            handle.remove()
    # 校验：所有DCN模块必须在前向中被执行到
    missing = [name for name, record in records.items() if "observed_output_shape" not in record]
    if missing:
        raise RuntimeError(f"DeformConv modules were not executed: {missing}")
    # 组装完整报告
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
    report_path = (
        output_path(args.output) if args.output else fixture_dir / "dcn_contract.json"
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"DCNv2 contract: {report_path}")
    print(f"DeformConv calls: {len(records)}")
    print(f"Backbone: {report['backbone']['input_shape']} -> {report['backbone']['output_shape']}")

if __name__ == "__main__":
    main()
