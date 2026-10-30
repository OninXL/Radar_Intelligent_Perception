"""
导出 CenterFusion 各静态 CNN 模块为可独立测试的 ONNX 模型图，动态视锥关联逻辑不导出至 ONNX
CenterFusion 流程拆分:
1.backbone: 输入 image -> 输出 feature 骨干特征 (默认DLA骨干使用torchvision::deform_conv2d, 需要自定义ONNX/TensorRT插件才能导出)
2.stage1: feature 特征输入 -> 输出第一阶段视觉预测结果
3.frustum: 输入 stage1 预测结果, pc_dep, calib -> 输出 pc_hm 应用层/CUDA动态逻辑结果
4.stage2: 输入 feature 和 pc_hm -> 输出融合后第二阶段预测结果

使用示例：
    python scripts/export/export_onnx_modules.py \
        --cfg <centerfusion_debug.yaml 路径> \
        --fixture-dir <fixture 目录> \
        --output-dir <onnx 导出目录> \
        --attempt-backbone --register-dcn-symbolic --require-backbone --verify
"""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn

SCRIPTS_ROOT = Path(__file__).resolve().parents[1]
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))

from onnx_deform_conv import (
    CUSTOM_DOMAIN,
    CUSTOM_OP_TYPE,
    CUSTOM_OP_VERSION,
    register_deform_conv2d_symbolic,
)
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
from model import getModel, loadModel

# stage1输出头名称集合
STAGE1_NAMES = [
    "heatmap",
    "reg",
    "widthHeight",
    "depth",
    "rotation",
    "dimension",
    "amodal_offset",
]
# stage2融合后输出头名称集合
STAGE2_NAMES = ["depth2", "rotation2", "velocity", "nuscenes_att"]


class BackboneWrapper(nn.Module):
    """骨干网络包装器：只执行DLA骨干前向，输出图像特征"""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image):
        return self.model.forwardBackbone(image, None, None, None)[0]


class Stage1Wrapper(nn.Module):
    """第一阶段检测头包装器：输入骨干特征，输出未融合雷达的stage1预测"""
    def __init__(self, model):
        super().__init__()
        self.head = model.detectHead_0

    def forward(self, features):
        output = self.head.fowardFirstStage(features, None)
        return tuple(output[name] for name in STAGE1_NAMES)


class Stage2Wrapper(nn.Module):
    """第二阶段融合头包装器：输入骨干特征+pc_hm雷达视锥特征，输出融合后预测"""
    def __init__(self, model):
        super().__init__()
        self.head = model.detectHead_0

    def forward(self, features, pc_hm):
        fused_features, _ = self.head.combiner(features, pc_hm)
        depth2 = self.head.depthSigmoid(self.head.depth2(fused_features))
        rotation2 = self.head.rotation2(fused_features)
        velocity = self.head.velocity(fused_features)
        attributes = self.head.nuscenes_att(fused_features)
        return depth2, rotation2, velocity, attributes


def parse_args():
    parser = argparse.ArgumentParser(
        description="Export and verify CenterFusion backbone/stage heads as ONNX"
    )
    parser.add_argument(
        "--cfg", default=str(CENTERFUSION_ROOT / "configs" / "centerfusion_debug.yaml")
    )
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--fixture-dir", required=True)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument(
        "--require-backbone",
        action="store_true",
        help="Fail when the backbone cannot be exported (DLA DeformConv requires a custom plugin).",
    )
    parser.add_argument(
        "--attempt-backbone",
        action="store_true",
        help="Try the known‑blocked DLA backbone export and record the exporter error.",
    )
    parser.add_argument(
        "--register-dcn-symbolic",
        action="store_true",
        help=(
            "Register com.centerfusion::ModulatedDeformConv for torchvision::deform_conv2d "
            "before exporting the backbone."
        ),
    )
    return parser.parse_args()


def export_graph(module, inputs, path, input_names, output_names, opset, custom_opsets=None):
    """导出单个pytorch模块为ONNX文件"""
    torch.onnx.export(
        module,
        inputs,
        str(path),
        input_names=input_names,
        output_names=output_names,
        opset_version=opset,
        do_constant_folding=True,
        dynamo=False,
        custom_opsets=custom_opsets,
    )


def inspect_backbone_custom_nodes(path):
    """校验导出的backbone onnx中自定义节点契约是否符合预期"""
    import onnx

    onnx_model = onnx.load(str(path))
    onnx.checker.check_model(onnx_model)
    custom_nodes = [
        node
        for node in onnx_model.graph.node
        if node.domain == CUSTOM_DOMAIN and node.op_type == CUSTOM_OP_TYPE
    ]
    expected_attributes = {
        "kernel_h",
        "kernel_w",
        "stride_h",
        "stride_w",
        "pad_h",
        "pad_w",
        "dilation_h",
        "dilation_w",
        "groups",
        "offset_groups",
        "use_mask",
    }
    for index, node in enumerate(custom_nodes):
        attributes = {attribute.name for attribute in node.attribute}
        if attributes != expected_attributes:
            raise ValueError(
                f"Backbone custom node {index} attributes {sorted(attributes)} do not match "
                f"the plugin contract {sorted(expected_attributes)}"
            )
        if len(node.input) != 5:
            raise ValueError(
                f"Backbone custom node {index} has {len(node.input)} inputs; expected "
                "input, offset, mask, weight, bias"
            )
    domain_versions = {item.domain: item.version for item in onnx_model.opset_import}
    if domain_versions.get(CUSTOM_DOMAIN) != CUSTOM_OP_VERSION:
        raise ValueError(
            f"Backbone custom domain version {domain_versions.get(CUSTOM_DOMAIN)} does not match "
            f"{CUSTOM_OP_VERSION}"
        )
    return {
        "custom_domain": CUSTOM_DOMAIN,
        "custom_op_type": CUSTOM_OP_TYPE,
        "custom_op_version": CUSTOM_OP_VERSION,
        "custom_node_count": len(custom_nodes),
        "custom_node_input_order": ["input", "offset", "mask", "weight", "bias"],
    }


def compare_outputs(name, expected, actual):
    """对比onnx推理输出与pytorch参考输出，计算最大绝对误差"""
    if len(expected) != len(actual):
        raise ValueError(f"{name}: expected {len(expected)} outputs but received {len(actual)}")
    maximum = 0.0
    for index, (reference, candidate) in enumerate(zip(expected, actual)):
        error = float(np.max(np.abs(reference - candidate)))
        maximum = max(maximum, error)
        print(f"{name}[{index}] max_abs_error={error:.6g}")
    return maximum


def fixture_outputs(fixture_path, names):
    """读取fixture导出npz中完整模型运行得到的layer0参考输出"""
    with np.load(fixture_path) as archive:
        missing = [f"layer0_{name}" for name in names if f"layer0_{name}" not in archive]
        if missing:
            raise KeyError(f"Incompatible fixture, missing complete‑model outputs: {missing}")
        return tuple(archive[f"layer0_{name}"] for name in names)


def verify_graph(path, inputs, expected, input_names):
    """使用onnxruntime运行onnx，校验输出与pytorch参考一致性"""
    import onnxruntime as ort
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    feed = {name: value.detach().cpu().numpy() for name, value in zip(input_names, inputs)}
    return compare_outputs(path.stem, expected, session.run(None, feed))


def main():
    args = parse_args()
    if args.register_dcn_symbolic and not (args.attempt_backbone or args.require_backbone):
        raise ValueError("--register-dcn-symbolic requires --attempt-backbone or --require-backbone")
    if args.register_dcn_symbolic:
        register_deform_conv2d_symbolic(args.opset)
    fixture_dir = input_path(args.fixture_dir)
    manifest = json.loads((fixture_dir / "manifest.json").read_text())
    updateConfig(config, SimpleNamespace(cfg=str(input_path(args.cfg)), opts=[]))
    configure_centerfusion_paths(config)
    dataset_class = getDataset(config.DATASET.DATASET)
    updateDatasetAndModelConfig(config, dataset_class)

    fixture_checkpoint = manifest.get("checkpoint")
    checkpoint = args.checkpoint or fixture_checkpoint or config.MODEL.LOAD_DIR
    if not checkpoint:
        raise ValueError("No checkpoint specified by --checkpoint, fixture manifest, or config")
    checkpoint = input_path(checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"Checkpoint for this fixture does not exist: {checkpoint}. "
            "Pass --checkpoint only when intentionally validating a new model."
        )
    if str(checkpoint) != config.MODEL.LOAD_DIR:
        config.defrost()
        config.MODEL.LOAD_DIR = str(checkpoint)
        config.freeze()

    model = getModel(config)
    _, model, _ = loadModel(model, config)
    model.eval()

    image = torch.from_numpy(np.load(fixture_dir / "image.npy")).float()
    pc_hm = torch.from_numpy(
        np.load(fixture_dir / "pytorch_outputs.npz")["layer0_pc_hm_full"]
    ).float()

    backbone = BackboneWrapper(model).eval()
    stage1 = Stage1Wrapper(model).eval()
    stage2 = Stage2Wrapper(model).eval()

    fixture_stage1 = fixture_outputs(fixture_dir / "pytorch_outputs.npz", STAGE1_NAMES)
    fixture_stage2 = fixture_outputs(fixture_dir / "pytorch_outputs.npz", STAGE2_NAMES)

    if torch.cuda.is_available():
        model.cuda()
        with torch.no_grad():
            cuda_features = backbone(image.cuda())
            cuda_stage1 = stage1(cuda_features)
            cuda_stage2 = stage2(cuda_features, pc_hm.cuda())

        wrapper_checks = {
            "device": "cuda",
            "stage1_vs_full_model": compare_outputs(
                "stage1 CUDA wrapper vs full model",
                fixture_stage1,
                [item.detach().cpu().numpy() for item in cuda_stage1],
            ),
            "stage2_vs_full_model": compare_outputs(
                "stage2 CUDA wrapper vs full model",
                fixture_stage2,
                [item.detach().cpu().numpy() for item in cuda_stage2],
            ),
        }
        features = cuda_features.cpu()
        model.cpu()
        with torch.no_grad():
            stage1_reference = stage1(features)
            stage2_reference = stage2(features, pc_hm)
    else:
        wrapper_checks = {
            "device": "cpu",
            "skipped": "Fixture is CUDA‑generated; CPU DLA DeformConv is not numerically comparable.",
        }
        with torch.no_grad():
            features = backbone(image)
            stage1_reference = stage1(features)
            stage2_reference = stage2(features, pc_hm)

    output_dir = output_path(args.output_dir or OUTPUT_ROOT / "onnx" / fixture_dir.name)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "features.npy", features.detach().cpu().numpy())

    graphs = [
        ("stage1", stage1, (features,), ["features"], STAGE1_NAMES, stage1_reference),
        (
            "stage2",
            stage2,
            (features, pc_hm),
            ["features", "pc_hm"],
            STAGE2_NAMES,
            stage2_reference,
        ),
    ]

    result = {
        "fixture": str(fixture_dir),
        "checkpoint": config.MODEL.LOAD_DIR,
        "opset": args.opset,
        "interfaces": {
            "backbone": {
                "inputs": {"image": list(image.shape)},
                "outputs": {"features": list(features.shape)},
            },
            "stage1": {"inputs": {"features": list(features.shape)}, "outputs": STAGE1_NAMES},
            "frustum": {
                "inputs": {
                    "stage1": STAGE1_NAMES,
                    "pc_dep": list(np.load(fixture_dir / "pc_dep.npy").shape),
                    "calib": list(np.load(fixture_dir / "calib.npy").shape),
                },
                "outputs": {"pc_hm": list(pc_hm.shape)},
                "exported": False,
                "reason": "Dynamic proposal‑to‑radar frustum association remains application/CUDA code.",
            },
            "stage2": {
                "inputs": {"features": list(features.shape), "pc_hm": list(pc_hm.shape)},
                "outputs": STAGE2_NAMES,
            },
        },
        "pytorch_wrapper_vs_full_model_max_abs_error": wrapper_checks,
        "graphs": {},
    }

    custom_opsets = {CUSTOM_DOMAIN: CUSTOM_OP_VERSION} if args.register_dcn_symbolic else None

    if args.attempt_backbone or args.require_backbone:
        graphs.insert(0, ("backbone", backbone, (image,), ["image"], ["features"], (features,)))
    else:
        result["graphs"]["backbone"] = {
            "status": "skipped",
            "reason": "DLA uses torchvision::deform_conv2d; export needs a registered custom ONNX/TensorRT plugin.",
        }

    for name, module, inputs, input_names, output_names, reference in graphs:
        path = output_dir / f"{name}.onnx"
        try:
            graph_custom_opsets = custom_opsets if name == "backbone" else None
            export_graph(
                module, inputs, path, input_names, output_names, args.opset, graph_custom_opsets
            )
            graph_result = {"path": str(path), "status": "exported"}
            if name == "backbone" and args.register_dcn_symbolic:
                graph_result["custom_dcn"] = inspect_backbone_custom_nodes(path)
            if args.verify:
                if name == "backbone" and args.register_dcn_symbolic:
                    graph_result["onnxruntime_verification"] = {
                        "status": "skipped",
                        "reason": "ONNX Runtime has no com.centerfusion ModulatedDeformConv kernel; "
                        "validate this graph with the TensorRT plugin on Orin.",
                    }
                else:
                    graph_result["max_abs_error"] = verify_graph(
                        path, inputs, [item.detach().cpu().numpy() for item in reference], input_names
                    )
            result["graphs"][name] = graph_result
            print(f"Exported {path}")
        except Exception as exc:
            result["graphs"][name] = {"status": "failed", "error": str(exc)}
            print(f"Failed to export {name}: {exc}")

    (output_dir / "export_manifest.json").write_text(json.dumps(result, indent=2))

    failures = [
        name
        for name, entry in result["graphs"].items()
        if entry["status"] == "failed" and (name != "backbone" or args.require_backbone)
    ]
    if failures:
        raise SystemExit(f"ONNX export incomplete: {', '.join(failures)}. See {output_dir / 'export_manifest.json'}")


if __name__ == "__main__":
    main()
