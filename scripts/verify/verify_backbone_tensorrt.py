"""
验证 TensorRT Backbone engine 的 image -> features 输出

示例:
    python scripts/verify/verify_backbone_tensorrt.py \
        --engine <backbone engine 路径> \
        --image <image.npy 路径> \
        --reference <参考 features.npy 路径> \
        --plugin build/centerfusion_trt_runtime/libcenterfusion_dcn_plugin.so \
        --output-dir <backbone 输出 backbone_tensorrt_features.npy 及对比结果导出目录> \
        --fail-on-mismatch
"""
import argparse
import ctypes
import json
from pathlib import Path

import numpy as np
import torch


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="Validate a TensorRT Backbone engine against a fixture feature tensor"
    )
    parser.add_argument("--engine", required=True, type=Path)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--plugin", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--atol", type=float, default=1e-3)
    parser.add_argument("--rtol", type=float, default=1e-3)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--fail-on-mismatch", action="store_true")
    return parser.parse_args()


def torch_dtype(trt_dtype):
    """将TensorRT数据类型转为torch dtype"""
    import tensorrt as trt
    return torch.from_numpy(np.empty((), dtype=np.dtype(trt.nptype(trt_dtype)))).dtype


def load_plugin(path):
    """加载DCN自定义插件so，全局注册算子，反序列化engine时才能找到ModulatedDeformConv"""
    if not path.is_file():
        raise FileNotFoundError(path)
    # 旧版TensorRT插件注册机制：必须在创建runtime前dlopen，全局符号可见
    ctypes.CDLL(str(path.resolve()), mode=ctypes.RTLD_GLOBAL)


def run_engine(engine_path, image, plugin_path, device_index):
    """加载并执行TensorRT backbone引擎，输入image，输出features"""
    import tensorrt as trt
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; Backbone engine validation requires Orin GPU")
    torch.cuda.set_device(device_index)
    load_plugin(plugin_path)

    # 创建TRT runtime，反序列化engine
    runtime = trt.Runtime(trt.Logger(trt.Logger.ERROR))
    engine = runtime.deserialize_cuda_engine(engine_path.read_bytes())
    if engine is None:
        raise RuntimeError(f"Failed to deserialize TensorRT engine: {engine_path}")
    context = engine.create_execution_context()
    if context is None:
        raise RuntimeError("Failed to create TensorRT execution context")

    # 校验输入张量：只允许一个输入，名字必须是image
    input_names = [
        engine.get_tensor_name(index)
        for index in range(engine.num_io_tensors)
        if engine.get_tensor_mode(engine.get_tensor_name(index)) == trt.TensorIOMode.INPUT
    ]
    if input_names != ["image"]:
        raise ValueError(f"Expected one input named 'image', got {input_names}")

    # 校验输入shape、dtype和engine预期一致
    expected_image_shape = tuple(context.get_tensor_shape("image"))
    if tuple(image.shape) != expected_image_shape:
        raise ValueError(
            f"image shape {image.shape} does not match engine input {expected_image_shape}"
        )
    if image.dtype != np.float32:
        raise ValueError(f"image must be float32, got {image.dtype}")

    device = torch.device(f"cuda:{device_index}")
    bindings = {"image": torch.from_numpy(image).to(device)}
    output_names = []
    # 预分配输出GPU显存，绑定所有IO tensor
    for index in range(engine.num_io_tensors):
        name = engine.get_tensor_name(index)
        if engine.get_tensor_mode(name) != trt.TensorIOMode.OUTPUT:
            continue
        output_names.append(name)
        bindings[name] = torch.empty(
            tuple(context.get_tensor_shape(name)),
            dtype=torch_dtype(engine.get_tensor_dtype(name)),
            device=device,
        )

    # 校验输出张量：只允许一个输出，名字必须是features
    if output_names != ["features"]:
        raise ValueError(f"Expected one output named 'features', got {output_names}")

    # 设置GPU地址绑定，异步执行推理
    for name, tensor in bindings.items():
        if not context.set_tensor_address(name, tensor.data_ptr()):
            raise RuntimeError(f"TensorRT rejected binding for {name}")
    if not context.execute_async_v3(torch.cuda.current_stream(device_index).cuda_stream):
        raise RuntimeError("TensorRT inference failed")
    torch.cuda.synchronize(device_index)
    # 结果拷回CPU并转numpy返回
    return bindings["features"].detach().cpu().numpy()


def main():
    """主流程：加载数据、跑TRT推理、和参考特征做误差比对、生成校验报告"""
    args = parse_args()
    # 前置检查所有输入文件存在
    for path in (args.engine, args.image, args.reference, args.plugin):
        if not path.is_file():
            raise FileNotFoundError(path)
    image = np.load(args.image)
    reference = np.load(args.reference)
    actual = run_engine(args.engine, image, args.plugin, args.device)

    # shape一致性校验
    if actual.shape != reference.shape:
        raise ValueError(f"features shape {actual.shape} does not match reference {reference.shape}")
    error = np.abs(actual - reference)
    # 按绝对误差+相对误差判断是否对齐
    passed = bool(np.allclose(reference, actual, atol=args.atol, rtol=args.rtol))

    # 组装校验报告json
    report = {
        "engine": str(args.engine),
        "image": str(args.image),
        "reference": str(args.reference),
        "plugin": str(args.plugin),
        "atol": args.atol,
        "rtol": args.rtol,
        "shape": list(actual.shape),
        "max_abs_error": float(error.max()),
        "mean_abs_error": float(error.mean()),
        "matching_elements": int(np.count_nonzero(np.isclose(reference, actual, atol=args.atol, rtol=args.rtol))),
        "total_elements": int(error.size),
        "passed": passed,
    }
    output_dir = args.output_dir or args.engine.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    # 保存TRT输出的feature和校验报告
    np.save(output_dir / "backbone_tensorrt_features.npy", actual)
    (output_dir / "backbone_tensorrt_verification.json").write_text(json.dumps(report, indent=2) + "\n")

    print(f"features shape={actual.shape} max_abs={error.max():.6g} mean_abs={error.mean():.6g} {'PASS' if passed else 'FAIL'}")
    print(f"Saved report: {output_dir / 'backbone_tensorrt_verification.json'}")
    # 失败时返回非0退出码，方便CI/自动化脚本识别
    if args.fail_on_mismatch and not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
