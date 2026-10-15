"""
使用 fixture 基准数据在 TensorRT 推理引擎跑 Stage1 并输出，校验推理输出与 PyTorch 原始输出是否一致

使用示例:
    python scripts/verify_stage1_tensorrt.py \
        --engine <stage1 TensorRT .engine 引擎文件路径> \
        --features <backbone 输出的特征文件路径 (由 export_onnx_modules 导出)> \
        --fixture-dir <由 export_fixture 导出的目录 (内部包含 .npy 文件及 PyTorch 的导出参考值)>
        --output-dir <生成文件导出路径>
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch

# Stage1输出头列表：热图、偏移、宽高、深度、旋转角、尺寸、amodal偏移
STAGE1_NAMES = [
    "heatmap",
    "reg",
    "widthHeight",
    "depth",
    "rotation",
    "dimension",
    "amodal_offset",
]


def parse_args():
    """解析命令行入参"""
    parser = argparse.ArgumentParser(
        description="Validate a static TensorRT Stage 1 engine against a PyTorch fixture"
    )
    parser.add_argument("--engine", required=True, type=Path)
    parser.add_argument("--features", required=True, type=Path)
    parser.add_argument("--fixture-dir", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--atol", type=float, default=1e-3)
    parser.add_argument("--rtol", type=float, default=1e-3)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--fail-on-mismatch", action="store_true")
    return parser.parse_args()


def torch_dtype(trt_dtype):
    """
    把TensorRT的dtype类型，转换成等价的torch.dtype
    """
    import tensorrt as trt
    return torch.from_numpy(np.empty((), dtype=np.dtype(trt.nptype(trt_dtype)))).dtype


def load_reference(fixture_dir):
    """
    加载fixture里保存的PyTorch Stage1真值输出
    """
    fixture_file = fixture_dir / "pytorch_outputs.npz"
    with np.load(fixture_file) as archive:
        missing = [f"layer0_{name}" for name in STAGE1_NAMES if f"layer0_{name}" not in archive]
        if missing:
            raise KeyError(f"Fixture lacks Stage 1 reference outputs: {missing}")
        return {name: archive[f"layer0_{name}"].copy() for name in STAGE1_NAMES}


def run_engine(engine_path, features, device_index):
    """
    反序列化加载stage1 engine，执行异步推理
    """
    import tensorrt as trt
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; TensorRT engine validation requires the Orin GPU")
    torch.cuda.set_device(device_index)

    logger = trt.Logger(trt.Logger.ERROR)
    runtime = trt.Runtime(logger)

    # 读取二进制engine，反序列化构建推理引擎对象
    engine = runtime.deserialize_cuda_engine(engine_path.read_bytes())
    if engine is None:
        raise RuntimeError(f"Failed to deserialize TensorRT engine: {engine_path}")
    
    # 创建执行上下文：保存中间张量显存、推理状态，多次推理复用
    context = engine.create_execution_context()
    if context is None:
        raise RuntimeError("Failed to create TensorRT execution context")

    # 遍历IO张量，收集所有输入张量名
    input_names = [
        engine.get_tensor_name(index)
        for index in range(engine.num_io_tensors)
        if engine.get_tensor_mode(engine.get_tensor_name(index)) == trt.TensorIOMode.INPUT
    ]
    if input_names != ["features"]:
        raise ValueError(f"Expected one input named 'features', got {input_names}")

    # 校验输入特征shape和engine期望输入shape匹配
    expected_shape = tuple(context.get_tensor_shape("features"))
    if tuple(features.shape) != expected_shape:
        raise ValueError(f"features shape {features.shape} does not match engine input {expected_shape}")
    if features.dtype != np.float32:
        raise ValueError(f"features must be float32, got {features.dtype}")

    bindings = dict()
    bindings["features"] = torch.from_numpy(features).to(device_index)

    output_names = []
    # 遍历IO张量，创建输出CUDA空tensor，绑定到bindings字典
    for index in range(engine.num_io_tensors):
        name = engine.get_tensor_name(index)
        if engine.get_tensor_mode(name) != trt.TensorIOMode.OUTPUT:
            continue
        output_names.append(name)
        shape = tuple(context.get_tensor_shape(name))
        bindings[name] = torch.empty(shape, dtype=torch_dtype(engine.get_tensor_dtype(name)), device=device_index)

    # 校验输出名集合完全等于Stage1定义的输出头
    if output_names != STAGE1_NAMES:
        raise ValueError(f"Unexpected Stage 1 outputs: {output_names}")

    # 设置张量显存地址给执行上下文，TRT通过data_ptr直接读写torch的cuda内存，无拷贝
    for name, tensor in bindings.items():
        if not context.set_tensor_address(name, tensor.data_ptr()):
            raise RuntimeError(f"TensorRT rejected binding for {name}")

    # 异步v3推理，绑定当前cuda流，kernel提交到GPU队列，函数立刻返回不等待完成
    if not context.execute_async_v3(torch.cuda.current_stream(device_index).cuda_stream):
        raise RuntimeError("TensorRT inference failed")
    torch.cuda.synchronize(device_index) # host阻塞，等待GPU上推理全部完成

    return {name: bindings[name].detach().cpu().numpy() for name in output_names}


def main():
    """
    工作流：
    1.加载engine反序列化
    2.加载features.npy作为输入跑TensorRT推理
    3.加载fixture的pytorch_outputs.npz拿参考真值
    4.逐输出头做误差统计、生成npz+json报告
    """
    args = parse_args()
    for path in (args.engine, args.features, args.fixture_dir / "pytorch_outputs.npz"):
        if not path.exists():
            raise FileNotFoundError(path)

    features = np.load(args.features)
    actual = run_engine(args.engine, features, args.device)
    reference = load_reference(args.fixture_dir)

    output_dir = args.output_dir or args.engine.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "engine": str(args.engine),
        "features": str(args.features),
        "fixture": str(args.fixture_dir),
        "atol": args.atol,
        "rtol": args.rtol,
        "outputs": {},
    }
    passed = True

    # 逐分支对比每个stage1输出头
    for name in STAGE1_NAMES:
        expected = reference[name]
        candidate = actual[name]
        if expected.shape != candidate.shape:
            raise ValueError(f"{name}: expected {expected.shape}, got {candidate.shape}")

        error = np.abs(expected - candidate)
        matches = bool(np.allclose(expected, candidate, atol=args.atol, rtol=args.rtol))
        passed = passed and matches

        report["outputs"][name] = {
            "shape": list(candidate.shape),
            "max_abs_error": float(error.max()),
            "mean_abs_error": float(error.mean()),
            "matching_elements": int(np.count_nonzero(np.isclose(expected, candidate, atol=args.atol, rtol=args.rtol))),
            "total_elements": int(error.size),
            "passed": matches,
        }
        print(
            f"{name:14s} max_abs={error.max():.6g} mean_abs={error.mean():.6g} "
            f"{'PASS' if matches else 'FAIL'}"
        )

    report["passed"] = passed
    np.savez_compressed(output_dir / "stage1_tensorrt_outputs.npz", **actual)
    (output_dir / "stage1_tensorrt_verification.json").write_text(json.dumps(report, indent=2))

    print(f"Saved outputs: {output_dir / 'stage1_tensorrt_outputs.npz'}")
    print(f"Saved report: {output_dir / 'stage1_tensorrt_verification.json'}")
    print(f"Verification: {'PASS' if passed else 'FAIL'}")

    if args.fail_on_mismatch and not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
