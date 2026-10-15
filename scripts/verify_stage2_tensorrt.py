"""
使用 features 和 TRT stage1 后经过 frustum 输出的 pc_hm 在 TRT 跑 Stage2 并输出，校验推理输出与 PyTorch 原始输出是否一致

使用示例:
    python scripts/verify_stage2_tensorrt.py \
        --engine <stage2 TensorRT .engine 引擎文件路径> \
        --features <backbone 输出的特征文件路径 (由 export_onnx_modules 导出)> \
        --pc-hm <TRT stage1 后经过 frustum 输出的 pc_hm 文件路径> \
        --fixture-dir <由 export_fixture 导出的目录 (内部包含 .npy 文件及 PyTorch 的导出参考值)>
        --output-dir <生成文件导出路径>
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch

# Stage2输出头：深度2、旋转2、速度、nuscenes属性
STAGE2_NAMES = ["depth2", "rotation2", "velocity", "nuscenes_att"]


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="Validate a static TensorRT Stage 2 engine against a PyTorch fixture"
    )
    parser.add_argument("--engine", required=True, type=Path)
    parser.add_argument("--features", required=True, type=Path)
    parser.add_argument("--pc-hm", required=True, type=Path)
    parser.add_argument("--fixture-dir", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--atol", type=float, default=1e-3)
    parser.add_argument("--rtol", type=float, default=1e-3)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--fail-on-mismatch", action="store_true")
    return parser.parse_args()


def torch_dtype(trt_dtype):
    """TensorRT dtype 转为 torch dtype"""
    import tensorrt as trt
    return torch.from_numpy(np.empty((), dtype=np.dtype(trt.nptype(trt_dtype)))).dtype


def load_reference(fixture_dir):
    """加载fixture内保存的PyTorch Stage2参考真值"""
    fixture_file = fixture_dir / "pytorch_outputs.npz"
    with np.load(fixture_file) as archive:
        missing = [f"layer0_{name}" for name in STAGE2_NAMES if f"layer0_{name}" not in archive]
        if missing:
            raise KeyError(f"Fixture lacks Stage 2 reference outputs: {missing}")
        return {name: archive[f"layer0_{name}"].copy() for name in STAGE2_NAMES}


def validate_input(name, value, expected_shape):
    """校验输入numpy数组：shape、dtype必须匹配引擎期望"""
    if tuple(value.shape) != expected_shape:
        raise ValueError(f"{name} shape {value.shape} does not match engine input {expected_shape}")
    if value.dtype != np.float32:
        raise ValueError(f"{name} must be float32, got {value.dtype}")


def run_engine(engine_path, features, pc_hm, device_index):
    """
    反序列化stage2 engine，执行异步推理
    """
    import tensorrt as trt
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; TensorRT engine validation requires the Orin GPU")
    torch.cuda.set_device(device_index)

    logger = trt.Logger(trt.Logger.ERROR)
    runtime = trt.Runtime(logger)

    # 读取二进制，反序列化恢复推理引擎
    engine = runtime.deserialize_cuda_engine(engine_path.read_bytes())
    if engine is None:
        raise RuntimeError(f"Failed to deserialize TensorRT engine: {engine_path}")
    # 创建推理上下文，管理中间显存
    context = engine.create_execution_context()
    if context is None:
        raise RuntimeError("Failed to create TensorRT execution context")

    # stage2有两个输入：features、pc_hm
    input_names = [
        engine.get_tensor_name(index)
        for index in range(engine.num_io_tensors)
        if engine.get_tensor_mode(engine.get_tensor_name(index)) == trt.TensorIOMode.INPUT
    ]
    if input_names != ["features", "pc_hm"]:
        raise ValueError(f"Expected inputs ['features', 'pc_hm'], got {input_names}")

    # 校验两份输入的shape、dtype
    validate_input("features", features, tuple(context.get_tensor_shape("features")))
    validate_input("pc_hm", pc_hm, tuple(context.get_tensor_shape("pc_hm")))

    device = torch.device(f"cuda:{device_index}")
    bindings = {
        "features": torch.from_numpy(features).to(device),
        "pc_hm": torch.from_numpy(pc_hm).to(device),
    }

    output_names = []
    # 遍历IO，为各个输出分配GPU空张量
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

    # 校验输出头集合与stage2定义完全一致
    if output_names != STAGE2_NAMES:
        raise ValueError(f"Unexpected Stage 2 outputs: {output_names}")

    # 将torch cuda张量显存地址绑定给TRT上下文，无内存拷贝
    for name, tensor in bindings.items():
        if not context.set_tensor_address(name, tensor.data_ptr()):
            raise RuntimeError(f"TensorRT rejected binding for {name}")

    # 提交推理任务到CUDA流，异步执行
    if not context.execute_async_v3(torch.cuda.current_stream(device_index).cuda_stream):
        raise RuntimeError("TensorRT inference failed")
    torch.cuda.synchronize(device_index)  # host阻塞等待GPU计算完成

    return {name: bindings[name].detach().cpu().numpy() for name in output_names}


def main():
    """
    工作流：
    1.加载engine反序列化
    2.加载features.npy + pc_hm.npy作为输入跑TensorRT推理
    3.加载fixture的pytorch_outputs.npz拿参考真值
    4.逐输出头做误差统计、生成npz+json报告
    """
    args = parse_args()
    fixture_file = args.fixture_dir / "pytorch_outputs.npz"
    for path in (args.engine, args.features, args.pc_hm, fixture_file):
        if not path.exists():
            raise FileNotFoundError(path)

    actual = run_engine(
        args.engine,
        np.load(args.features),
        np.load(args.pc_hm),
        args.device,
    )
    reference = load_reference(args.fixture_dir)
    output_dir = args.output_dir or args.engine.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "engine": str(args.engine),
        "features": str(args.features),
        "pc_hm": str(args.pc_hm),
        "fixture": str(args.fixture_dir),
        "atol": args.atol,
        "rtol": args.rtol,
        "outputs": {},
    }
    passed = True

    # 逐输出头对比误差
    for name in STAGE2_NAMES:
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
            "matching_elements": int(
                np.count_nonzero(np.isclose(expected, candidate, atol=args.atol, rtol=args.rtol))
            ),
            "total_elements": int(error.size),
            "passed": matches,
        }
        print(
            f"{name:14s} max_abs={error.max():.6g} mean_abs={error.mean():.6g} "
            f"{'PASS' if matches else 'FAIL'}"
        )

    report["passed"] = passed
    np.savez_compressed(output_dir / "stage2_tensorrt_outputs.npz", **actual)
    (output_dir / "stage2_tensorrt_verification.json").write_text(json.dumps(report, indent=2))

    print(f"Saved outputs: {output_dir / 'stage2_tensorrt_outputs.npz'}")
    print(f"Saved report: {output_dir / 'stage2_tensorrt_verification.json'}")
    print(f"Verification: {'PASS' if passed else 'FAIL'}")

    if args.fail_on_mismatch and not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
