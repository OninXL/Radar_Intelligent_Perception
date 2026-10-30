"""
读取 PyTorch 或 TensorRT 的 stage1 网络输出(.npz)、`pc_dep`雷达投影图(.npy)、`calib`标定矩阵(.npy)
用原始 PyTorch 实现的`getPcFrustumHeatmap`复现`pc_hm`，与 fixture 中完整模型 Hook 的真值`layer0_pc_hm_full`做逐元素比对
用于确认`getPcFrustumHeatmap`本身逻辑正确性

使用示例:
    python scripts/verify/verify_frustum_association.py \
        --fixture-dir <fixture 目录> \
        --stage1-outputs <stage1_tensorrt_outputs.npz 路径> \
        --output-dir <Frustum 输出 pc_hm_reconstructed.npy 及对比结果导出目录>
"""

import argparse
import json
import sys
from pathlib import Path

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

from config import config, updateConfig
from utils.pointcloud import getPcFrustumHeatmap

# frustum函数需要用到的stage1输出头子集
FRUSTUM_STAGE1_NAMES = ["heatmap", "widthHeight", "depth", "dimension", "rotation"]


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="Rebuild and verify CenterFusion's dynamic frustum pc_hm from a fixture"
    )
    parser.add_argument(
        "--cfg", default=str(CENTERFUSION_ROOT / "configs" / "centerfusion_debug.yaml")
    )
    parser.add_argument("--fixture-dir", required=True)
    parser.add_argument("--stage1-outputs", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--atol", type=float, default=1e-6)
    return parser.parse_args()


def select_device(request):
    """选择运算设备 auto/cuda/cpu"""
    if request == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda was requested but CUDA is unavailable")
        return torch.device("cuda")
    if request == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def max_abs_error(expected, actual):
    """计算两组数组之间最大绝对误差"""
    return float(np.max(np.abs(expected - actual)))


def main():
    """主工作流程：
    1. 读取fixture npz文件，提取stage1输出、pc_dep、calib
    2. 获取完整模型 hook 捕获得到的pc_hm_full
    3. 独立调用frustum视锥关联函数，复现pc_hm
    4. 逐通道计算误差并输出验证结果
    """
    args = parse_args()
    fixture_dir = input_path(args.fixture_dir)
    fixture_file = fixture_dir / "pytorch_outputs.npz"
    if not fixture_file.is_file():
        raise FileNotFoundError(f"Fixture outputs not found: {fixture_file}")

    from types import SimpleNamespace

    updateConfig(config, SimpleNamespace(cfg=str(input_path(args.cfg)), opts=[]))
    configure_centerfusion_paths(config)
    device = select_device(args.device)

    with np.load(fixture_file) as archive:
        missing = [
            f"layer0_{name}"
            for name in ["pc_hm_full"]
            if f"layer0_{name}" not in archive
        ]
        if missing:
            raise KeyError(f"Fixture lacks required frustum tensors: {missing}")
        expected = archive["layer0_pc_hm_full"].copy()

    stage1_file = input_path(args.stage1_outputs) if args.stage1_outputs else fixture_file
    with np.load(stage1_file) as archive:
        key_prefix = "" if args.stage1_outputs else "layer0_"
        missing = [
            f"{key_prefix}{name}"
            for name in FRUSTUM_STAGE1_NAMES
            if f"{key_prefix}{name}" not in archive
        ]
        if missing:
            raise KeyError(f"Stage 1 outputs lack required frustum tensors: {missing}")
        stage1 = {
            name: torch.from_numpy(archive[f"{key_prefix}{name}"]).float().to(device)
            for name in FRUSTUM_STAGE1_NAMES
        }

    pc_dep = torch.from_numpy(np.load(fixture_dir / "pc_dep.npy")).float().to(device)
    calib = torch.from_numpy(np.load(fixture_dir / "calib.npy")).float().to(device)

    with torch.no_grad():
        reconstructed = getPcFrustumHeatmap(stage1, pc_dep, calib, config)
    actual = reconstructed.detach().cpu().numpy()

    channel_errors = [max_abs_error(expected[:, channel], actual[:, channel]) for channel in range(expected.shape[1])]
    abs_error = np.abs(expected - actual)
    result = {
        "fixture": str(fixture_dir),
        "stage1_outputs": str(stage1_file),
        "device": str(device),
        "shape": list(actual.shape),
        "atol": args.atol,
        "max_abs_error": float(abs_error.max()),
        "mean_abs_error": float(abs_error.mean()),
        "channel_max_abs_error": {
            "depth": channel_errors[0],
            "vx": channel_errors[1],
            "vz": channel_errors[2],
        },
        "expected_nonzero": int(np.count_nonzero(expected)),
        "actual_nonzero": int(np.count_nonzero(actual)),
        "elements_exceeding_atol": int(np.count_nonzero(abs_error > args.atol)),
        "passed": bool(np.allclose(expected, actual, atol=args.atol, rtol=0.0)),
    }

    output_dir = output_path(args.output_dir or OUTPUT_ROOT / "frustum" / fixture_dir.name)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "pc_hm_reconstructed.npy", actual)
    (output_dir / "verification.json").write_text(json.dumps(result, indent=2))

    print(f"Reconstructed pc_hm: {output_dir / 'pc_hm_reconstructed.npy'}")
    print(f"Frustum max_abs_error={result['max_abs_error']:.6g}")
    print(f"Elements exceeding atol: {result['elements_exceeding_atol']}")
    print(f"Verification: {'PASS' if result['passed'] else 'FAIL'}")
    if not result["passed"]:
        raise SystemExit(f"Frustum verification failed. See {output_dir / 'verification.json'}")


if __name__ == "__main__":
    main()
