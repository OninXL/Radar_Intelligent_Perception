import argparse
import csv
import json
import math
import pathlib
import platform
import re
import statistics
import subprocess
import sys
import time


ROOT = pathlib.Path(__file__).resolve().parents[2]


def percentile(values, fraction):
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - position) + ordered[upper] * (position - lower)


def read_power_samples(path):
    samples = []
    for line in path.read_text(errors="replace").splitlines():
        match = re.search(r"\bVDD_IN\s+(\d+)mW", line)
        if match:
            samples.append(int(match.group(1)) / 1000.0)
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=pathlib.Path,
                        default=ROOT / "output/server/batch_fixtures/mini_val_model_last")
    parser.add_argument("--engines", type=pathlib.Path,
                        default=ROOT / "output/orin/tensorrt/mini_val_CAM_FRONT_187")
    parser.add_argument("--plugin", type=pathlib.Path,
                        default=ROOT / "build/centerfusion_trt_runtime/libcenterfusion_dcn_plugin.so")
    parser.add_argument("--binary", type=pathlib.Path,
                        default=ROOT / "build/centerfusion_trt_runtime/centerfusion_native_batch_pipeline")
    parser.add_argument("--output", type=pathlib.Path,
                        default=ROOT / "output/orin/performance/mini_val_model_last")
    parser.add_argument("--max-samples", type=int, default=0,
                        help="最多处理多少个 nuScenes sample，0 表示所有 fixture")
    parser.add_argument("--warmup", type=int, default=10,
                        help="从延迟统计中排除前 N 路输入，默认 10")
    args = parser.parse_args()

    for path in (args.fixtures, args.plugin, args.binary,
                 args.engines / "backbone.fp32.engine",
                 args.engines / "stage1.fp32.engine",
                 args.engines / "stage2.fp32.engine"):
        if not path.exists():
            parser.error(f"所需文件不存在: {path}")
    args.output.mkdir(parents=True, exist_ok=True)
    power_log = args.output / "tegrastats.log"
    power_file = power_log.open("w")
    telemetry = subprocess.Popen(["tegrastats", "--interval", "1000"],
                                 stdout=power_file, stderr=subprocess.STDOUT,
                                 text=True)
    command = [str(args.binary), str(args.engines / "backbone.fp32.engine"),
               str(args.engines / "stage1.fp32.engine"), str(args.engines / "stage2.fp32.engine"),
               str(args.fixtures), str(args.output / "native_outputs"), str(args.plugin)]
    if args.max_samples:
        command.extend(["--max-samples", str(args.max_samples)])
    started = time.perf_counter()
    try:
        run = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
    finally:
        telemetry.terminate()
        try:
            telemetry.wait(timeout=5)
        except subprocess.TimeoutExpired:
            telemetry.kill()
            telemetry.wait()
        power_file.close()
    elapsed_s = time.perf_counter() - started
    (args.output / "benchmark_stdout.log").write_text(run.stdout)
    (args.output / "benchmark_stderr.log").write_text(run.stderr)
    if run.returncode:
        print(run.stderr, file=sys.stderr)
        return run.returncode

    timing_path = args.output / "native_outputs/inference_timings.csv"
    with timing_path.open(newline="") as source:
        timings = list(csv.DictReader(source))
    if args.warmup < 0 or args.warmup >= len(timings):
        raise RuntimeError("预热帧数必须大于等于 0 且小于成功推理数")
    latency_ms = [float(row["inference_ms"]) for row in timings[args.warmup:]]
    if not latency_ms:
        raise RuntimeError("批量运行没有生成推理耗时记录")
    summary_path = args.output / "native_outputs/batch_run_summary.json"
    batch = json.loads(summary_path.read_text())
    powers_w = read_power_samples(power_log)
    mean_ms = statistics.mean(latency_ms)
    camera_fps = 1000.0 / mean_ms
    summary = {
        "device": platform.platform(),
        "engine_directory": str(args.engines.resolve()),
        "precision": "FP32",
        "input_shape": [1, 3, 448, 800],
        "batch_size": 1,
        "fixture_count": len(timings),
        "latency_sample_count": len(latency_ms),
        "warmup_fixture_count_excluded_from_latency": args.warmup,
        "completed_count": batch["completed_count"],
        "failed_count": batch["failed_count"],
        "latency_ms": {
            "mean": mean_ms,
            "median": statistics.median(latency_ms),
            "p95": percentile(latency_ms, 0.95),
            "min": min(latency_ms),
            "max": max(latency_ms),
        },
        "throughput": {
            "camera_images_per_second": camera_fps,
            "six_camera_samples_per_second_equivalent": camera_fps / 6.0,
            "whole_run_wall_seconds_including_io": elapsed_s,
            "whole_run_camera_images_per_second_including_io": len(latency_ms) / elapsed_s,
        },
        "power_w": {
            "source": "tegrastats VDD_IN",
            "sample_interval_ms": 1000,
            "sample_count": len(powers_w),
            "mean": statistics.mean(powers_w) if powers_w else None,
            "max": max(powers_w) if powers_w else None,
            "energy_j_per_camera_image_estimate": (
                statistics.mean(powers_w) * elapsed_s / len(timings) if powers_w else None
            ),
        },
        "timing_scope": "NativePipeline::Run, including TensorRT H2D/D2H and CPU Frustum/decode, excluding fixture load and output file writes",
    }
    (args.output / "benchmark_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
