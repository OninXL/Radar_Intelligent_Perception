#!/usr/bin/env python3
"""
使用 ChArUco 标定图片计算相机内参、畸变系数与对应 calib.npy
标定板参数默认匹配 scripts/calibrate_cam/export_charuco.py：
DICT_6X6_250、7 x 5 方格、20 mm 方格边长、14 mm ArUco 标记边长
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="使用 ChArUco 图片进行相机内参标定")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("output/calibration/charuco_images"),
        help="采集到的 PNG/JPG 图片目录",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output/calibration/charuco_result"),
        help="标定结果输出目录",
    )
    parser.add_argument("--squares-x", type=int, default=7, help="标定板横向方格数")
    parser.add_argument("--squares-y", type=int, default=5, help="标定板纵向方格数")
    parser.add_argument("--square-length-mm", type=float, default=20.0, help="方格边长（mm）")
    parser.add_argument("--marker-length-mm", type=float, default=14.0, help="ArUco 标记边长（mm）")
    parser.add_argument(
        "--min-charuco-corners",
        type=int,
        default=12,
        help="一张图片至少检测到的 ChArUco 角点数量",
    )
    parser.add_argument(
        "--rectify-alpha",
        type=float,
        default=0.0,
        help="用于生成校正内参 K_rectified 的 OpenCV alpha 参数（0 至 1）",
    )
    return parser.parse_args()


def image_paths(directory: Path) -> Iterable[Path]:
    """返回目录下所有 PNG/JPG/BMP 图片路径，忽略大小写"""
    extensions = ("*.png", "*.jpg", "*.jpeg", "*.bmp")
    paths = []
    for extension in extensions:
        paths.extend(directory.glob(extension))
        paths.extend(directory.glob(extension.upper()))
    return sorted(set(paths))


def save_yaml(
    output_path: Path,
    camera_matrix: np.ndarray,
    distortion: np.ndarray,
    rectified_camera_matrix: np.ndarray,
    image_size: tuple[int, int],
    rms_error: float,
    used_images: list[Path],
    rejected_images: list[str],
) -> None:
    """用 OpenCV YAML 格式保存标定数据，方便 C++ 或 Python 读取"""
    storage = cv2.FileStorage(str(output_path), cv2.FILE_STORAGE_WRITE)
    if not storage.isOpened():
        raise RuntimeError(f"无法写入标定文件: {output_path}")

    storage.write("image_width", image_size[0])
    storage.write("image_height", image_size[1])
    storage.write("rms_reprojection_error_px", float(rms_error))
    storage.write("camera_matrix", camera_matrix)
    storage.write("distortion_coefficients", distortion)
    storage.write("camera_matrix_rectified", rectified_camera_matrix)
    storage.write("used_image_count", len(used_images))
    storage.write("rejected_image_count", len(rejected_images))
    storage.release()


def main() -> None:
    args = parse_args()
    if not 0.0 <= args.rectify_alpha <= 1.0:
        raise ValueError("--rectify-alpha 必须位于 0 到 1 之间")
    if args.square_length_mm <= 0.0 or args.marker_length_mm <= 0.0:
        raise ValueError("标定板实际边长必须大于 0")

    paths = list(image_paths(args.input_dir))
    if not paths:
        raise FileNotFoundError(f"未在目录中找到标定图片: {args.input_dir}")

    # ChArUco 标定板与检测器
    aruco = cv2.aruco
    dictionary = aruco.getPredefinedDictionary(aruco.DICT_6X6_250)
    board = aruco.CharucoBoard(
        (args.squares_x, args.squares_y),
        args.square_length_mm,
        args.marker_length_mm,
        dictionary,
    )
    detector_parameters = aruco.DetectorParameters()
    detector_parameters.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
    detector = aruco.ArucoDetector(dictionary, detector_parameters)

    all_charuco_corners = []
    all_charuco_ids = []
    used_images: list[Path] = []
    rejected_images: list[str] = []
    image_size: tuple[int, int] | None = None

    # 遍历所有图片，检测 ChArUco 角点
    for path in paths:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            rejected_images.append(f"{path.name}: 无法读取")
            continue

        # 检查分辨率是否一致
        current_size = (image.shape[1], image.shape[0])
        if image_size is None:
            image_size = current_size
        elif current_size != image_size:
            rejected_images.append(
                f"{path.name}: 分辨率 {current_size[0]}x{current_size[1]} 与首张 {image_size[0]}x{image_size[1]} 不一致"
            )
            continue

        # 检测 ArUco 标记
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        marker_corners, marker_ids, _ = detector.detectMarkers(gray)
        if marker_ids is None or len(marker_ids) == 0:
            rejected_images.append(f"{path.name}: 未检测到 ArUco 标记")
            continue

        # 插值 ChArUco 角点
        corner_count, charuco_corners, charuco_ids = aruco.interpolateCornersCharuco(
            marker_corners,
            marker_ids,
            gray,
            board,
        )
        if (
            charuco_corners is None
            or charuco_ids is None
            or int(corner_count) < args.min_charuco_corners
        ):
            detected = 0 if charuco_ids is None else len(charuco_ids)
            rejected_images.append(
                f"{path.name}: ChArUco 角点不足（{detected} < {args.min_charuco_corners}）"
            )
            continue

        all_charuco_corners.append(charuco_corners)
        all_charuco_ids.append(charuco_ids)
        used_images.append(path)
        print(f"接受: {path.name}，ChArUco 角点数 = {len(charuco_ids)}")

    if image_size is None:
        raise RuntimeError("没有读取到有效图像")
    if len(used_images) < 8:
        message = "\n".join(rejected_images) or "无"
        raise RuntimeError(
            f"有效标定图片仅 {len(used_images)} 张，至少需要 8 张。拒绝原因：\n{message}"
        )

    # 使用所有有效图片进行相机标定
    (
        rms_error,
        camera_matrix,
        distortion,
        _rvecs,
        _tvecs,
        _std_intrinsics,
        _std_extrinsics,
        per_view_errors,
    ) = aruco.calibrateCameraCharucoExtended(
        all_charuco_corners,
        all_charuco_ids,
        board,
        image_size,
        None,
        None,
    )

    # 计算校正内参 K_rectified 与 ROI
    rectified_camera_matrix, rectified_roi = cv2.getOptimalNewCameraMatrix(
        camera_matrix,
        distortion,
        image_size,
        args.rectify_alpha,
        image_size,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    projection_raw = np.zeros((1, 3, 4), dtype=np.float32)
    projection_raw[0, :, :3] = camera_matrix.astype(np.float32)
    projection_rectified = np.zeros((1, 3, 4), dtype=np.float32)
    projection_rectified[0, :, :3] = rectified_camera_matrix.astype(np.float32)

    # CenterFusion 当前运行时要求 calib.npy 形状严格为 [1, 3, 4]
    np.save(args.output_dir / "calib.npy", projection_raw)
    np.save(args.output_dir / "calib_rectified.npy", projection_rectified)
    np.savez(
        args.output_dir / "camera_intrinsics.npz",
        K=camera_matrix,
        D=distortion,
        K_rectified=rectified_camera_matrix,
        image_size=np.array(image_size, dtype=np.int32),
        rms_reprojection_error_px=np.float64(rms_error),
        per_view_errors=per_view_errors,
        rectified_roi=np.array(rectified_roi, dtype=np.int32),
    )
    save_yaml(
        args.output_dir / "camera_intrinsics.yaml",
        camera_matrix,
        distortion,
        rectified_camera_matrix,
        image_size,
        float(rms_error),
        used_images,
        rejected_images,
    )

    report_lines = [
        f"image_size: {image_size[0]}x{image_size[1]}",
        f"used_images: {len(used_images)}",
        f"rejected_images: {len(rejected_images)}",
        f"rms_reprojection_error_px: {float(rms_error):.6f}",
        "",
        "per_view_error_px:",
    ]
    for path, error in zip(used_images, per_view_errors.reshape(-1)):
        report_lines.append(f"  {path.name}: {float(error):.6f}")
    if rejected_images:
        report_lines.extend(["", "rejected_images:"])
        report_lines.extend(f"  {line}" for line in rejected_images)
    (args.output_dir / "calibration_report.txt").write_text(
        "\n".join(report_lines) + "\n",
        encoding="utf-8",
    )

    print("\n标定完成")
    print(f"有效图片: {len(used_images)} / {len(paths)}")
    print(f"图像分辨率: {image_size[0]}x{image_size[1]}")
    print(f"RMS 重投影误差: {float(rms_error):.4f} px")
    print("K =")
    print(camera_matrix)
    print("D =")
    print(distortion.reshape(-1))
    print(f"结果目录: {args.output_dir}")
    print("calib.npy 为原始图像 K 对应的 [1,3,4] [K|0] 矩阵。")
    print("若后续先对图像去畸变，应改用 calib_rectified.npy，并使用相同 K_rectified 输出图像。")


if __name__ == "__main__":
    main()
