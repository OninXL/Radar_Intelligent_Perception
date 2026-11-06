# ChArUco 相机标定

本目录用于采集 ChArUco 标定图片并计算手机相机内参，供后续 CenterFusion 图像预处理、雷达投影与推理使用。

## 设备配置

本次标定对应以下配置。完成标定后，实际运行时必须保持一致：

```text
手机：小米 13
摄像头：后置普通广角摄像头（约 86°）
方向：横屏
RTSP 分辨率：1280 × 720
编码与传输：H.264 / TCP
其他相机参数：保持手机与推流 App 默认设置
```

请不要在标定后切换镜头、数字变焦、自动旋转或推流分辨率。若这些设置发生变化，应重新采集图片并重新标定。若后续使用任何其他摄像头，如 CSI 摄像头，MCU 摄像头甚至是相机摄像头等也都应该重新采集图片并重新标定。

## 标定板

使用 export_charuco.py 生成并打印 ChArUco 标定板：

```text
字典：DICT_6X6_250
方格数：7 × 5
方格边长：20 mm
ArUco 标记边长：14 mm
```

打印时保持 100% 比例，不要缩放图片。

## 采集图片

先启动 mobile_vision，确保 /mobile/camera/image 发布的是小米 13 横屏 1280×720 图像。然后运行：

```bash
source /opt/ros/humble/setup.bash
source install/setup.bash

python3 scripts/calibrate_cam/capture_charuco_images.py
```

每次调整手机与标定板到新视角后按一次回车保存一帧。建议采集 15–20 张，保证标定板在画面中心、四角、不同距离和不同倾角下均有覆盖。

图片默认保存至：

```text
output/calibration/charuco_images/
```

## 计算内参

完成图片采集后执行：

```bash
python3 scripts/calibrate_cam/calibrate_charuco.py
```

结果默认保存至：

```text
output/calibration/charuco_result/
```

其中：

- camera_intrinsics.yaml：相机内参 K、畸变系数 D、图像尺寸与 RMS 重投影误差。
- camera_intrinsics.npz：供 Python/OpenCV 读取的完整结果。
- calib.npy：CenterFusion 使用的 float32 [1,3,4] 矩阵 [K|0]。
- calib_rectified.npy：图像去畸变后使用的 [K_rectified|0] 矩阵。
- calibration_report.txt：每张图片的重投影误差。

calib.npy 必须与输入图像的方向和分辨率一致。若后续将图像旋转、裁剪或缩放，应同步变换内参，或使用该固定配置重新标定。
