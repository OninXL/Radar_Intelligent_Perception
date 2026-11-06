#!/usr/bin/env python3
"""
开启接收手机 RTSP 推流的 ROS2 节点后，运行此脚本可手动采集 ROS2 图像话题中的 ChArUco 标定图片
启动后，将手机调整到新的视角，每按一次回车，脚本保存当前最新一帧，输入 q 并回车可提前结束采集

注意：
    1. 手机推流分辨率必须固定，否则采集的图片分辨率不一致会导致标定失败
    2. 采集时让标定板覆盖画面中央、四角，保持不同距离和倾斜角度
    3. 照片应保证 ChArUco 标定图片清晰完整，无逆光、标定板翘边、遮挡等情况
"""

from __future__ import annotations

from pathlib import Path
import re
import threading
from typing import Optional

import cv2
from cv_bridge import CvBridge, CvBridgeError
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image


class CharucoImageCapture(Node):
    """订阅图像话题并保存用户确认后的最新帧。"""

    def __init__(self) -> None:
        super().__init__("capture_charuco_images")

        self.declare_parameter("image_topic", "/mobile/camera/image")
        self.declare_parameter("output_dir", "output/calibration/charuco_images")
        self.declare_parameter("image_prefix", "charuco")
        self.declare_parameter("target_count", 20)

        self.image_topic = self.get_parameter("image_topic").value
        self.output_dir = Path(self.get_parameter("output_dir").value).expanduser()
        self.image_prefix = self.get_parameter("image_prefix").value
        self.target_count = int(self.get_parameter("target_count").value)
        if self.target_count < 1:
            raise ValueError("target_count 必须大于 0")

        self.bridge = CvBridge()
        self._latest_image: Optional[object] = None
        self._latest_lock = threading.Lock()
        self._image_received = threading.Event()
        self._expected_size: Optional[tuple[int, int]] = None
        self._next_index = self._find_next_index()

        self.subscription = self.create_subscription(
            Image,
            self.image_topic,
            self._image_callback,
            qos_profile_sensor_data,
        )

    def _find_next_index(self) -> int:
        """寻找下一个未使用的序号，避免覆盖已有标定图片。"""
        if not self.output_dir.exists():
            return 1

        pattern = re.compile(rf"^{re.escape(self.image_prefix)}_(\d+)\.png$")
        indices = []
        for image_path in self.output_dir.glob(f"{self.image_prefix}_*.png"):
            match = pattern.match(image_path.name)
            if match:
                indices.append(int(match.group(1)))
        return max(indices, default=0) + 1

    def _image_callback(self, message: Image) -> None:
        """只缓存最新帧；保存动作始终由终端回车触发。"""
        try:
            image = self.bridge.imgmsg_to_cv2(message, desired_encoding="bgr8")
        except CvBridgeError as error:
            self.get_logger().error(f"ROS 图像转换失败: {error}")
            return

        with self._latest_lock:
            # copy() 避免回调返回后底层图像缓冲区被复用。
            self._latest_image = image.copy()
        self._image_received.set()

    def wait_for_first_image(self) -> bool:
        """等待话题的第一帧，用于确认节点连接和图像尺寸。"""
        self.get_logger().info(f"等待图像话题: {self.image_topic}")
        while rclpy.ok() and not self._image_received.wait(timeout=0.5):
            pass
        return self._image_received.is_set()

    def save_latest_image(self) -> Optional[Path]:
        """保存当前最新帧；若分辨率变化则拒绝保存，以保证内参标定一致。"""
        with self._latest_lock:
            if self._latest_image is None:
                return None
            image = self._latest_image.copy()

        image_size = (image.shape[1], image.shape[0])
        if self._expected_size is None:
            self._expected_size = image_size
        elif image_size != self._expected_size:
            self.get_logger().error(
                "图像分辨率发生变化：当前 %dx%d，首张 %dx%d。"
                "请固定手机推流分辨率后重新采集。"
                % (*image_size, *self._expected_size)
            )
            return None

        self.output_dir.mkdir(parents=True, exist_ok=True)
        output_path = self.output_dir / f"{self.image_prefix}_{self._next_index:03d}.png"
        if not cv2.imwrite(str(output_path), image):
            self.get_logger().error(f"图像保存失败: {output_path}")
            return None

        self._next_index += 1
        return output_path


def main() -> None:
    rclpy.init()
    node = CharucoImageCapture()
    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()

    saved_count = 0
    try:
        if not node.wait_for_first_image():
            return

        print("\n已收到图像。移动手机到新的 ChArUco 视角后按回车保存。")
        print(f"目标数量：{node.target_count} 张；输入 q 并回车可提前结束。")

        while rclpy.ok() and saved_count < node.target_count:
            command = input(f"[{saved_count}/{node.target_count}] 回车保存，q 退出: ").strip().lower()
            if command in {"q", "quit", "exit"}:
                break

            saved_path = node.save_latest_image()
            if saved_path is None:
                print("未保存图片，请确认图像话题正在持续发布且分辨率未变化。")
                continue

            saved_count += 1
            print(f"已保存 {saved_count}/{node.target_count}: {saved_path}")

        print(f"采集完成，共保存 {saved_count} 张图片。")
    except (EOFError, KeyboardInterrupt):
        print("\n采集已停止。")
    finally:
        node.destroy_node()
        rclpy.shutdown()
        spin_thread.join(timeout=1.0)


if __name__ == "__main__":
    main()
