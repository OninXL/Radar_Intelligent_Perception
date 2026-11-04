# mobile_vision

ROS 2 C++ 节点，使用 GStreamer 接收局域网内手机推送的 RTSP 视频流，并发布 `sensor_msgs/msg/Image`。默认处理 H.264 流，发布 `bgr8` 编码图像，可直接作为后续 CenterFusion TRT 推理的相机输入。

## 目录

```text
mobile_vision/
├── config/mobile_vision.yaml             # 默认参数
├── include/mobile_vision/                # 节点接口
├── launch/mobile_vision.launch.py        # ROS 2 启动文件
├── src/                                  # C++ 实现
├── CMakeLists.txt
└── package.xml
```

## 依赖

ROS 2 Humble 环境下安装：

```bash
sudo apt install \
  ros-humble-rclcpp ros-humble-sensor-msgs \
  libgstreamer1.0-dev libgstreamer-plugins-base1.0-dev \
  gstreamer1.0-libav gstreamer1.0-plugins-good
```

## 构建与运行

在本仓库根目录执行：

```bash
source /opt/ros/humble/setup.bash
colcon build --packages-select mobile_vision
source install/setup.bash

ros2 launch mobile_vision mobile_vision.launch.py \
  rtsp_url:=rtsp://192.168.1.20:8554/live
```

也可以直接通过节点参数启动：

```bash
ros2 run mobile_vision rtsp_image_receiver --ros-args \
  -p rtsp_url:=rtsp://192.168.1.20:8554/live \
  -p image_topic:=/mobile/camera/image
```

检查图像话题：

```bash
ros2 topic hz /mobile/camera/image
ros2 run rqt_image_view rqt_image_view
```

## 配置说明

在 `config/mobile_vision.yaml` 中配置默认 RTSP 地址、话题名和延迟。`rtsp_transport` 支持 `tcp` 与 `udp`；TCP 更适合 Wi-Fi 下稳定传输。节点在断流、EOS 或 GStreamer 报错后，会等待 `reconnect_interval_ms` 后自动尝试重连。

默认 GStreamer 管线为 H.264：

```text
rtspsrc -> rtph264depay -> h264parse -> avdec_h264 -> videoconvert -> BGR appsink
```

对于 H.265 或 Jetson 硬件解码，可设置 `gstreamer_pipeline` 覆盖默认管线。自定义管线必须以 BGR 格式输出，并包含名为 `video_sink` 的 `appsink`，例如：

```text
rtspsrc location="rtsp://192.168.1.20:8554/live" protocols=tcp latency=100 ! rtph265depay ! h265parse ! nvv4l2decoder ! nvvidconv ! video/x-raw,format=BGRx ! videoconvert ! video/x-raw,format=BGR ! appsink name=video_sink max-buffers=1 drop=true sync=false
```
