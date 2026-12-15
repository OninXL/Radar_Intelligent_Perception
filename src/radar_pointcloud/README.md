# 雷达点云 ZMQ 订阅端（C++）

由于库 `mmWave_AWR2243` 依赖包 `fpga_udp` 和 `cupy`，与 `python 3.11` 绑定，使用系统 ROS2 会产生环境冲突，故采用 ZMQ 通行完成发布与订阅。
对应发布端 `mmWave_AWR2243/zmq/real_time_zmq_pointcloud.py`。
先与发布端握手，再订阅点云流，校验布局、数值、帧号连续性，并输出点数、丢帧数与传输延迟。

## 目录结构

```
radar_pointcloud/
├── CMakeLists.txt
├── include/radar_pointcloud/
│   ├── protocol.hpp      # 协议常量、元数据/点云解码
│   └── subscriber.hpp    # 握手 + 订阅接口
└── src/
    ├── subscriber.cpp    # ZMQ 套接字、握手、接收循环
    └── main.cpp          # 命令行入口
```

## 协议

与 `zmq/test_pointcloud_subscriber.py` 一致，改动时两边同步修改：

- 握手（REQ/REP，5557）：`HELLO` → 64 字节元数据 `<IIddII32s` → `ACK` → `OK`
- 数据（PUB/SUB，5556）：16 字节 header `<IId`（帧号、点数、Unix 时间戳）+ N × 32 字节点数据
- 每点 `x, y, z, range, radial_velocity, azimuth, elevation, quality`，小端 `float32`

## 构建与运行

```bash
# 系统包
sudo apt install libzmq3-dev
sudo apt install cppzmq-dev

# 编译
cmake -S . -B build && cmake --build build -j
./build/pointcloud_subscriber --help
./build/pointcloud_subscriber --host 127.0.0.1 --pub-port 5556 --handshake-port 5557
```

发布端使用 `--no-handshake` 时，本程序也加 `--no-handshake`。

## 接入后续处理

`run_subscriber(opts, stop, on_frame)` 每收到一帧有效点云回调 `on_frame(const Frame&)`，
坐标变换等后续处理在这里接入。延迟按本机系统时钟计算，雷达主机与本机需时间同步。
