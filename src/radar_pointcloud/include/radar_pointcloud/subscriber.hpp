#pragma once

#include <atomic>
#include <functional>
#include <string>

#include "radar_pointcloud/protocol.hpp"

namespace radar_pointcloud {

struct Options {
  std::string host = "127.0.0.1";
  int pub_port = 5556;
  int handshake_port = 5557;
  bool use_handshake = true;
  std::string frame_id = "radar_link";           // 跳过握手时使用
  std::string expected_frame_id = "radar_link";  // 留空则不校验
  double max_age_ms = 500.0;                     // 时间戳偏差告警阈值，0 关闭
  double log_interval_s = 5.0;
};

// 阻塞运行：握手 -> 订阅 -> 接收，直到 stop 被置位，返回 0 正常，非 0 出错
// on_frame 可选，每收到一帧有效点云调用一次
int run_subscriber(const Options& opts, const std::atomic<bool>& stop,
                   const std::function<void(const Frame&)>& on_frame = nullptr);

}  // namespace radar_pointcloud
