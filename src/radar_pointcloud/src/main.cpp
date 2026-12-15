#include <atomic>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "radar_pointcloud/subscriber.hpp"

namespace {
std::atomic<bool> g_stop{false};
void on_signal(int) { g_stop = true; }

void usage(const char* prog) {
  std::printf(
      "用法: %s [选项]\n"
      "  --host <addr>            发布端地址 (127.0.0.1)\n"
      "  --pub-port <n>           点云 PUB 端口 (5556)\n"
      "  --handshake-port <n>     握手 REP 端口 (5557)\n"
      "  --no-handshake           跳过握手\n"
      "  --frame-id <id>          跳过握手时使用的坐标系 (radar_link)\n"
      "  --expected-frame-id <id> 坐标系校验，空串表示不校验 (radar_link)\n"
      "  --max-age-ms <ms>        时间戳偏差告警阈值，0 关闭 (500)\n"
      "  --log-interval <s>       统计日志间隔 (5.0)\n",
      prog);
}
}  // namespace

int main(int argc, char** argv) {
  radar_pointcloud::Options o;
  for (int i = 1; i < argc; ++i) {
    const char* a = argv[i];
    const bool has_val = i + 1 < argc;
    if (!std::strcmp(a, "--no-handshake")) o.use_handshake = false;
    else if (!std::strcmp(a, "--host") && has_val) o.host = argv[++i];
    else if (!std::strcmp(a, "--pub-port") && has_val) o.pub_port = std::atoi(argv[++i]);
    else if (!std::strcmp(a, "--handshake-port") && has_val) o.handshake_port = std::atoi(argv[++i]);
    else if (!std::strcmp(a, "--frame-id") && has_val) o.frame_id = argv[++i];
    else if (!std::strcmp(a, "--expected-frame-id") && has_val) o.expected_frame_id = argv[++i];
    else if (!std::strcmp(a, "--max-age-ms") && has_val) o.max_age_ms = std::atof(argv[++i]);
    else if (!std::strcmp(a, "--log-interval") && has_val) o.log_interval_s = std::atof(argv[++i]);
    else { usage(argv[0]); return std::strcmp(a, "-h") && std::strcmp(a, "--help") ? 2 : 0; }
  }

  std::signal(SIGINT, on_signal);
  std::signal(SIGTERM, on_signal);
  return radar_pointcloud::run_subscriber(o, g_stop);
}
