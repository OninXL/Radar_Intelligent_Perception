#include "radar_pointcloud/subscriber.hpp"

#include <zmq.h>

#include <cerrno>
#include <chrono>
#include <cstdio>
#include <memory>
#include <vector>

namespace radar_pointcloud {

namespace {

constexpr int kHandshakeTimeoutMs = 2000;
constexpr int kPollTimeoutMs = 200;
constexpr int kNoDataWarnMs = 2000;

struct SocketCloser {
  void operator()(void* s) const {
    if (s) {
      int linger = 0;
      zmq_setsockopt(s, ZMQ_LINGER, &linger, sizeof(linger));
      zmq_close(s);
    }
  }
};
using Socket = std::unique_ptr<void, SocketCloser>;

struct ContextCloser {
  void operator()(void* c) const { if (c) zmq_ctx_term(c); }
};
using Context = std::unique_ptr<void, ContextCloser>;

void set_int(void* s, int opt, int v) { zmq_setsockopt(s, opt, &v, sizeof(v)); }

// 1 收到，0 超时，-1 出错
int recv_blob(void* s, std::vector<std::uint8_t>& out) {
  zmq_msg_t msg;
  zmq_msg_init(&msg);
  if (zmq_msg_recv(&msg, s, 0) < 0) {
    const int err = zmq_errno();
    zmq_msg_close(&msg);
    return err == EAGAIN ? 0 : -1;
  }
  const auto* d = static_cast<const std::uint8_t*>(zmq_msg_data(&msg));
  out.assign(d, d + zmq_msg_size(&msg));
  zmq_msg_close(&msg);
  return 1;
}

using Clock = std::chrono::steady_clock;

// 简单限频：同一类告警 5 秒内最多一次
struct Throttle {
  Clock::time_point last{};
  bool ready() {
    const auto now = Clock::now();
    if (last.time_since_epoch().count() != 0 && now - last < std::chrono::seconds(5)) return false;
    last = now;
    return true;
  }
};

// 握手：HELLO -> 元数据 -> ACK -> OK。发布端未启动时持续重试。
// 返回 1 成功，0 被中断，-1 协议不匹配
int handshake(void* ctx, const Options& o, const std::atomic<bool>& stop, Metadata& meta) {
  const std::string endpoint = "tcp://" + o.host + ":" + std::to_string(o.handshake_port);
  std::vector<std::uint8_t> blob;
  Throttle wait_log;
  while (!stop) {
    Socket req(zmq_socket(ctx, ZMQ_REQ));
    if (!req) return -1;
    set_int(req.get(), ZMQ_RCVTIMEO, kHandshakeTimeoutMs);
    set_int(req.get(), ZMQ_SNDTIMEO, kHandshakeTimeoutMs);
    set_int(req.get(), ZMQ_LINGER, 0);
    if (zmq_connect(req.get(), endpoint.c_str()) != 0) {
      std::fprintf(stderr, "连接 %s 失败: %s\n", endpoint.c_str(), zmq_strerror(zmq_errno()));
      return -1;
    }
    if (zmq_send(req.get(), "HELLO", 5, 0) < 0 || recv_blob(req.get(), blob) != 1) {
      if (wait_log.ready()) std::fprintf(stderr, "等待发布端握手 %s ...\n", endpoint.c_str());
      continue;
    }
    std::string err;
    if (!parse_metadata(blob, meta, err)) {
      std::fprintf(stderr, "握手失败: %s\n", err.c_str());
      return -1;
    }
    if (zmq_send(req.get(), "ACK", 3, 0) < 0 || recv_blob(req.get(), blob) != 1 ||
        blob.size() != 2 || blob[0] != 'O' || blob[1] != 'K') {
      std::fprintf(stderr, "握手确认失败，重试\n");
      continue;
    }
    return 1;
  }
  return 0;
}

}  // namespace

int run_subscriber(const Options& o, const std::atomic<bool>& stop,
                   const std::function<void(const Frame&)>& on_frame) {
  Context ctx(zmq_ctx_new());
  if (!ctx) {
    std::fprintf(stderr, "创建 ZMQ 上下文失败\n");
    return 1;
  }

  std::string frame_id = o.frame_id;
  if (o.use_handshake) {
    Metadata meta;
    const int r = handshake(ctx.get(), o, stop, meta);
    if (r == 0) return 0;
    if (r < 0) return 1;
    frame_id = meta.frame_id;
    std::printf("握手成功: 坐标系 %s，距离分辨率 %.4f m，速度分辨率 %.4f m/s\n",
                frame_id.c_str(), meta.range_res, meta.velocity_res);
  }
  if (!o.expected_frame_id.empty() && frame_id != o.expected_frame_id) {
    std::fprintf(stderr, "坐标系 %s 与期望的 %s 不一致\n", frame_id.c_str(), o.expected_frame_id.c_str());
    return 1;
  }

  Socket sub(zmq_socket(ctx.get(), ZMQ_SUB));
  if (!sub) return 1;
  zmq_setsockopt(sub.get(), ZMQ_SUBSCRIBE, "", 0);
  set_int(sub.get(), ZMQ_RCVHWM, 32);
  set_int(sub.get(), ZMQ_RCVTIMEO, kPollTimeoutMs);
  set_int(sub.get(), ZMQ_LINGER, 0);
  const std::string endpoint = "tcp://" + o.host + ":" + std::to_string(o.pub_port);
  if (zmq_connect(sub.get(), endpoint.c_str()) != 0) {
    std::fprintf(stderr, "连接 %s 失败: %s\n", endpoint.c_str(), zmq_strerror(zmq_errno()));
    return 1;
  }
  std::printf("开始接收点云 %s，Ctrl+C 退出\n", endpoint.c_str());

  std::uint64_t received = 0, rejected = 0, lost = 0;
  bool has_last = false;
  std::uint32_t last_number = 0;
  auto last_report = Clock::now();
  auto last_data = Clock::now();
  Throttle idle_log, bad_log, age_log;
  std::vector<std::uint8_t> blob;
  Frame frame;

  while (!stop) {
    const int st = recv_blob(sub.get(), blob);
    if (st < 0) {
      std::fprintf(stderr, "接收失败: %s\n", zmq_strerror(zmq_errno()));
      return 1;
    }
    if (st == 0) {
      const auto idle = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - last_data).count();
      if (idle >= kNoDataWarnMs && idle_log.ready())
        std::fprintf(stderr, "%d ms 内无数据，检查发布端是否在运行\n", kNoDataWarnMs);
      continue;
    }
    last_data = Clock::now();

    std::string err;
    if (!parse_frame(blob, frame, err)) {
      ++rejected;
      if (bad_log.ready()) std::fprintf(stderr, "拒收点云: %s\n", err.c_str());
      continue;
    }
    ++received;
    if (has_last && frame.frame_number != last_number + 1)
      lost += static_cast<std::uint32_t>(frame.frame_number - last_number - 1);
    has_last = true;
    last_number = frame.frame_number;

    // 发布端写入的是 Unix 时间，与本机系统时钟比较
    const double now_s = std::chrono::duration<double>(
        std::chrono::system_clock::now().time_since_epoch()).count();
    const double age_ms = (now_s - frame.send_ts) * 1000.0;
    if (o.max_age_ms > 0.0 && (age_ms < -o.max_age_ms || age_ms > o.max_age_ms) && age_log.ready())
      std::fprintf(stderr, "点云时间戳偏差 %.1f ms\n", age_ms);

    if (on_frame) on_frame(frame);

    const double elapsed = std::chrono::duration<double>(Clock::now() - last_report).count();
    if (elapsed >= o.log_interval_s) {
      std::printf("接收频率 %.1f Hz，帧号 %u，点数 %zu，传输延迟 %.1f ms，丢帧 %lu，拒收 %lu\n",
                  received / elapsed, frame.frame_number, frame.point_count(), age_ms,
                  static_cast<unsigned long>(lost), static_cast<unsigned long>(rejected));
      received = rejected = lost = 0;
      last_report = Clock::now();
    }
  }
  return 0;
}

}  // namespace radar_pointcloud
