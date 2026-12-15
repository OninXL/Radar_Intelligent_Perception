#pragma once
// 点云协议定义与解码，须与发布端 zmq/real_time_zmq_pointcloud.py 保持一致。
//   握手（REP）  <IIddII32s  共 64 字节
//   数据（PUB）  <IId 共 16 字节 header + N x 32 字节点数据

#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "协议为小端序，仅支持小端主机");

namespace radar_pointcloud {

constexpr std::uint32_t kMagic = 0x43504452;  // b"RDPC" 按小端读取
constexpr std::uint32_t kVersion = 1;
constexpr std::uint32_t kPointStep = 32;
constexpr std::uint32_t kValuesPerPoint = 8;  // x y z range velocity azimuth elevation quality
constexpr std::size_t kMetadataSize = 64;
constexpr std::size_t kHeaderSize = 16;

struct Metadata {
  double range_res = 0.0;
  double velocity_res = 0.0;
  std::string frame_id;
};

struct Frame {
  std::uint32_t frame_number = 0;
  double send_ts = 0.0;         // 发布端 Unix 时间（秒）
  std::vector<float> values;    // 每点 8 个 float
  std::size_t point_count() const { return values.size() / kValuesPerPoint; }
};

namespace detail {
template <typename T>
T read_at(const std::vector<std::uint8_t>& blob, std::size_t offset) {
  T value;
  std::memcpy(&value, blob.data() + offset, sizeof(T));
  return value;
}
}  // namespace detail

// 解析握手元数据，失败时 err 给出原因
inline bool parse_metadata(const std::vector<std::uint8_t>& blob, Metadata& meta, std::string& err) {
  if (blob.size() != kMetadataSize) {
    err = "元数据长度应为 " + std::to_string(kMetadataSize) + "，实际 " + std::to_string(blob.size());
    return false;
  }
  if (detail::read_at<std::uint32_t>(blob, 0) != kMagic) {
    err = "协议魔数不匹配";
    return false;
  }
  if (detail::read_at<std::uint32_t>(blob, 4) != kVersion) {
    err = "协议版本不匹配";
    return false;
  }
  if (detail::read_at<std::uint32_t>(blob, 24) != kPointStep ||
      detail::read_at<std::uint32_t>(blob, 28) != kValuesPerPoint) {
    err = "点布局不匹配";
    return false;
  }
  meta.range_res = detail::read_at<double>(blob, 8);
  meta.velocity_res = detail::read_at<double>(blob, 16);
  const char* id = reinterpret_cast<const char*>(blob.data() + 32);
  meta.frame_id.assign(id, strnlen(id, 32));
  return true;
}

// 解析一帧点云，校验长度、时间戳与数值有效性
inline bool parse_frame(const std::vector<std::uint8_t>& blob, Frame& frame, std::string& err) {
  if (blob.size() < kHeaderSize) {
    err = "消息长度不足 header";
    return false;
  }
  const auto count = detail::read_at<std::uint32_t>(blob, 4);
  const std::size_t expected = static_cast<std::size_t>(count) * kPointStep;
  if (blob.size() - kHeaderSize != expected) {
    err = "点数据长度不匹配";
    return false;
  }
  frame.frame_number = detail::read_at<std::uint32_t>(blob, 0);
  frame.send_ts = detail::read_at<double>(blob, 8);
  if (!std::isfinite(frame.send_ts)) {
    err = "时间戳无效";
    return false;
  }
  frame.values.resize(static_cast<std::size_t>(count) * kValuesPerPoint);
  if (expected > 0) std::memcpy(frame.values.data(), blob.data() + kHeaderSize, expected);
  for (float v : frame.values) {
    if (!std::isfinite(v)) {
      err = "包含无效字段";
      return false;
    }
  }
  return true;
}

}  // namespace radar_pointcloud
