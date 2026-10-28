#pragma once

#include "centerfusion_trt_runtime/trt_pipeline.hpp"

#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <regex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace centerfusion::trt_runtime::tool_io {

// NPY 数组结构：存储 NumPy .npy 文件的数据和形状
struct NpyArray {
  std::vector<float> values;
  std::vector<int> shape;
};

// 读取文件所有字节
inline std::vector<char> ReadBytes(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  if (!input) {
    throw std::runtime_error("无法读取文件: " + path.string());
  }
  const std::streamsize size = input.tellg();
  input.seekg(0);
  std::vector<char> bytes(static_cast<std::size_t>(size));
  if (!input.read(bytes.data(), size)) {
    throw std::runtime_error("读取文件失败: " + path.string());
  }
  return bytes;
}

// 读取文本文件内容
inline std::string ReadText(const std::filesystem::path& path) {
  std::ifstream input(path);
  if (!input) {
    throw std::runtime_error("无法读取文本文件: " + path.string());
  }
  return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}

// 读取小端序 16 位无符号整数
inline std::uint16_t ReadUint16(const std::vector<char>& bytes, std::size_t offset) {
  return static_cast<std::uint16_t>(static_cast<unsigned char>(bytes.at(offset))) |
      (static_cast<std::uint16_t>(static_cast<unsigned char>(bytes.at(offset + 1)) ) << 8U);
}

// 读取小端序 32 位无符号整数
inline std::uint32_t ReadUint32(const std::vector<char>& bytes, std::size_t offset) {
  return static_cast<std::uint32_t>(static_cast<unsigned char>(bytes.at(offset))) |
      (static_cast<std::uint32_t>(static_cast<unsigned char>(bytes.at(offset + 1)) ) << 8U) |
      (static_cast<std::uint32_t>(static_cast<unsigned char>(bytes.at(offset + 2)) ) << 16U) |
      (static_cast<std::uint32_t>(static_cast<unsigned char>(bytes.at(offset + 3)) ) << 24U);
}

// 从 NPY 文件读取 float32 数组
inline NpyArray LoadNpyFloat32(const std::filesystem::path& path) {
  const std::vector<char> bytes = ReadBytes(path);
  // 验证 NPY 魔数头
  if (bytes.size() < 10 || std::string(bytes.data() + 1, 5) != "NUMPY") {
    throw std::runtime_error("不是 NPY 文件: " + path.string());
  }
  // 解析版本号和 header 长度
  const unsigned char major = static_cast<unsigned char>(bytes.at(6));
  std::size_t offset = 8;
  std::size_t header_size = 0;
  if (major == 1) {
    header_size = ReadUint16(bytes, offset);
    offset += 2;
  } else if (major == 2 || major == 3) {
    header_size = ReadUint32(bytes, offset);
    offset += 4;
  } else {
    throw std::runtime_error("不支持的 NPY 版本: " + path.string());
  }
  if (offset + header_size > bytes.size()) {
    throw std::runtime_error("NPY header 长度无效: " + path.string());
  }
  // 解析 header 字符串（Python dict 格式）
  const std::string header(bytes.data() + offset, header_size);
  offset += header_size;
  if (header.find("'descr': '<f4'") == std::string::npos ||
      header.find("'fortran_order': False") == std::string::npos) {
    throw std::runtime_error("仅支持小端 C-order float32 NPY: " + path.string());
  }
  // 提取 shape 信息
  const std::regex shape_pattern("'shape':[[:space:]]*\\(([^)]*)\\)");
  std::smatch match;
  if (!std::regex_search(header, match, shape_pattern)) {
    throw std::runtime_error("NPY 缺少 shape: " + path.string());
  }
  std::vector<int> shape;
  const std::regex number_pattern("[0-9]+");
  const std::string shape_text = match[1].str();
  for (std::sregex_iterator it(shape_text.begin(), shape_text.end(), number_pattern), end; it != end; ++it) {
    shape.push_back(std::stoi(it->str()));
  }
  // 计算总元素数量并验证文件大小
  std::size_t count = 1;
  for (int dimension : shape) {
    count *= static_cast<std::size_t>(dimension);
  }
  if (offset + count * sizeof(float) != bytes.size()) {
    throw std::runtime_error("NPY 数据尺寸不匹配: " + path.string());
  }
  // 拷贝数据到 NpyArray
  NpyArray array;
  array.shape = std::move(shape);
  array.values.resize(count);
  std::memcpy(array.values.data(), bytes.data() + offset, count * sizeof(float));
  return array;
}

// 加载原始二进制 float32 张量（用于 features.bin）
inline Tensor LoadRawTensor(const std::filesystem::path& path, int channels, int height, int width) {
  const std::vector<char> bytes = ReadBytes(path);
  const std::size_t count = static_cast<std::size_t>(channels) * height * width;
  if (bytes.size() != count * sizeof(float)) {
    throw std::runtime_error("二进制输入尺寸不匹配: " + path.string());
  }
  Tensor tensor(channels, height, width);
  std::memcpy(tensor.values.data(), bytes.data(), bytes.size());
  return tensor;
}

// 将 NPY 数组转换为 Tensor，验证形状
inline Tensor TensorFromNpy(const NpyArray& array, int channels, int height, int width, const char* name) {
  const std::vector<int> expected = {1, channels, height, width};
  if (array.shape != expected) {
    throw std::runtime_error(std::string(name) + " 的 NPY shape 不匹配");
  }
  Tensor tensor(channels, height, width);
  tensor.values = array.values;
  return tensor;
}

// 将 NPY 数组转换为 Calibration，验证形状
inline Calibration CalibrationFromNpy(const NpyArray& array) {
  if (array.shape != std::vector<int>({1, 3, 4})) {
    throw std::runtime_error("calib.npy shape 必须为 [1,3,4]");
  }
  Calibration calibration;
  std::copy(array.values.begin(), array.values.end(), calibration.projection.begin());
  return calibration;
}

// 写出原始二进制 float32 张量（用于 pc_hm.f32.bin）
inline void WriteRaw(const std::filesystem::path& path, const std::vector<float>& values) {
  std::ofstream output(path, std::ios::binary);
  if (!output.write(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(float))) {
    throw std::runtime_error("写入文件失败: " + path.string());
  }
}

// 写出诊断张量，并保持统一的 [1,C,H,W] 二进制布局。
inline void WriteDebugTensor(
    const std::filesystem::path& directory, const char* name, const Tensor& tensor) {
  WriteRaw(directory / (std::string(name) + ".f32.bin"), tensor.values);
}

// 写出候选框来源位置，帮助判断 Top-K 重排是否来自 Stage1 热图。
inline void WriteProposalsJson(
    std::ostream& output, const std::vector<Proposal>& proposals) {
  output << '[';
  for (std::size_t index = 0; index < proposals.size(); ++index) {
    const Proposal& proposal = proposals[index];
    if (index != 0) output << ',';
    output << "{\"rank\":" << index << ",\"score\":" << proposal.score
           << ",\"class_id\":" << proposal.class_id << ",\"x\":" << proposal.x
           << ",\"y\":" << proposal.y << ",\"index\":" << proposal.index << '}';
  }
  output << ']';
}

// 单样本诊断模式导出原始 heads 和候选列表，便于在服务器逐阶段比对。
inline void WritePipelineDebugOutputs(
    const std::filesystem::path& directory, const PipelineDebugOutputs& debug) {
  std::filesystem::create_directories(directory);
  const std::vector<std::pair<const char*, const Tensor*>> tensors = {
      {"stage1_heatmap", &debug.heatmap},
      {"stage1_reg", &debug.reg},
      {"stage1_widthHeight", &debug.width_height},
      {"stage1_depth", &debug.depth},
      {"stage1_rotation", &debug.rotation},
      {"stage1_dimension", &debug.dimension},
      {"stage1_amodal_offset", &debug.amodal_offset},
      {"stage2_depth2", &debug.depth2},
      {"stage2_rotation2", &debug.rotation2},
      {"stage2_velocity", &debug.velocity},
      {"stage2_nuscenes_att", &debug.nuscenes_att},
  };
  for (const auto& entry : tensors) {
    WriteDebugTensor(directory, entry.first, *entry.second);
  }

  std::ofstream output(directory / "debug_manifest.json");
  if (!output) {
    throw std::runtime_error("无法写入诊断 manifest: " + directory.string());
  }
  output << std::setprecision(9);
  output << "{\n  \"schema_version\": 1,\n  \"tensor_layout\": \"float32 [1,C,H,W]\",\n"
         << "  \"tensors\": {\n";
  for (std::size_t index = 0; index < tensors.size(); ++index) {
    const auto& entry = tensors[index];
    const Tensor& tensor = *entry.second;
    output << "    \"" << entry.first << "\": {\"file\": \"" << entry.first
           << ".f32.bin\", \"shape\": [1," << tensor.channels << ',' << tensor.height << ','
           << tensor.width << "]}";
    if (index + 1 != tensors.size()) output << ',';
    output << '\n';
  }
  output << "  },\n  \"frustum_proposals\": ";
  WriteProposalsJson(output, debug.frustum_proposals);
  output << ",\n  \"decode_proposals\": ";
  WriteProposalsJson(output, debug.decode_proposals);
  output << "\n}\n";
}

template <std::size_t N>
// 写出 std::array<float, N> 为 JSON 数组
inline void WriteFloatArray(std::ostream& output, const std::array<float, N>& values) {
  output << '[';
  for (std::size_t index = 0; index < N; ++index) {
    if (index != 0) output << ',';
    output << values[index];
  }
  output << ']';
}

// 将检测结果写入 CSV 文件（便于可视化和验证）
inline void WriteDetectionsCsv(
    const std::filesystem::path& path, const std::vector<Detection>& detections) {
  std::ofstream output(path);
  if (!output) {
    throw std::runtime_error("无法写入 CSV: " + path.string());
  }
  output << std::setprecision(9);
  output << "score,class_id,x1,y1,x2,y2,depth,alpha,yaw,location_x,location_y,location_z,vx,vy,vz\n";
  for (const Detection& detection : detections) {
    output << detection.score << ',' << detection.class_id;
    for (float value : detection.bbox) output << ',' << value;
    output << ',' << detection.depth << ',' << detection.alpha << ',' << detection.yaw;
    for (float value : detection.location) output << ',' << value;
    for (float value : detection.velocity) output << ',' << value;
    output << '\n';
  }
}

// 写出 Detection 的全部字段，供逐字段回归和 nuScenes results.json 转换使用。
inline void WriteDetectionsJson(
    const std::filesystem::path& path, const std::vector<Detection>& detections) {
  std::ofstream output(path);
  if (!output) {
    throw std::runtime_error("无法写入检测 JSON: " + path.string());
  }
  output << std::setprecision(9);
  output << "{\n  \"schema_version\": 1,\n  \"detection_count\": " << detections.size()
         << ",\n  \"detections\": [\n";
  for (std::size_t index = 0; index < detections.size(); ++index) {
    const Detection& detection = detections[index];
    output << "    {\"rank\":" << index << ",\"score\":" << detection.score
           << ",\"class_id\":" << detection.class_id << ",\"center\":";
    WriteFloatArray(output, detection.center);
    output << ",\"bbox\":";
    WriteFloatArray(output, detection.bbox);
    output << ",\"dimension\":";
    WriteFloatArray(output, detection.dimension);
    output << ",\"amodal_offset\":";
    WriteFloatArray(output, detection.amodal_offset);
    output << ",\"attribute_logits\":";
    WriteFloatArray(output, detection.attribute_logits);
    output << ",\"velocity\":";
    WriteFloatArray(output, detection.velocity);
    output << ",\"depth\":" << detection.depth << ",\"alpha\":" << detection.alpha
           << ",\"location\":";
    WriteFloatArray(output, detection.location);
    output << ",\"yaw\":" << detection.yaw << ",\"bbox3d\":[";
    for (std::size_t corner = 0; corner < detection.bbox3d.size(); ++corner) {
      if (corner != 0) output << ',';
      WriteFloatArray(output, detection.bbox3d[corner]);
    }
    output << "]}";
    if (index + 1 != detections.size()) output << ',';
    output << '\n';
  }
  output << "  ]\n}\n";
}

// 从 JSON 字符串中提取字段值（仅支持简单字符串和数字字段）
inline std::string ExtractJsonString(const std::string& content, const char* field) {
  const std::regex pattern(std::string("\\\"") + field + "\\\"[[:space:]]*:[[:space:]]*\\\"([^\\\"]+)\\\"");
  std::smatch match;
  if (!std::regex_search(content, match, pattern)) {
    throw std::runtime_error(std::string("manifest 缺少字符串字段: ") + field);
  }
  return match[1].str();
}

// 从 JSON 字符串中提取整数字段值
inline std::pair<int, int> ExtractOriginalImageSize(const std::string& content) {
  const std::regex pattern(
      "\\\"original_image_size\\\"[[:space:]]*:[[:space:]]*\\{[[:space:]]*"
      "\\\"width\\\"[[:space:]]*:[[:space:]]*([0-9]+)[[:space:]]*,[[:space:]]*"
      "\\\"height\\\"[[:space:]]*:[[:space:]]*([0-9]+)");
  std::smatch match;
  if (!std::regex_search(content, match, pattern)) {
    throw std::runtime_error("manifest 缺少 original_image_size.width/height");
  }
  return {std::stoi(match[1].str()), std::stoi(match[2].str())};
}

}  // namespace centerfusion::trt_runtime::tool_io
