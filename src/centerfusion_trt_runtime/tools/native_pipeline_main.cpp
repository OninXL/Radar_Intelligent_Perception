#include "centerfusion_trt_runtime/trt_pipeline.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <regex>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using centerfusion::Calibration;
using centerfusion::Tensor;
using centerfusion::trt_runtime::NativePipeline;
using centerfusion::trt_runtime::PipelineConfig;

// NPY 数组结构：存储 NumPy .npy 文件的数据和形状
struct NpyArray {
  std::vector<float> values;
  std::vector<int> shape;
};

// 读取文件所有字节
std::vector<char> ReadBytes(const std::filesystem::path& path) {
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

// 读取小端序 16 位无符号整数
std::uint16_t ReadUint16(const std::vector<char>& bytes, std::size_t offset) {
  return static_cast<std::uint16_t>(static_cast<unsigned char>(bytes.at(offset))) |
      (static_cast<std::uint16_t>(static_cast<unsigned char>(bytes.at(offset + 1))) << 8U);
}

// 读取小端序 32 位无符号整数
std::uint32_t ReadUint32(const std::vector<char>& bytes, std::size_t offset) {
  return static_cast<std::uint32_t>(static_cast<unsigned char>(bytes.at(offset))) |
      (static_cast<std::uint32_t>(static_cast<unsigned char>(bytes.at(offset + 1))) << 8U) |
      (static_cast<std::uint32_t>(static_cast<unsigned char>(bytes.at(offset + 2))) << 16U) |
      (static_cast<std::uint32_t>(static_cast<unsigned char>(bytes.at(offset + 3))) << 24U);
}

// 加载 NPY 文件（仅支持小端序 C-order float32）
NpyArray LoadNpyFloat32(const std::filesystem::path& path) {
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
    throw std::runtime_error("不支持的 NPY 版本");
  }
  // 解析 header 字符串（Python dict 格式）
  const std::string header(bytes.data() + offset, header_size);
  offset += header_size;
  if (header.find("'descr': '<f4'") == std::string::npos ||
      header.find("'fortran_order': False") == std::string::npos) {
    throw std::runtime_error("仅支持小端 C-order float32 NPY: " + path.string());
  }
  // 提取 shape 信息（使用正则表达式）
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
  array.shape = shape;
  array.values.resize(count);
  std::memcpy(array.values.data(), bytes.data() + offset, count * sizeof(float));
  return array;
}

// 加载原始二进制 float32 张量（用于 features.bin）
Tensor LoadRawTensor(const std::filesystem::path& path, int channels, int height, int width) {
  const std::vector<char> bytes = ReadBytes(path);
  const std::size_t count = static_cast<std::size_t>(channels) * height * width;
  if (bytes.size() != count * sizeof(float)) {
    throw std::runtime_error("二进制输入尺寸不匹配: " + path.string());
  }
  Tensor tensor(channels, height, width);
  std::memcpy(tensor.values.data(), bytes.data(), bytes.size());
  return tensor;
}

// 从 NpyArray 创建 Tensor 并验证形状
Tensor TensorFromNpy(const NpyArray& array, int channels, int height, int width, const char* name) {
  const std::vector<int> expected = {1, channels, height, width};
  if (array.shape != expected) {
    throw std::runtime_error(std::string(name) + " 的 NPY shape 不匹配");
  }
  Tensor tensor(channels, height, width);
  tensor.values = array.values;
  return tensor;
}

// 从 NpyArray 创建相机标定矩阵（形状必须为 [1,3,4]）
Calibration CalibrationFromNpy(const NpyArray& array) {
  if (array.shape != std::vector<int>({1, 3, 4})) {
    throw std::runtime_error("calib.npy shape 必须为 [1,3,4]");
  }
  Calibration calibration;
  std::copy(array.values.begin(), array.values.end(), calibration.projection.begin());
  return calibration;
}

// 写入原始二进制 float32 数据
void WriteRaw(const std::filesystem::path& path, const std::vector<float>& values) {
  std::ofstream output(path, std::ios::binary);
  if (!output.write(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(float))) {
    throw std::runtime_error("写入文件失败: " + path.string());
  }
}

// 将检测结果写入 CSV 文件（便于可视化和验证）
void WriteDetections(const std::filesystem::path& path, const std::vector<centerfusion::Detection>& detections) {
  std::ofstream output(path);
  output << "score,class_id,x1,y1,x2,y2,depth,alpha,yaw,location_x,location_y,location_z,vx,vy,vz\n";
  for (const auto& detection : detections) {
    output << detection.score << ',' << detection.class_id;
    for (float value : detection.bbox) output << ',' << value;
    output << ',' << detection.depth << ',' << detection.alpha << ',' << detection.yaw;
    for (float value : detection.location) output << ',' << value;
    for (float value : detection.velocity) output << ',' << value;
    output << '\n';
  }
}

// 打印命令行用法说明
void PrintUsage(const char* program) {
  std::cerr << "用法: " << program
            << " <stage1.engine> <stage2.engine> <features.bin> <pc_dep.npy> <calib.npy>"
            << " <原图宽> <原图高> <输出目录>\n";
}

}  // namespace

// 主程序：加载输入、运行 TensorRT 推理流水线、保存输出
int main(int argc, char** argv) {
  if (argc != 9) {
    PrintUsage(argv[0]);
    return 2;
  }
  try {
    // 解析命令行参数
    const std::filesystem::path stage1_path = argv[1];
    const std::filesystem::path stage2_path = argv[2];
    const std::filesystem::path features_path = argv[3];
    const std::filesystem::path pc_dep_path = argv[4];
    const std::filesystem::path calib_path = argv[5];
    const int original_width = std::stoi(argv[6]);
    const int original_height = std::stoi(argv[7]);
    const std::filesystem::path output_dir = argv[8];
    std::filesystem::create_directories(output_dir);

    // 加载输入数据
    // 当前导出的 Stage 1/2 engine 使用固定 features 形状 [1,64,112,200]。
    const Tensor features = LoadRawTensor(features_path, 64, 112, 200);
    const Tensor pc_dep = TensorFromNpy(LoadNpyFloat32(pc_dep_path), 3, 112, 200, "pc_dep");
    const Calibration calibration = CalibrationFromNpy(LoadNpyFloat32(calib_path));
    PipelineConfig config;
    config.original_width = original_width;
    config.original_height = original_height;

    // 创建 TensorRT 推理流水线并执行
    NativePipeline pipeline(stage1_path.string(), stage2_path.string());
    const auto result = pipeline.Run(features, pc_dep, calibration, config);
    // 保存输出结果
    WriteRaw(output_dir / "pc_hm.f32.bin", result.pc_hm.values);
    WriteDetections(output_dir / "detections.csv", result.detections);
    std::cout << "已写入: " << (output_dir / "pc_hm.f32.bin") << '\n';
    std::cout << "已写入: " << (output_dir / "detections.csv") << '\n';
    std::cout << "检测数量: " << result.detections.size() << '\n';
  } catch (const std::exception& error) {
    std::cerr << "运行失败: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
