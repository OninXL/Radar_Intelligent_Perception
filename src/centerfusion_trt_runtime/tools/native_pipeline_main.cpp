#include "centerfusion_trt_runtime/trt_pipeline.hpp"
#include "centerfusion_trt_runtime/tools/native_pipeline_io.hpp"

#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

using centerfusion::Calibration;
using centerfusion::Tensor;
using centerfusion::trt_runtime::NativePipeline;
using centerfusion::trt_runtime::PipelineConfig;
namespace tool_io = centerfusion::trt_runtime::tool_io;

// 打印单 fixture CLI 的参数说明。
void PrintUsage(const char* program) {
  std::cerr << "用法: " << program
            << " <stage1.engine> <stage2.engine> <features.bin> <pc_dep.npy> <calib.npy>"
            << " <原图宽> <原图高> <输出目录> [--debug]\n";
}

}  // namespace

// 主程序：加载单个 fixture，执行原生流水线并保存完整输出。
int main(int argc, char** argv) {
  if (argc != 9 && argc != 10) {
    PrintUsage(argv[0]);
    return 2;
  }
  if (argc == 10 && std::string(argv[9]) != "--debug") {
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
    const bool debug = argc == 10;
    std::filesystem::create_directories(output_dir);

    // 当前导出的 Stage 1/2 engine 使用固定 features 形状 [1,64,112,200]。
    const Tensor features = tool_io::LoadRawTensor(features_path, 64, 112, 200);
    const Tensor pc_dep = tool_io::TensorFromNpy(
        tool_io::LoadNpyFloat32(pc_dep_path), 3, 112, 200, "pc_dep");
    const Calibration calibration = tool_io::CalibrationFromNpy(tool_io::LoadNpyFloat32(calib_path));
    PipelineConfig config;
    config.original_width = original_width;
    config.original_height = original_height;

    // 创建 TensorRT 推理流水线并执行
    NativePipeline pipeline(stage1_path.string(), stage2_path.string());
    centerfusion::trt_runtime::PipelineDebugOutputs debug_outputs;
    const auto result = pipeline.Run(features, pc_dep, calibration, config, debug ? &debug_outputs : nullptr);
    tool_io::WriteRaw(output_dir / "pc_hm.f32.bin", result.pc_hm.values);
    tool_io::WriteDetectionsCsv(output_dir / "detections.csv", result.detections);
    tool_io::WriteDetectionsJson(output_dir / "detections.json", result.detections);
    if (debug) {
      tool_io::WritePipelineDebugOutputs(output_dir / "debug", debug_outputs);
      std::cout << "已写入诊断 heads: " << (output_dir / "debug") << '\n';
    }
    std::cout << "已写入: " << (output_dir / "pc_hm.f32.bin") << '\n';
    std::cout << "已写入: " << (output_dir / "detections.csv") << '\n';
    std::cout << "已写入: " << (output_dir / "detections.json") << '\n';
    std::cout << "检测数量: " << result.detections.size() << '\n';
  } catch (const std::exception& error) {
    std::cerr << "运行失败: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
