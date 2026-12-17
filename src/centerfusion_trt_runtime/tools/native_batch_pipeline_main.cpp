#include "centerfusion_trt_runtime/trt_pipeline.hpp"
#include "native_pipeline_io.hpp"

#include <algorithm>
#include <NvInfer.h>
#include <chrono>

#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using centerfusion::Calibration;
using centerfusion::Tensor;
using centerfusion::trt_runtime::NativePipeline;
using centerfusion::trt_runtime::PipelineConfig;
namespace tool_io = centerfusion::trt_runtime::tool_io;

// Fixture：单个测试场景（一帧数据）的元信息
// 包含目录路径、sample_token 和原始图像尺寸
struct Fixture {
  std::filesystem::path directory;      // fixture 目录路径
  std::string sample_token;             // nuScenes sample token
  int original_width = 0;               // 原始图像宽度
  int original_height = 0;              // 原始图像高度
};

// 命令行选项配置
struct Options {
  std::filesystem::path backbone_engine;
  std::filesystem::path stage1_engine;  // Stage1 TensorRT engine 路径
  std::filesystem::path stage2_engine;  // Stage2 TensorRT engine 路径
  std::filesystem::path plugin;
  std::filesystem::path fixtures_root;  // fixtures 根目录
  std::filesystem::path output_root;    // 输出根目录
  int max_samples = 0;                  // 限制处理的 fixture 数量（0 表示全部）
  bool skip_complete = false;           // 跳过已完成的 fixture
  bool debug = false;                   // 导出原始 heads，仅用于指定 fixture 排查
  std::set<std::string> fixtures;       // 仅运行指定 fixture，可重复传入 --fixture
};

// 打印命令行用法说明
void PrintUsage(const char* program) {
  std::cerr << "用法: " << program
            << " <backbone.engine> <stage1.engine> <stage2.engine> <fixtures根目录> <输出根目录> <plugin.so>"
            << " [--max-samples N] [--fixture 名称] [--debug] [--skip-complete]\n";
}

// 解析命令行参数
Options ParseOptions(int argc, char** argv) {
  if (argc < 7) {
    PrintUsage(argv[0]);
    throw std::invalid_argument("参数不足");
  }
  Options options;
  options.backbone_engine = argv[1];
  options.stage1_engine = argv[2];
  options.stage2_engine = argv[3];
  options.fixtures_root = argv[4];
  options.output_root = argv[5];
  options.plugin = argv[6];
  for (int index = 7; index < argc; ++index) {
    const std::string argument = argv[index];
    if (argument == "--skip-complete") {
      options.skip_complete = true;
    } else if (argument == "--debug") {
      options.debug = true;
    } else if (argument == "--fixture") {
      if (++index >= argc) {
        throw std::invalid_argument("--fixture 缺少 fixture 名称");
      }
      options.fixtures.insert(argv[index]);
    } else if (argument == "--max-samples") {
      if (++index >= argc) {
        throw std::invalid_argument("--max-samples 缺少数值");
      }
      options.max_samples = std::stoi(argv[index]);
      if (options.max_samples <= 0) {
        throw std::invalid_argument("--max-samples 必须为正数");
      }
    } else {
      throw std::invalid_argument("不支持的参数: " + argument);
    }
  }
  return options;
}

// 加载 TensorRT Plugin .so 文件
void LoadPlugin(const std::filesystem::path& plugin_path) {
  if (!std::filesystem::is_regular_file(plugin_path)) {
    throw std::runtime_error("找不到 TensorRT plugin: " + plugin_path.string());
  }
  // 通过 TensorRT 的 IPluginRegistry 接口加载插件库
  nvinfer1::IPluginRegistry* registry = ::getPluginRegistry();
  if (registry == nullptr || registry->loadLibrary(plugin_path.c_str()) == nullptr) {
    throw std::runtime_error("加载或注册 TensorRT plugin 失败: " + plugin_path.string());
  }
}

// 收集所有 fixture 目录并解析元信息
// 每个 fixture 目录必须包含 manifest.json 文件
std::vector<Fixture> CollectFixtures(
    const std::filesystem::path& root,
    int max_samples,
    const std::set<std::string>& requested_fixtures) {
  if (!std::filesystem::is_directory(root)) {
    throw std::runtime_error("fixture 根目录不存在: " + root.string());
  }
  // 遍历根目录下的所有子目录，寻找 manifest.json 文件
  std::vector<Fixture> fixtures;
  for (const auto& entry : std::filesystem::directory_iterator(root)) {
    if (!entry.is_directory()) continue;
    if (!requested_fixtures.empty() &&
        requested_fixtures.find(entry.path().filename().string()) == requested_fixtures.end()) {
      continue;
    }
    const std::filesystem::path manifest_path = entry.path() / "manifest.json";
    if (!std::filesystem::is_regular_file(manifest_path)) continue;
    const std::string manifest = tool_io::ReadText(manifest_path);
    const auto [width, height] = tool_io::ExtractOriginalImageSize(manifest);
    fixtures.push_back({entry.path(), tool_io::ExtractJsonString(manifest, "sample_token"), width, height});
  }
  std::sort(fixtures.begin(), fixtures.end(), [](const Fixture& left, const Fixture& right) {
    if (left.sample_token != right.sample_token) return left.sample_token < right.sample_token;
    return left.directory.filename() < right.directory.filename();
  });
  if (fixtures.empty()) {
    throw std::runtime_error("未在根目录发现包含 manifest.json 的 fixture: " + root.string());
  }
  if (!requested_fixtures.empty()) {
    std::set<std::string> found;
    for (const Fixture& fixture : fixtures) found.insert(fixture.directory.filename().string());
    for (const std::string& requested : requested_fixtures) {
      if (found.find(requested) == found.end()) {
        throw std::runtime_error("未找到指定 fixture: " + requested);
      }
    }
  }
  if (max_samples == 0) return fixtures;

  // 选择前 max_samples 个不同 sample_token 的 fixture
  std::vector<Fixture> selected;
  std::set<std::string> selected_tokens;
  for (const Fixture& fixture : fixtures) {
    if (selected_tokens.find(fixture.sample_token) == selected_tokens.end() &&
        static_cast<int>(selected_tokens.size()) == max_samples) {
      continue;
    }
    selected_tokens.insert(fixture.sample_token);
    selected.push_back(fixture);
  }
  return selected;
}

// 检查输出目录是否已完成（包含 pc_hm.f32.bin、detections.csv 和 detections.json）
bool IsComplete(const std::filesystem::path& output_directory, bool require_debug) {
  const bool standard_complete =
      std::filesystem::is_regular_file(output_directory / "pc_hm.f32.bin") &&
      std::filesystem::is_regular_file(output_directory / "detections.csv") &&
      std::filesystem::is_regular_file(output_directory / "detections.json");
  if (!standard_complete || !require_debug) return standard_complete;
  return std::filesystem::is_regular_file(output_directory / "debug" / "debug_manifest.json");
}

// 运行单个 fixture：加载 image、pc_dep、calib，执行完整推理并保存输出
double RunFixture(
    const Fixture& fixture,
    const std::filesystem::path& output_directory,
    NativePipeline& pipeline,
    bool debug) {
  const Tensor image = tool_io::TensorFromNpy(
      tool_io::LoadNpyFloat32(fixture.directory / "image.npy"), 3, 448, 800, "image");
  const Tensor pc_dep = tool_io::TensorFromNpy(
      tool_io::LoadNpyFloat32(fixture.directory / "pc_dep.npy"), 3, 112, 200, "pc_dep");
  const Calibration calibration = tool_io::CalibrationFromNpy(
      tool_io::LoadNpyFloat32(fixture.directory / "calib.npy"));
  PipelineConfig config;
  config.original_width = fixture.original_width;
  config.original_height = fixture.original_height;
  centerfusion::trt_runtime::PipelineDebugOutputs debug_outputs;
  const auto inference_start = std::chrono::steady_clock::now();
  const auto result = pipeline.Run(
      image, pc_dep, calibration, config, debug ? &debug_outputs : nullptr);
  const auto inference_end = std::chrono::steady_clock::now();

  std::filesystem::create_directories(output_directory);
  tool_io::WriteRaw(output_directory / "pc_hm.f32.bin", result.pc_hm.values);
  tool_io::WriteDetectionsCsv(output_directory / "detections.csv", result.detections);
  tool_io::WriteDetectionsJson(output_directory / "detections.json", result.detections);
  if (debug) {
    tool_io::WritePipelineDebugOutputs(output_directory / "debug", debug_outputs);
  }
  return std::chrono::duration<double, std::milli>(inference_end - inference_start).count();
}

// JSON 字符串转义，避免换行和引号破坏 JSON 格式
std::string JsonEscape(const std::string& value) {
  std::string escaped;
  escaped.reserve(value.size());
  for (char character : value) {
    if (character == '"' || character == '\\') escaped.push_back('\\');
    if (character == '\n') {
      escaped += "\\n";
    } else {
      escaped.push_back(character);
    }
  }
  return escaped;
}

// 写入批量运行汇总 JSON 文件
void WriteSummary(
    const std::filesystem::path& path,
    const Options& options,
    int discovered,
    int completed,
    int skipped,
    const std::vector<std::pair<std::string, std::string>>& failures) {
  std::ofstream output(path);
  if (!output) {
    throw std::runtime_error("无法写入批量汇总: " + path.string());
  }
  output << "{\n"
         << "  \"backbone_engine\": \"" << JsonEscape(options.backbone_engine.string()) << "\",\n"
         << "  \"stage1_engine\": \"" << JsonEscape(options.stage1_engine.string()) << "\",\n"
         << "  \"stage2_engine\": \"" << JsonEscape(options.stage2_engine.string()) << "\",\n"
         << "  \"plugin\": \"" << JsonEscape(options.plugin.string()) << "\",\n"
         << "  \"fixture_root\": \"" << JsonEscape(options.fixtures_root.string()) << "\",\n"
         << "  \"output_root\": \"" << JsonEscape(options.output_root.string()) << "\",\n"
         << "  \"selected_fixture_count\": " << discovered << ",\n"
         << "  \"completed_count\": " << completed << ",\n"
         << "  \"skipped_count\": " << skipped << ",\n"
         << "  \"failed_count\": " << failures.size() << ",\n"
         << "  \"failures\": [\n";
  for (std::size_t index = 0; index < failures.size(); ++index) {
    output << "    {\"fixture\": \"" << JsonEscape(failures[index].first)
           << "\", \"error\": \"" << JsonEscape(failures[index].second) << "\"}";
    if (index + 1 != failures.size()) output << ',';
    output << '\n';
  }
  output << "  ]\n}\n";
}

}  // namespace

// 批量程序：三个 engine 仅初始化一次，逐 fixture 复用推理上下文。
int main(int argc, char** argv) {
  try {
    const Options options = ParseOptions(argc, argv);
    const std::vector<Fixture> fixtures =
        CollectFixtures(options.fixtures_root, options.max_samples, options.fixtures);
    std::filesystem::create_directories(options.output_root);
    LoadPlugin(options.plugin);
    NativePipeline pipeline(
        options.backbone_engine.string(), options.stage1_engine.string(), options.stage2_engine.string());

    int completed = 0;
    int skipped = 0;
    std::vector<std::pair<std::string, double>> timings;
    // 记录失败的 fixture 及其错误信息
    std::vector<std::pair<std::string, std::string>> failures;
    for (std::size_t index = 0; index < fixtures.size(); ++index) {
      const Fixture& fixture = fixtures[index];
      const std::filesystem::path output_directory = options.output_root / fixture.directory.filename();
      if (options.skip_complete && IsComplete(output_directory, options.debug)) {
        ++skipped;
        std::cout << '[' << (index + 1) << '/' << fixtures.size() << "] 跳过 "
                  << fixture.directory.filename().string() << '\n';
        continue;
      }
      try {
        const double inference_ms = RunFixture(fixture, output_directory, pipeline, options.debug);
        timings.emplace_back(fixture.directory.filename().string(), inference_ms);
        ++completed;
        std::cout << '[' << (index + 1) << '/' << fixtures.size() << "] 完成 "
                  << fixture.directory.filename().string() << '\n';
      } catch (const std::exception& error) {
        failures.emplace_back(fixture.directory.filename().string(), error.what());
        std::cerr << '[' << (index + 1) << '/' << fixtures.size() << "] 失败 "
                  << fixture.directory.filename().string() << ": " << error.what() << '\n';
      }
    }
    WriteSummary(
        options.output_root / "batch_run_summary.json", options, static_cast<int>(fixtures.size()), completed, skipped,
        failures);
    std::ofstream timing_output(options.output_root / "inference_timings.csv");
    if (!timing_output) throw std::runtime_error("无法写入推理耗时文件");
    timing_output << "fixture,inference_ms\n";
    for (const auto& timing : timings) {
      timing_output << timing.first << ',' << timing.second << '\n';
    }
    std::cout << "批量运行结束: 完成=" << completed << " 跳过=" << skipped
              << " 失败=" << failures.size() << '\n';
    return failures.empty() ? 0 : 1;
  } catch (const std::exception& error) {
    std::cerr << "批量运行失败: " << error.what() << '\n';
    return 1;
  }
}
