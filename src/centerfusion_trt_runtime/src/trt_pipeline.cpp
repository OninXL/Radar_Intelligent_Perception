#include "centerfusion_trt_runtime/trt_pipeline.hpp"

#include <NvInfer.h>
#include <cuda_runtime_api.h>

#include <array>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace centerfusion::trt_runtime {
namespace {

// TensorRT 日志输出器：只输出警告及以上级别的日志
class Logger final : public nvinfer1::ILogger {
 public:
  void log(Severity severity, const char* message) noexcept override {
    if (severity <= Severity::kWARNING) {
      std::cerr << "[TensorRT] " << message << '\n';
    }
  }
};

// CUDA 错误检查：失败时抛出异常
void CheckCuda(cudaError_t status, const char* action) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(action) + ": " + cudaGetErrorString(status));
  }
}

// 读取二进制文件（用于加载 TensorRT engine）
std::vector<char> ReadFile(const std::string& path) {
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  if (!input) {
    throw std::runtime_error("无法读取 engine: " + path);
  }
  const std::streamsize size = input.tellg();
  input.seekg(0);
  std::vector<char> bytes(static_cast<std::size_t>(size));
  if (!input.read(bytes.data(), size)) {
    throw std::runtime_error("读取 engine 失败: " + path);
  }
  return bytes;
}

// 从 TensorRT Dims 创建 Tensor 对象（只支持静态 [1,C,H,W] 形状）
Tensor TensorFromDims(const nvinfer1::Dims& dims, const char* name) {
  if (dims.nbDims != 4 || dims.d[0] != 1 || dims.d[1] <= 0 || dims.d[2] <= 0 || dims.d[3] <= 0) {
    throw std::runtime_error(std::string("仅支持静态 [1,C,H,W] 张量: ") + name);
  }
  return Tensor(dims.d[1], dims.d[2], dims.d[3]);
}

// GPU 内存缓冲区封装：自动管理 cudaMalloc/cudaFree
class DeviceBuffer {
 public:
  explicit DeviceBuffer(std::size_t bytes) : bytes_(bytes) {
    CheckCuda(cudaMalloc(&data_, bytes_), "cudaMalloc");
  }
  ~DeviceBuffer() {
    if (data_ != nullptr) {
      cudaFree(data_);
    }
  }
  // 禁止拷贝构造和拷贝赋值
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  void* data() const { return data_; }
  std::size_t bytes() const { return bytes_; }

 private:
  void* data_ = nullptr;
  std::size_t bytes_ = 0;
};

// TensorRT Engine 运行器：加载 engine、管理推理上下文和 CUDA 流
class EngineRunner {
 public:
  explicit EngineRunner(const std::string& engine_path) {
    // 创建 TensorRT runtime
    runtime_.reset(nvinfer1::createInferRuntime(logger_));
    if (!runtime_) {
      throw std::runtime_error("创建 TensorRT runtime 失败");
    }
    // 读取并反序列化 engine 文件
    const std::vector<char> engine_data = ReadFile(engine_path);
    engine_.reset(runtime_->deserializeCudaEngine(engine_data.data(), engine_data.size()));
    if (!engine_) {
      throw std::runtime_error("反序列化 TensorRT engine 失败: " + engine_path);
    }
    // 创建执行上下文推理（保存中间状态，可复用）
    context_.reset(engine_->createExecutionContext());
    if (!context_) {
      throw std::runtime_error("创建 TensorRT execution context 失败");
    }
    CheckCuda(cudaStreamCreate(&stream_), "cudaStreamCreate");
    // 遍历所有 I/O 张量，记录形状和名称
    for (int index = 0; index < engine_->getNbIOTensors(); ++index) {
      const char* name = engine_->getIOTensorName(index);
      const nvinfer1::Dims dims = engine_->getTensorShape(name);
      if (engine_->getTensorDataType(name) != nvinfer1::DataType::kFLOAT) {
        throw std::runtime_error(std::string("仅支持 float32 engine I/O: ") + name);
      }
      shapes_.emplace(name, TensorFromDims(dims, name));
      // 区分输入和输出张量
      if (engine_->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT) {
        inputs_.emplace_back(name);
      } else {
        outputs_.emplace_back(name);
      }
    }
  }

  ~EngineRunner() {
    if (stream_ != nullptr) {
      cudaStreamDestroy(stream_);
    }
  }

  const std::vector<std::string>& inputs() const { return inputs_; }
  const std::vector<std::string>& outputs() const { return outputs_; }

  // 执行推理：输入 CPU tensor，返回 CPU tensor
  std::unordered_map<std::string, Tensor> Run(
      const std::unordered_map<std::string, const Tensor*>& host_inputs) {
    if (host_inputs.size() != inputs_.size()) {
      throw std::runtime_error("TensorRT 输入数量不匹配");
    }
    std::unordered_map<std::string, std::unique_ptr<DeviceBuffer>> buffers;
    // 为所有输入分配 GPU 内存并拷贝数据（Host to Device）
    for (const std::string& name : inputs_) {
      const auto found = host_inputs.find(name);
      if (found == host_inputs.end()) {
        throw std::runtime_error("缺少 TensorRT 输入: " + name);
      }
      const Tensor& expected = shapes_.at(name);
      const Tensor& source = *found->second;
      if (source.channels != expected.channels || source.height != expected.height || source.width != expected.width) {
        throw std::runtime_error("TensorRT 输入形状不匹配: " + name);
      }
      auto buffer = std::make_unique<DeviceBuffer>(source.Size() * sizeof(float));
      CheckCuda(cudaMemcpyAsync(buffer->data(), source.values.data(), buffer->bytes(), cudaMemcpyHostToDevice, stream_),
                "输入 H2D");
      buffers.emplace(name, std::move(buffer));
    }
    // 为所有输出分配 GPU 内存
    for (const std::string& name : outputs_) {
      const Tensor& shape = shapes_.at(name);
      buffers.emplace(name, std::make_unique<DeviceBuffer>(shape.Size() * sizeof(float)));
    }
    // 绑定所有 I/O buffer 到 TensorRT context
    for (const auto& entry : buffers) {
      if (!context_->setTensorAddress(entry.first.c_str(), entry.second->data())) {
        throw std::runtime_error("绑定 TensorRT buffer 失败: " + entry.first);
      }
    }
    // 异步执行推理
    if (!context_->enqueueV3(stream_)) {
      throw std::runtime_error("TensorRT enqueueV3 执行失败");
    }

    // 拷贝输出回 CPU（Device to Host）
    std::unordered_map<std::string, Tensor> host_outputs;
    for (const std::string& name : outputs_) {
      Tensor output = shapes_.at(name);
      CheckCuda(cudaMemcpyAsync(output.values.data(), buffers.at(name)->data(), output.Size() * sizeof(float),
                                cudaMemcpyDeviceToHost, stream_),
                "输出 D2H");
      host_outputs.emplace(name, std::move(output));
    }
    // 等待所有异步操作完成
    CheckCuda(cudaStreamSynchronize(stream_), "cudaStreamSynchronize");
    return host_outputs;
  }

 private:
  Logger logger_;
  std::unique_ptr<nvinfer1::IRuntime> runtime_;
  std::unique_ptr<nvinfer1::ICudaEngine> engine_;
  std::unique_ptr<nvinfer1::IExecutionContext> context_;
  cudaStream_t stream_ = nullptr;
  std::unordered_map<std::string, Tensor> shapes_;
  std::vector<std::string> inputs_;
  std::vector<std::string> outputs_;
};

// 验证 engine 的 I/O 名称和顺序是否符合预期
void RequireNames(const std::vector<std::string>& actual, const std::vector<std::string>& expected, const char* engine) {
  if (actual != expected) {
    throw std::runtime_error(std::string(engine) + " 的 I/O 名称或顺序不符合预期");
  }
}

}  // namespace

// NativePipeline 实现类：管理各个 TensorRT engine
class NativePipeline::Impl {
 public:
  Impl(
      const std::string& backbone_path,
      const std::string& stage1_path,
      const std::string& stage2_path)
      : backbone(backbone_path), stage1(stage1_path), stage2(stage2_path) {
    ValidateStageEngines();
  }

  // 验证 engine 的 I/O 接口是否符合 CenterFusion 预期
  void ValidateStageEngines() {
    RequireNames(backbone.inputs(), {"image"}, "Backbone 输入");
    RequireNames(backbone.outputs(), {"features"}, "Backbone 输出");
    RequireNames(stage1.inputs(), {"features"}, "Stage 1 输入");
    RequireNames(stage1.outputs(), {"heatmap", "reg", "widthHeight", "depth", "rotation", "dimension", "amodal_offset"}, "Stage 1 输出");
    RequireNames(stage2.inputs(), {"features", "pc_hm"}, "Stage 2 输入");
    RequireNames(stage2.outputs(), {"depth2", "rotation2", "velocity", "nuscenes_att"}, "Stage 2 输出");
  }

  EngineRunner backbone;
  EngineRunner stage1;
  EngineRunner stage2;
};

NativePipeline::NativePipeline(
    const std::string& backbone_engine_path,
    const std::string& stage1_engine_path,
    const std::string& stage2_engine_path)
    : impl_(std::make_unique<Impl>(backbone_engine_path, stage1_engine_path, stage2_engine_path)) {}

NativePipeline::~NativePipeline() = default;

// 完整推理流程：Backbone → Stage1 → Frustum 关联 → Stage2 → 解码后处理
PipelineResult NativePipeline::Run(
    const Tensor& image,
    const Tensor& pc_dep,
    const Calibration& calibration,
    const PipelineConfig& config,
    PipelineDebugOutputs* debug_outputs) {
  const auto backbone_output = impl_->backbone->Run({{"image", &image}});
  const Tensor& features = backbone_output.at("features");

  // Stage 1 推理：检测头输出（热图、2D框、深度、朝向等）
  // 输出回传 CPU，供 Frustum 逻辑严格复现 Python 语义。
  const auto stage1_output = impl_->stage1.Run({{"features", &features}});
  const Stage1Outputs stage1 = {
      stage1_output.at("heatmap"), stage1_output.at("reg"), stage1_output.at("widthHeight"),
      stage1_output.at("depth"), stage1_output.at("rotation"), stage1_output.at("dimension"),
      stage1_output.at("amodal_offset")};
  if (debug_outputs != nullptr) {
    debug_outputs->heatmap = stage1.heatmap;
    debug_outputs->reg = stage1.reg;
    debug_outputs->width_height = stage1.width_height;
    debug_outputs->depth = stage1.depth;
    debug_outputs->rotation = stage1.rotation;
    debug_outputs->dimension = stage1.dimension;
    debug_outputs->amodal_offset = stage1.amodal_offset;
    // Frustum 与最终 decode 的候选选择规则不同，均单独导出便于比对。
    debug_outputs->frustum_proposals = DecodeProposals(stage1.heatmap, config.decode.top_k, false);
    debug_outputs->decode_proposals = DecodeProposals(stage1.heatmap, config.decode.top_k, true);
  }
  // CPU 执行 Frustum 关联：将雷达点云关联到图像检测候选框
  Tensor pc_hm = BuildFrustumHeatmap(stage1, pc_dep, calibration, config.decode);

  // Stage 2 推理：输入 features + Frustum 热图，输出精炼的深度/朝向/速度/属性
  // C++ Frustum 结果上传到 GPU，作为 Stage 2 的第二个输入。
  const auto stage2_output = impl_->stage2.Run({{"features", &features}, {"pc_hm", &pc_hm}});
  const Stage2Outputs stage2 = {
      stage2_output.at("depth2"), stage2_output.at("rotation2"),
      stage2_output.at("velocity"), stage2_output.at("nuscenes_att")};
  if (debug_outputs != nullptr) {
    debug_outputs->depth2 = stage2.depth2;
    debug_outputs->rotation2 = stage2.rotation2;
    debug_outputs->velocity = stage2.velocity;
    debug_outputs->nuscenes_att = stage2.nuscenes_att;
  }
  // 解码和后处理：生成最终 3D 检测结果
  PipelineResult result;
  result.pc_hm = std::move(pc_hm);
  result.detections = DecodeAndPostprocess(
      stage1, stage2, calibration, config.original_width, config.original_height, config.decode);
  return result;
}

}  // namespace centerfusion::trt_runtime
