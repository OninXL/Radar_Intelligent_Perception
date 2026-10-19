#pragma once

#include "centerfusion_cpu_postprocess/centerfusion_cpu_postprocess.hpp"

#include <memory>
#include <string>
#include <vector>

namespace centerfusion::trt_runtime {

struct PipelineConfig {
  DecodeConfig decode{};
  int original_width = 1600;
  int original_height = 900;
};

struct PipelineResult {
  Tensor pc_hm;
  std::vector<Detection> detections;
};

// 单个 fixture 的分段诊断输出。默认不采集，避免影响常规批量推理的内存与磁盘开销。
struct PipelineDebugOutputs {
  Tensor heatmap;
  Tensor reg;
  Tensor width_height;
  Tensor depth;
  Tensor rotation;
  Tensor dimension;
  Tensor amodal_offset;
  Tensor depth2;
  Tensor rotation2;
  Tensor velocity;
  Tensor nuscenes_att;
  std::vector<Proposal> frustum_proposals;
  std::vector<Proposal> decode_proposals;
};

// 封装 Stage 1/Stage 2 TensorRT engine 与 CPU 后处理链路。
class NativePipeline {
 public:
  NativePipeline(const std::string& stage1_engine_path, const std::string& stage2_engine_path);
  ~NativePipeline();

  NativePipeline(const NativePipeline&) = delete;
  NativePipeline& operator=(const NativePipeline&) = delete;

  // 输入 features、pc_dep、calib，返回 pc_hm 和最终检测结果。
  // debug_outputs 非空时额外复制各阶段原始输出，仅用于单样本问题定位。
  PipelineResult Run(
      const Tensor& features,
      const Tensor& pc_dep,
      const Calibration& calibration,
      const PipelineConfig& config,
      PipelineDebugOutputs* debug_outputs = nullptr);

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace centerfusion::trt_runtime
