#pragma once

#include <array>
#include <cstddef>
#include <vector>

namespace centerfusion {

// 连续 float32 NCHW 张量；当前基线仅支持 batch=1。
struct Tensor {
  int channels = 0;
  int height = 0;
  int width = 0;
  std::vector<float> values;

  Tensor() = default;
  Tensor(int channels_, int height_, int width_);

  float& At(int channel, int y, int x);
  float At(int channel, int y, int x) const;
  std::size_t Size() const;
};

struct Calibration {
  // 行优先存储的 3x4 相机投影矩阵。
  std::array<float, 12> projection{};
};

struct DecodeConfig {
  int top_k = 100;
  int output_height = 112;
  int output_width = 200;
  float max_pc_distance = 60.0F;
  bool norm_2d = false;
};

struct Stage1Outputs {
  const Tensor& heatmap;
  const Tensor& reg;
  const Tensor& width_height;
  const Tensor& depth;
  const Tensor& rotation;
  const Tensor& dimension;
  const Tensor& amodal_offset;
};

struct Stage2Outputs {
  const Tensor& depth2;
  const Tensor& rotation2;
  const Tensor& velocity;
  const Tensor& nuscenes_att;
};

struct Proposal {
  float score = 0.0F;
  int class_id = 0;  // 从零开始，与 heatmap 通道一致。
  int x = 0;
  int y = 0;
  int index = 0;
};

struct Detection {
  float score = 0.0F;
  int class_id = 0;  // 从一开始，与 CenterFusion postProcess 输出一致。
  std::array<float, 2> center{};
  std::array<float, 4> bbox{};
  std::array<float, 3> dimension{};  // [高度, 宽度, 长度]
  std::array<float, 2> amodal_offset{};
  std::array<float, 8> attribute_logits{};
  std::array<float, 3> velocity{};
  float depth = 0.0F;
  float alpha = 0.0F;
  std::array<float, 3> location{};
  float yaw = 0.0F;
  std::array<std::array<float, 3>, 8> bbox3d{};
};

// 单层 heatmap 的 3x3 NMS 与 top-K 候选提取。
std::vector<Proposal> DecodeProposals(const Tensor& heatmap, int top_k, bool apply_nms);

// 对应 getPcFrustumHeatmap；输出与 pc_dep 具有相同形状。
Tensor BuildFrustumHeatmap(
    const Stage1Outputs& stage1,
    const Tensor& pc_dep,
    const Calibration& calibration,
    const DecodeConfig& config);

// 对应 Middle Fusion 的 fusionDecode 和 postProcess。
// original_width/original_height 是原始相机图像尺寸。
std::vector<Detection> DecodeAndPostprocess(
    const Stage1Outputs& stage1,
    const Stage2Outputs& stage2,
    const Calibration& calibration,
    int original_width,
    int original_height,
    const DecodeConfig& config);

}  // namespace centerfusion
