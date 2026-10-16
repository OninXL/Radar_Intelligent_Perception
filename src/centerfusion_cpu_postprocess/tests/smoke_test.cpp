#include "centerfusion_cpu_postprocess/centerfusion_cpu_postprocess.hpp"

#include <cassert>
#include <cmath>
#include <iostream>

namespace {

centerfusion::Tensor MakeTensor(int channels, int height, int width) {
  return centerfusion::Tensor(channels, height, width);
}

}  // namespace

int main() {
  constexpr int kHeight = 8;
  constexpr int kWidth = 10;
  constexpr int kY = 3;
  constexpr int kX = 4;
  // 构造一个只有单个目标峰值的最小输入。
  centerfusion::Tensor heatmap = MakeTensor(1, kHeight, kWidth);
  centerfusion::Tensor reg = MakeTensor(2, kHeight, kWidth);
  centerfusion::Tensor width_height = MakeTensor(2, kHeight, kWidth);
  centerfusion::Tensor depth = MakeTensor(1, kHeight, kWidth);
  centerfusion::Tensor rotation = MakeTensor(8, kHeight, kWidth);
  centerfusion::Tensor dimension = MakeTensor(3, kHeight, kWidth);
  centerfusion::Tensor amodal_offset = MakeTensor(2, kHeight, kWidth);
  centerfusion::Tensor depth2 = MakeTensor(1, kHeight, kWidth);
  centerfusion::Tensor rotation2 = MakeTensor(8, kHeight, kWidth);
  centerfusion::Tensor velocity = MakeTensor(3, kHeight, kWidth);
  centerfusion::Tensor attributes = MakeTensor(8, kHeight, kWidth);
  centerfusion::Tensor pc_dep = MakeTensor(3, kHeight, kWidth);

  heatmap.At(0, kY, kX) = 0.9F;
  width_height.At(0, kY, kX) = 4.0F;
  width_height.At(1, kY, kX) = 2.0F;
  depth.At(0, kY, kX) = 10.0F;
  depth2.At(0, kY, kX) = 12.0F;
  dimension.At(0, kY, kX) = 1.5F;
  dimension.At(1, kY, kX) = 2.0F;
  dimension.At(2, kY, kX) = 4.0F;
  rotation.At(1, kY, kX) = 1.0F;
  rotation.At(3, kY, kX) = 1.0F;
  rotation2.At(1, kY, kX) = 1.0F;
  rotation2.At(3, kY, kX) = 1.0F;
  velocity.At(0, kY, kX) = 3.0F;
  velocity.At(2, kY, kX) = 4.0F;
  pc_dep.At(0, kY, kX) = 9.5F;
  pc_dep.At(1, kY, kX) = 1.0F;
  pc_dep.At(2, kY, kX) = 2.0F;

  const centerfusion::Stage1Outputs stage1 = {
      heatmap, reg, width_height, depth, rotation, dimension, amodal_offset};
  const centerfusion::Stage2Outputs stage2 = {depth2, rotation2, velocity, attributes};
  const centerfusion::Calibration calibration = {
      {100.0F, 0.0F, 5.0F, 0.0F, 0.0F, 100.0F, 4.0F, 0.0F, 0.0F, 0.0F, 1.0F, 0.0F}};
  const centerfusion::DecodeConfig config = {1, kHeight, kWidth, 60.0F, false};

  // 验证 NMS/top-K 能找到设定的峰值。
  const auto proposals = centerfusion::DecodeProposals(heatmap, 1, true);
  assert(proposals.size() == 1);
  assert(proposals[0].x == kX && proposals[0].y == kY);

  // 验证雷达点被 Frustum 关联并写入 pc_hm。
  const centerfusion::Tensor pc_hm = centerfusion::BuildFrustumHeatmap(stage1, pc_dep, calibration, config);
  bool has_associated_point = false;
  for (float value : pc_hm.values) {
    has_associated_point = has_associated_point || value != 0.0F;
  }
  assert(has_associated_point);

  // 验证 Stage 2 输出能生成最终 3D 检测结果。
  const auto detections = centerfusion::DecodeAndPostprocess(stage1, stage2, calibration, 80, 64, config);
  assert(detections.size() == 1);
  assert(detections[0].class_id == 1);
  assert(std::abs(detections[0].score - 0.9F) < 1e-6F);
  assert(std::abs(detections[0].depth - 12.0F) < 1e-6F);
  assert(std::isfinite(detections[0].location[0]));
  assert(std::isfinite(detections[0].yaw));
  std::cout << "centerfusion_cpu_postprocess smoke test passed\n";
  return 0;
}
