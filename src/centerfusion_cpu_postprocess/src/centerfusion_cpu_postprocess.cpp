#include "centerfusion_cpu_postprocess/centerfusion_cpu_postprocess.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace centerfusion {
namespace {

// 切片范围结构（用于数组索引）
struct Slice {
  int start = 0;
  int stop = 0;
};

// 条件检查，不满足则抛异常
void Require(bool condition, const char* message) {
  if (!condition) {
    throw std::invalid_argument(message);
  }
}

// 检查两个 Tensor 的空间尺寸（高、宽）是否一致
void RequireSameSpatialShape(const Tensor& first, const Tensor& second, const char* name) {
  Require(first.height == second.height && first.width == second.width, name);
}

// Python 风格切片：支持负索引，自动截断到有效范围
Slice PythonSlice(int start, int stop, int size) {
  if (start < 0) {
    start += size;
  }
  if (stop < 0) {
    stop += size;
  }
  start = std::clamp(start, 0, size);
  stop = std::clamp(stop, 0, size);
  if (stop < start) {
    stop = start;
  }
  return {start, stop};
}

// 候选框排序规则：按分数降序，分数相同则按类别ID和索引升序
bool ProposalOrder(const Proposal& left, const Proposal& right) {
  if (left.score != right.score) {
    return left.score > right.score;
  }
  if (left.class_id != right.class_id) {
    return left.class_id < right.class_id;
  }
  return left.index < right.index;
}

// 从 Tensor 中采样指定通道在候选框位置的值
float Sample(const Tensor& tensor, int channel, const Proposal& proposal) {
  return tensor.At(channel, proposal.y, proposal.x);
}

// 将角度归一化到 [-π, π] 区间
float WrapAngle(float angle) {
  constexpr float kPi = 3.14159265358979323846F;
  while (angle > kPi) {
    angle -= 2.0F * kPi;
  }
  while (angle < -kPi) {
    angle += 2.0F * kPi;
  }
  return angle;
}

// 从 rotation 头解码观察角 alpha（8通道：2个bin的分类 + sin/cos回归）
float AlphaFromRotation(const Tensor& rotation, const Proposal& proposal) {
  constexpr float kHalfPi = 1.57079632679489661923F;
  Require(rotation.channels == 8, "rotation must have eight channels");
  // 选择置信度更高的 bin，用其 sin/cos 回归值计算角度
  if (Sample(rotation, 1, proposal) > Sample(rotation, 5, proposal)) {
    return std::atan2(Sample(rotation, 2, proposal), Sample(rotation, 3, proposal)) - kHalfPi;
  }
  return std::atan2(Sample(rotation, 6, proposal), Sample(rotation, 7, proposal)) + kHalfPi;
}

// 计算3D框的8个角点（物体坐标系，底面中心为原点）
std::array<std::array<float, 3>, 8> BoxCorners(
    const std::array<float, 3>& dimension,
    float yaw) {
  // CenterFusion 尺寸顺序固定为 [高度, 宽度, 长度]
  const float height = dimension[0];
  const float width = dimension[1];
  const float length = dimension[2];
  const float cosine = std::cos(yaw);
  const float sine = std::sin(yaw);
  std::array<std::array<float, 3>, 8> corners{};
  for (int index = 0; index < 8; ++index) {
    // 底面4个角 + 顶面4个角
    float x = 0.5F * length;
    float y = index >= 4 ? -height : 0.0F;
    float z = 0.5F * width;
    if (index == 2 || index == 3 || index == 6 || index == 7) {
      x = -x;
    }
    if (index == 1 || index == 2 || index == 5 || index == 6) {
      z = -z;
    }
    // 旋转变换到世界坐标系
    corners[index] = {cosine * x + sine * z, y, -sine * x + cosine * z};
  }
  return corners;
}

// 计算 Frustum 关联的深度阈值（根据3D框在深度方向的跨度）
float DistanceThreshold(
    const Calibration& calibration,
    const std::array<float, 2>& center,
    const std::array<float, 3>& dimension,
    float alpha) {
  const float camera_cx = calibration.projection[2];
  const float focal_x = calibration.projection[0];
  // 将观察角转换为全局朝向角
  const float yaw = WrapAngle(alpha + std::atan2(center[0] - camera_cx, focal_x));
  const auto corners = BoxCorners(dimension, yaw);
  float min_z = std::numeric_limits<float>::infinity();
  float max_z = -std::numeric_limits<float>::infinity();
  // 找到3D框所有角点在深度方向的最大跨度
  for (const auto& corner : corners) {
    min_z = std::min(min_z, corner[2]);
    max_z = std::max(max_z, corner[2]);
  }
  // 阈值为深度方向跨度的一半（原实现可能存在bug，在此先保留原实现）
  return max_z - min_z / 2.0F;
}

// 将输出特征图坐标映射回原图像坐标（逆仿射变换）
std::array<float, 2> OutputToImage(
    const std::array<float, 2>& point,
    int original_width,
    int original_height,
    const DecodeConfig& config) {
  // 对应无旋转、无平移数据预处理下的逆仿射变换
  const float scale = static_cast<float>(std::max(original_width, original_height));
  const float factor = scale / static_cast<float>(config.output_width);
  return {
      (point[0] - static_cast<float>(config.output_width) / 2.0F) * factor +
          static_cast<float>(original_width) / 2.0F,
      (point[1] - static_cast<float>(config.output_height) / 2.0F) * factor +
          static_cast<float>(original_height) / 2.0F,
  };
}

// 验证 Stage1 各输出头的通道数和空间尺寸
void ValidateStage1(const Stage1Outputs& stage1) {
  Require(stage1.heatmap.channels > 0, "heatmap must have at least one class");
  Require(stage1.reg.channels == 2, "reg must have two channels");
  Require(stage1.width_height.channels == 2, "width_height must have two channels");
  Require(stage1.depth.channels == 1, "depth must have one channel");
  Require(stage1.rotation.channels == 8, "rotation must have eight channels");
  Require(stage1.dimension.channels == 3, "dimension must have three channels");
  Require(stage1.amodal_offset.channels == 2, "amodal_offset must have two channels");
  for (const Tensor* tensor : {&stage1.reg, &stage1.width_height, &stage1.depth,
                               &stage1.rotation, &stage1.dimension, &stage1.amodal_offset}) {
    RequireSameSpatialShape(stage1.heatmap, *tensor, "stage1 tensor dimensions differ");
  }
}

}  // namespace

// Tensor 构造函数：创建指定形状的张量并初始化为0
Tensor::Tensor(int channels_, int height_, int width_)
    : channels(channels_), height(height_), width(width_),
      values(static_cast<std::size_t>(channels_) * height_ * width_, 0.0F) {
  Require(channels_ > 0 && height_ > 0 && width_ > 0, "tensor dimensions must be positive");
}

// 访问 Tensor 指定位置的元素（可修改）
float& Tensor::At(int channel, int y, int x) {
  return values.at((static_cast<std::size_t>(channel) * height + y) * width + x);
}

// 访问 Tensor 指定位置的元素（只读）
float Tensor::At(int channel, int y, int x) const {
  return values.at((static_cast<std::size_t>(channel) * height + y) * width + x);
}

// 返回 Tensor 元素总数
std::size_t Tensor::Size() const {
  return values.size();
}

// 从热图中解码候选框：支持 NMS 和 Top-K 筛选
std::vector<Proposal> DecodeProposals(const Tensor& heatmap, int top_k, bool apply_nms) {
  Require(top_k > 0, "top_k must be positive");
  const int cells = heatmap.height * heatmap.width;
  Require(top_k <= cells, "top_k cannot exceed heatmap area");

  std::vector<Proposal> all_candidates;
  all_candidates.reserve(static_cast<std::size_t>(heatmap.channels) * top_k);
  for (int class_id = 0; class_id < heatmap.channels; ++class_id) {
    // 先从每个类别选 K 个候选，再做全类别 top-K
    std::vector<Proposal> per_class;
    per_class.reserve(cells);
    for (int y = 0; y < heatmap.height; ++y) {
      for (int x = 0; x < heatmap.width; ++x) {
        const float score = heatmap.At(class_id, y, x);
        bool keep = true;
        if (apply_nms) {
          // fusionDecode 使用 3x3 max-pooling 保留局部峰值
          float local_max = -std::numeric_limits<float>::infinity();
          for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
              const int neighbor_y = y + dy;
              const int neighbor_x = x + dx;
              if (neighbor_y >= 0 && neighbor_y < heatmap.height && neighbor_x >= 0 && neighbor_x < heatmap.width) {
                local_max = std::max(local_max, heatmap.At(class_id, neighbor_y, neighbor_x));
              }
            }
          }
          // 只保留局部最大值点
          keep = local_max == score;
        }
        per_class.push_back({keep ? score : 0.0F, class_id, x, y, y * heatmap.width + x});
      }
    }
    // 每个类别排序后取 Top-K
    std::sort(per_class.begin(), per_class.end(), ProposalOrder);
    all_candidates.insert(all_candidates.end(), per_class.begin(), per_class.begin() + top_k);
  }
  // 全类别再次排序取 Top-K
  std::sort(all_candidates.begin(), all_candidates.end(), ProposalOrder);
  all_candidates.resize(top_k);
  return all_candidates;
}

// 构建 Frustum 关联热图：将雷达点云关联到图像检测候选框
Tensor BuildFrustumHeatmap(
    const Stage1Outputs& stage1,
    const Tensor& pc_dep,
    const Calibration& calibration,
    const DecodeConfig& config) {
  ValidateStage1(stage1);
  Require(pc_dep.channels == 1 || pc_dep.channels == 3, "pc_dep must contain depth or depth/vx/vz");
  RequireSameSpatialShape(stage1.heatmap, pc_dep, "pc_dep dimensions differ from stage1");
  // Frustum 直接对原始 heatmap 取 top-K，不进行 NMS
  const auto proposals = DecodeProposals(stage1.heatmap, config.top_k, false);
  Tensor pc_hm(pc_dep.channels, pc_dep.height, pc_dep.width);

  for (const Proposal& proposal : proposals) {
    // 用 Stage 1 的框、深度、尺寸和朝向筛选当前 proposal 的雷达 ROI
    const float center_x = static_cast<float>(proposal.x) + 0.5F;
    const float center_y = static_cast<float>(proposal.y) + 0.5F;
    const float width = std::max(0.0F, Sample(stage1.width_height, 0, proposal));
    const float height = std::max(0.0F, Sample(stage1.width_height, 1, proposal));
    // 计算2D边界框
    const std::array<float, 4> bbox = {
        center_x - width / 2.0F, center_y - height / 2.0F,
        center_x + width / 2.0F, center_y + height / 2.0F,
    };
    const std::array<float, 2> center = {(bbox[0] + bbox[2]) / 2.0F, (bbox[1] + bbox[3]) / 2.0F};
    const std::array<float, 3> dimension = {
        Sample(stage1.dimension, 0, proposal),
        Sample(stage1.dimension, 1, proposal),
        Sample(stage1.dimension, 2, proposal),
    };
    const float depth = Sample(stage1.depth, 0, proposal);
    // 计算深度关联阈值
    const float threshold = DistanceThreshold(calibration, center, dimension, AlphaFromRotation(stage1.rotation, proposal));

    // 在2D框范围内搜索雷达点
    const int x1 = static_cast<int>(std::floor(bbox[0]));
    const int y1 = static_cast<int>(std::floor(bbox[1]));
    const int x2 = static_cast<int>(std::ceil(bbox[2]));
    const int y2 = static_cast<int>(std::ceil(bbox[3]));
    const Slice read_y = PythonSlice(y1, y2 + 1, pc_dep.height);
    const Slice read_x = PythonSlice(x1, x2 + 1, pc_dep.width);

    bool found = false;
    float best_depth = std::numeric_limits<float>::infinity();
    float best_vx = 0.0F;
    float best_vz = 0.0F;
    // 在 ROI 内寻找深度阈值范围内最近的雷达点
    for (int y = read_y.start; y < read_y.stop; ++y) {
      for (int x = read_x.start; x < read_x.stop; ++x) {
        const float point_depth = pc_dep.At(0, y, x);
        // 只考虑非零且深度在阈值范围内的点
        if (point_depth == 0.0F || point_depth >= depth + threshold || point_depth <= std::max(0.0F, depth - threshold)) {
          continue;
        }
        if (point_depth < best_depth) {
          // 选择深度阈值内最近的一个雷达点
          found = true;
          best_depth = point_depth;
          if (pc_dep.channels == 3) {
            best_vx = pc_dep.At(1, y, x);
            best_vz = pc_dep.At(2, y, x);
          }
        }
      }
    }
    if (!found) {
      continue;
    }

    // 将关联的雷达点写入 pc_hm 的中心 30% 区域
    const float width_interval = 0.3F * width;
    const float height_interval = 0.3F * height;
    const int write_x1 = static_cast<int>(center[0] - width_interval / 2.0F);
    const int write_x2 = static_cast<int>(center[0] + width_interval / 2.0F);
    const int write_y1 = static_cast<int>(center[1] - height_interval / 2.0F);
    const int write_y2 = static_cast<int>(center[1] + height_interval / 2.0F);
    const Slice write_y = PythonSlice(write_y1, write_y2 + 1, pc_hm.height);
    // x 方向切片终点为 w_max + 2，保证包含右边界像素
    const Slice write_x = PythonSlice(write_x1, write_x2 + 2, pc_hm.width);
    for (int y = write_y.start; y < write_y.stop; ++y) {
      for (int x = write_x.start; x < write_x.stop; ++x) {
        pc_hm.At(0, y, x) = best_depth / config.max_pc_distance;
        if (pc_hm.channels == 3) {
          pc_hm.At(1, y, x) = best_vx;
          pc_hm.At(2, y, x) = best_vz;
        }
      }
    }
    // 按候选顺序写入；重叠区域由后面的候选覆盖
  }
  return pc_hm;
}

// 解码并后处理：将 Stage1&2 输出转换为最终检测结果
std::vector<Detection> DecodeAndPostprocess(
    const Stage1Outputs& stage1,
    const Stage2Outputs& stage2,
    const Calibration& calibration,
    int original_width,
    int original_height,
    const DecodeConfig& config) {
  ValidateStage1(stage1);
  Require(stage2.depth2.channels == 1 && stage2.rotation2.channels == 8 && stage2.velocity.channels == 3 &&
              stage2.nuscenes_att.channels == 8,
          "stage2 tensor channel counts differ from CenterFusion");
  for (const Tensor* tensor : {&stage2.depth2, &stage2.rotation2, &stage2.velocity, &stage2.nuscenes_att}) {
    RequireSameSpatialShape(stage1.heatmap, *tensor, "stage2 tensor dimensions differ from stage1");
  }
  Require(stage1.heatmap.height == config.output_height && stage1.heatmap.width == config.output_width,
          "config output shape differs from tensors");

  // 最终 decode 使用 NMS 后的 Stage 1 proposal
  const auto proposals = DecodeProposals(stage1.heatmap, config.top_k, true);
  std::vector<Detection> detections;
  detections.reserve(proposals.size());
  for (const Proposal& proposal : proposals) {
    // 2D 框和尺寸来自 Stage 1；深度、朝向和速度来自 Stage 2
    const float base_x = static_cast<float>(proposal.x);
    const float base_y = static_cast<float>(proposal.y);
    const float reg_x = Sample(stage1.reg, 0, proposal);
    const float reg_y = Sample(stage1.reg, 1, proposal);
    float width = std::max(0.0F, Sample(stage1.width_height, 0, proposal));
    float height = std::max(0.0F, Sample(stage1.width_height, 1, proposal));
    // 如果开启了归一化，反归一化到像素尺度
    if (config.norm_2d) {
      width *= static_cast<float>(config.output_width);
      height *= static_cast<float>(config.output_height);
    }

    Detection detection;
    detection.score = proposal.score;
    detection.class_id = proposal.class_id + 1;  // 类别ID从1开始
    detection.dimension = {
        Sample(stage1.dimension, 0, proposal),
        Sample(stage1.dimension, 1, proposal),
        Sample(stage1.dimension, 2, proposal),
    };
    detection.amodal_offset = {
        Sample(stage1.amodal_offset, 0, proposal),
        Sample(stage1.amodal_offset, 1, proposal),
    };
    if (config.norm_2d) {
      detection.amodal_offset[0] *= static_cast<float>(config.output_width);
      detection.amodal_offset[1] *= static_cast<float>(config.output_height);
    }
    // 深度、速度和属性来自 Stage2
    detection.depth = Sample(stage2.depth2, 0, proposal);
    for (int channel = 0; channel < 3; ++channel) {
      detection.velocity[channel] = Sample(stage2.velocity, channel, proposal);
    }
    for (int channel = 0; channel < 8; ++channel) {
      detection.attribute_logits[channel] = Sample(stage2.nuscenes_att, channel, proposal);
    }

    // 计算2D框中心和3D投影中心
    const float bbox_center_x = base_x + reg_x;
    const float bbox_center_y = base_y + reg_y;
    const std::array<float, 2> decoded_center = {base_x, base_y};
    const std::array<float, 2> amodal_center = {
        decoded_center[0] + detection.amodal_offset[0],
        decoded_center[1] + detection.amodal_offset[1],
    };
    // 3D中心使用 amodal_offset 映射到原图
    detection.center = OutputToImage(amodal_center, original_width, original_height, config);
    // reg 只修正 2D bbox 中心；3D 投影中心使用 amodal offset
    const std::array<float, 2> bbox_top_left = OutputToImage(
        {bbox_center_x - width / 2.0F, bbox_center_y - height / 2.0F}, original_width, original_height, config);
    const std::array<float, 2> bbox_bottom_right = OutputToImage(
        {bbox_center_x + width / 2.0F, bbox_center_y + height / 2.0F}, original_width, original_height, config);
    detection.bbox = {bbox_top_left[0], bbox_top_left[1], bbox_bottom_right[0], bbox_bottom_right[1]};

    // 解码观察角和3D位置
    detection.alpha = AlphaFromRotation(stage2.rotation2, proposal);
    // 将图像中心和深度反投影到相机坐标系
    const float z = detection.depth - calibration.projection[11];
    detection.location[0] =
        (detection.center[0] * detection.depth - calibration.projection[3] - calibration.projection[2] * z) /
        calibration.projection[0];
    detection.location[1] =
        (detection.center[1] * detection.depth - calibration.projection[7] - calibration.projection[6] * z) /
        calibration.projection[5];
    detection.location[2] = z;
    // 3D框底面中心在物体中间，需上移半个高度
    detection.location[1] += detection.dimension[0] / 2.0F;
    // 计算全局朝向角 yaw
    detection.yaw = WrapAngle(detection.alpha + std::atan2(
        detection.center[0] - calibration.projection[2], calibration.projection[0]));

    // 根据 yaw 重新计算速度方向
    const float speed = std::hypot(detection.velocity[0], detection.velocity[2]);
    // 保留速度大小，并按最终 yaw 重定向 x/z 分量
    detection.velocity[0] = std::cos(detection.yaw) * speed;
    detection.velocity[2] = -std::sin(detection.yaw) * speed;
    // 计算3D框的8个角点
    detection.bbox3d = BoxCorners(detection.dimension, detection.yaw);
    for (auto& corner : detection.bbox3d) {
      corner[0] += detection.location[0];
      corner[1] += detection.location[1];
      corner[2] += detection.location[2];
    }
    // 如果尺寸无效，将角点置零
    if (detection.dimension[0] <= 0.0F || detection.dimension[1] <= 0.0F || detection.dimension[2] <= 0.0F) {
      for (auto& corner : detection.bbox3d) {
        corner = {0.0F, 0.0F, 0.0F};
      }
    }
    detections.push_back(detection);
  }
  return detections;
}

}  // namespace centerfusion
