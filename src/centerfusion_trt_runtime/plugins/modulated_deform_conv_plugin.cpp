#include "modulated_deform_conv_plugin.hpp"

#include <cstring>
#include <iostream>
#include <mutex>

namespace centerfusion::trt_runtime::plugins {

namespace {
constexpr const char* kPluginName = "ModulatedDeformConv";
constexpr const char* kPluginVersion = "1";
constexpr const char* kPluginNamespace = "";

std::mutex g_cublas_mutex;
cublasHandle_t g_cublas_handle = nullptr;

bool ValidateCounts(int32_t nb_inputs, int32_t nb_outputs) {
  return nb_inputs == 5 && nb_outputs == 1;
}
}  // namespace

// ModulatedDeformConvPlugin 构造函数
// V3 把参数统一放在 PluginFieldCollection 中传入
ModulatedDeformConvPlugin::ModulatedDeformConvPlugin(
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int pad_h, int pad_w,
    int dilation_h, int dilation_w,
    int groups,
    int offset_groups)
    : kernel_h_(kernel_h),
      kernel_w_(kernel_w),
      stride_h_(stride_h),
      stride_w_(stride_w),
      pad_h_(pad_h),
      pad_w_(pad_w),
      dilation_h_(dilation_h),
      dilation_w_(dilation_w),
      groups_(groups),
      offset_groups_(offset_groups) {
  InitializeSerializationFields();
}

// ModulatedDeformConvPlugin 拷贝构造函数
ModulatedDeformConvPlugin::ModulatedDeformConvPlugin(
    const ModulatedDeformConvPlugin& other)
    : kernel_h_(other.kernel_h_),
      kernel_w_(other.kernel_w_),
      stride_h_(other.stride_h_),
      stride_w_(other.stride_w_),
      pad_h_(other.pad_h_),
      pad_w_(other.pad_w_),
      dilation_h_(other.dilation_h_),
      dilation_w_(other.dilation_w_),
      groups_(other.groups_),
      offset_groups_(other.offset_groups_) {
  InitializeSerializationFields();
}

// 分阶段获取不同的 IPluginCapability 接口
nvinfer1::IPluginCapability* ModulatedDeformConvPlugin::getCapabilityInterface(
    nvinfer1::PluginCapabilityType type) noexcept {
  switch (type) {
    case nvinfer1::PluginCapabilityType::kCORE:
      return static_cast<nvinfer1::IPluginV3OneCore*>(this);
    case nvinfer1::PluginCapabilityType::kBUILD:
      return static_cast<nvinfer1::IPluginV3OneBuild*>(this);
    case nvinfer1::PluginCapabilityType::kRUNTIME:
      return static_cast<nvinfer1::IPluginV3OneRuntime*>(this);
  }
  return nullptr;
}

nvinfer1::IPluginV3* ModulatedDeformConvPlugin::clone() noexcept {
  return new ModulatedDeformConvPlugin(*this);
}

const char* ModulatedDeformConvPlugin::getPluginName() const noexcept {
  return kPluginName;
}

const char* ModulatedDeformConvPlugin::getPluginVersion() const noexcept {
  return kPluginVersion;
}

const char* ModulatedDeformConvPlugin::getPluginNamespace() const noexcept {
  return kPluginNamespace;
}

int32_t ModulatedDeformConvPlugin::getNbOutputs() const noexcept {
  return 1; // DCN 只有一个输出 tensor
}

int32_t ModulatedDeformConvPlugin::configurePlugin(
    const nvinfer1::DynamicPluginTensorDesc* in,
    int32_t nb_inputs,
    const nvinfer1::DynamicPluginTensorDesc* out,
    int32_t nb_outputs) noexcept {
  (void) in;
  (void) out;
  return ValidateCounts(nb_inputs, nb_outputs) ? 0 : 1;
}

// 独立接口：获取输出数据类型
int32_t ModulatedDeformConvPlugin::getOutputDataTypes(
    nvinfer1::DataType* output_types,
    int32_t nb_outputs,
    const nvinfer1::DataType* input_types,
    int32_t nb_inputs) const noexcept {
  if (!ValidateCounts(nb_inputs, nb_outputs) || output_types == nullptr || input_types == nullptr) {
    return 1;
  }
  output_types[0] = nvinfer1::DataType::kFLOAT;
  return 0;
}

// 独立接口：获取输出形状
int32_t ModulatedDeformConvPlugin::getOutputShapes(
    const nvinfer1::DimsExprs* inputs,
    int32_t nb_inputs,
    const nvinfer1::DimsExprs* shape_inputs,
    int32_t nb_shape_inputs,
    nvinfer1::DimsExprs* outputs,
    int32_t nb_outputs,
    nvinfer1::IExprBuilder& expr_builder) noexcept {
  (void) shape_inputs;
  (void) nb_shape_inputs;
  (void) expr_builder;
  if (!ValidateCounts(nb_inputs, nb_outputs) || inputs == nullptr || outputs == nullptr) return 1;

  nvinfer1::DimsExprs& output = outputs[0];
  output.nbDims = 4;
  output.d[0] = inputs[0].d[0];  // N (batch size)
  output.d[1] = inputs[3].d[0];  // C_out (从 weight 获取)
  output.d[2] = inputs[1].d[2];  // H_out (从 offset 获取)
  output.d[3] = inputs[1].d[3];  // W_out (从 offset 获取)
  return 0;
}

// 独立接口：检查支持的格式组合
bool ModulatedDeformConvPlugin::supportsFormatCombination(
    int32_t pos,
    const nvinfer1::DynamicPluginTensorDesc* in_out,
    int32_t nb_inputs,
    int32_t nb_outputs) noexcept {
  if (!ValidateCounts(nb_inputs, nb_outputs) || pos < 0 || pos >= nb_inputs + nb_outputs) return false;
  const nvinfer1::PluginTensorDesc& desc = in_out[pos].desc;
  return desc.type == nvinfer1::DataType::kFLOAT &&
      desc.format == nvinfer1::TensorFormat::kLINEAR;
}

// 独立接口：计算工作空间大小
size_t ModulatedDeformConvPlugin::getWorkspaceSize(
    const nvinfer1::DynamicPluginTensorDesc* inputs,
    int32_t nb_inputs,
    const nvinfer1::DynamicPluginTensorDesc* outputs,
    int32_t nb_outputs) const noexcept {
  if (!ValidateCounts(nb_inputs, nb_outputs) || inputs == nullptr || outputs == nullptr) return 0;
  const nvinfer1::Dims& input_dims = inputs[0].desc.dims;
  const nvinfer1::Dims& output_dims = outputs[0].desc.dims;
  if (input_dims.nbDims != 4 || output_dims.nbDims != 4) return 0;
  const size_t batch = static_cast<size_t>(input_dims.d[0]);
  const size_t channels = static_cast<size_t>(input_dims.d[1]);
  const size_t output_elements =
      static_cast<size_t>(output_dims.d[2]) * static_cast<size_t>(output_dims.d[3]);
  return batch * channels * kernel_h_ * kernel_w_ * output_elements * sizeof(float);
}

// 独立接口：检查输入输出形状是否符合要求
int32_t ModulatedDeformConvPlugin::onShapeChange(
    const nvinfer1::PluginTensorDesc* in,
    int32_t nb_inputs,
    const nvinfer1::PluginTensorDesc* out,
    int32_t nb_outputs) noexcept {
  if (!ValidateCounts(nb_inputs, nb_outputs) || in == nullptr || out == nullptr) return 1;
  return in[0].dims.nbDims == 4 && out[0].dims.nbDims == 4 ? 0 : 1;
}

// 推理计算函数，算子执行入口
int32_t ModulatedDeformConvPlugin::enqueue(
    const nvinfer1::PluginTensorDesc* input_desc,
    const nvinfer1::PluginTensorDesc* output_desc,
    const void* const* inputs,
    void* const* outputs,
    void* workspace,
    cudaStream_t stream) noexcept {
  const nvinfer1::Dims& input_dims = input_desc[0].dims;
  const nvinfer1::Dims& output_dims = output_desc[0].dims;
  const int batch = input_dims.d[0];
  const int in_channels = input_dims.d[1];
  const int in_height = input_dims.d[2];
  const int in_width = input_dims.d[3];
  const int out_channels = output_dims.d[1];
  const int out_height = output_dims.d[2];
  const int out_width = output_dims.d[3];

  if (batch != 1 || kernel_h_ != 3 || kernel_w_ != 3 || stride_h_ != 1 || stride_w_ != 1 ||
      pad_h_ != 1 || pad_w_ != 1 || dilation_h_ != 1 || dilation_w_ != 1 || groups_ != 1 ||
      offset_groups_ != 1) {
    std::cerr << "[DCN Plugin] Unsupported parameters" << std::endl;
    return 1;
  }

  std::lock_guard<std::mutex> lock(g_cublas_mutex);
  if (g_cublas_handle == nullptr) {
    if (cublasCreate(&g_cublas_handle) != CUBLAS_STATUS_SUCCESS ||
        cublasSetMathMode(g_cublas_handle, CUBLAS_PEDANTIC_MATH) != CUBLAS_STATUS_SUCCESS) {
      g_cublas_handle = nullptr;
      std::cerr << "[DCN Plugin] Unable to initialize cuBLAS" << std::endl;
      return 1;
    }
  }
  if (cublasSetStream(g_cublas_handle, stream) != CUBLAS_STATUS_SUCCESS) {
    std::cerr << "[DCN Plugin] cublasSetStream failed" << std::endl;
    return 1;
  }

  extern bool modulated_deform_conv_cuda_forward(
      const float* input, const float* weight, const float* bias, const float* offset,
      const float* mask, float* output, void* workspace, int batch, int in_channels,
      int in_height, int in_width, int out_channels, int out_height, int out_width,
      int kernel_h, int kernel_w, int stride_h, int stride_w, int pad_h, int pad_w,
      int dilation_h, int dilation_w, int groups, int offset_groups,
      cublasHandle_t cublas_handle, cudaStream_t stream);

  return modulated_deform_conv_cuda_forward(
      static_cast<const float*>(inputs[0]), static_cast<const float*>(inputs[3]),
      static_cast<const float*>(inputs[4]), static_cast<const float*>(inputs[1]),
      static_cast<const float*>(inputs[2]), static_cast<float*>(outputs[0]), workspace, batch,
      in_channels, in_height, in_width, out_channels, out_height, out_width, kernel_h_, kernel_w_,
      stride_h_, stride_w_, pad_h_, pad_w_, dilation_h_, dilation_w_, groups_, offset_groups_,
      g_cublas_handle, stream)
      ? 0
      : 1;
}

nvinfer1::IPluginV3* ModulatedDeformConvPlugin::attachToContext(
    nvinfer1::IPluginResourceContext* context) noexcept {
  (void) context;
  return clone();
}

const nvinfer1::PluginFieldCollection* ModulatedDeformConvPlugin::getFieldsToSerialize() noexcept {
  return &serialization_field_collection_;
}

// 初始化序列化字段集合
void ModulatedDeformConvPlugin::InitializeSerializationFields() {
  serialization_fields_ = {
      {"kernel_h", &kernel_h_, nvinfer1::PluginFieldType::kINT32, 1},
      {"kernel_w", &kernel_w_, nvinfer1::PluginFieldType::kINT32, 1},
      {"stride_h", &stride_h_, nvinfer1::PluginFieldType::kINT32, 1},
      {"stride_w", &stride_w_, nvinfer1::PluginFieldType::kINT32, 1},
      {"pad_h", &pad_h_, nvinfer1::PluginFieldType::kINT32, 1},
      {"pad_w", &pad_w_, nvinfer1::PluginFieldType::kINT32, 1},
      {"dilation_h", &dilation_h_, nvinfer1::PluginFieldType::kINT32, 1},
      {"dilation_w", &dilation_w_, nvinfer1::PluginFieldType::kINT32, 1},
      {"groups", &groups_, nvinfer1::PluginFieldType::kINT32, 1},
      {"offset_groups", &offset_groups_, nvinfer1::PluginFieldType::kINT32, 1},
  };
  // 自动绑定字段集合到 PluginFieldCollection
  serialization_field_collection_.nbFields = static_cast<int32_t>(serialization_fields_.size());
  serialization_field_collection_.fields = serialization_fields_.data();
}

ModulatedDeformConvPluginCreator::ModulatedDeformConvPluginCreator() {
  plugin_attributes_ = {
      {"kernel_h", nullptr, nvinfer1::PluginFieldType::kINT32, 1},
      {"kernel_w", nullptr, nvinfer1::PluginFieldType::kINT32, 1},
      {"stride_h", nullptr, nvinfer1::PluginFieldType::kINT32, 1},
      {"stride_w", nullptr, nvinfer1::PluginFieldType::kINT32, 1},
      {"pad_h", nullptr, nvinfer1::PluginFieldType::kINT32, 1},
      {"pad_w", nullptr, nvinfer1::PluginFieldType::kINT32, 1},
      {"dilation_h", nullptr, nvinfer1::PluginFieldType::kINT32, 1},
      {"dilation_w", nullptr, nvinfer1::PluginFieldType::kINT32, 1},
      {"groups", nullptr, nvinfer1::PluginFieldType::kINT32, 1},
      {"offset_groups", nullptr, nvinfer1::PluginFieldType::kINT32, 1},
  };
  field_collection_.nbFields = static_cast<int32_t>(plugin_attributes_.size());
  field_collection_.fields = plugin_attributes_.data();
}

const char* ModulatedDeformConvPluginCreator::getPluginName() const noexcept {
  return kPluginName;
}

const char* ModulatedDeformConvPluginCreator::getPluginVersion() const noexcept {
  return kPluginVersion;
}

const nvinfer1::PluginFieldCollection* ModulatedDeformConvPluginCreator::getFieldNames() noexcept {
  return &field_collection_;
}

// 创建插件
nvinfer1::IPluginV3* ModulatedDeformConvPluginCreator::createPlugin(
    const char* name,
    const nvinfer1::PluginFieldCollection* fields,
    nvinfer1::TensorRTPhase phase) noexcept {
  (void) name;
  (void) phase;
  int kernel_h = 3;
  int kernel_w = 3;
  int stride_h = 1;
  int stride_w = 1;
  int pad_h = 1;
  int pad_w = 1;
  int dilation_h = 1;
  int dilation_w = 1;
  int groups = 1;
  int offset_groups = 1;
  if (fields != nullptr) {
    for (int32_t index = 0; index < fields->nbFields; ++index) {
      const nvinfer1::PluginField& field = fields->fields[index];
      if (field.name == nullptr || field.data == nullptr || field.type != nvinfer1::PluginFieldType::kINT32) {
        continue;
      }

      // 从 PluginFieldCollection 解析插件的静态固定超参
      const int value = *static_cast<const int*>(field.data);
      if (std::strcmp(field.name, "kernel_h") == 0) kernel_h = value;
      else if (std::strcmp(field.name, "kernel_w") == 0) kernel_w = value;
      else if (std::strcmp(field.name, "stride_h") == 0) stride_h = value;
      else if (std::strcmp(field.name, "stride_w") == 0) stride_w = value;
      else if (std::strcmp(field.name, "pad_h") == 0) pad_h = value;
      else if (std::strcmp(field.name, "pad_w") == 0) pad_w = value;
      else if (std::strcmp(field.name, "dilation_h") == 0) dilation_h = value;
      else if (std::strcmp(field.name, "dilation_w") == 0) dilation_w = value;
      else if (std::strcmp(field.name, "groups") == 0) groups = value;
      else if (std::strcmp(field.name, "offset_groups") == 0) offset_groups = value;
    }
  }
  return new ModulatedDeformConvPlugin(
      kernel_h, kernel_w, stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w, groups,
      offset_groups);
}

const char* ModulatedDeformConvPluginCreator::getPluginNamespace() const noexcept {
  return kPluginNamespace;
}

}  // namespace centerfusion::trt_runtime::plugins

// 设置日志查找器
extern "C" void setLoggerFinder(nvinfer1::ILoggerFinder* finder) {
  (void) finder;
}

// TensorRT 10 V3 插件注册接口
extern "C" nvinfer1::IPluginCreatorInterface* const* getCreators(int32_t& nb_creators) {
  static centerfusion::trt_runtime::plugins::ModulatedDeformConvPluginCreator creator;
  static nvinfer1::IPluginCreatorInterface* creators[] = {&creator};
  nb_creators = 1;
  return creators;
}
