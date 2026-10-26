#include "centerfusion_trt_runtime/plugins/modulated_deform_conv_plugin.hpp"

#include <cassert>
#include <cstring>
#include <iostream>
#include <mutex>

namespace centerfusion::trt_runtime::plugins {

namespace {
constexpr const char* kPLUGIN_NAME = "ModulatedDeformConv";
constexpr const char* kPLUGIN_VERSION = "1";
// TensorRT ONNX fallback parser 以空 namespace 查询自定义节点；
// ONNX domain 的 namespace 只用于 ONNX 图中的算子域，并不会映射为 plugin namespace。
constexpr const char* kPLUGIN_NAMESPACE = "";

std::mutex g_cublas_mutex;
cublasHandle_t g_cublas_handle = nullptr;
}  // namespace

// ============================================================================
// ModulatedDeformConvPlugin 实现
// ============================================================================

ModulatedDeformConvPlugin::ModulatedDeformConvPlugin(
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int pad_h, int pad_w,
    int dilation_h, int dilation_w,
    int groups,
    int offset_groups)
    : kernel_h_(kernel_h), kernel_w_(kernel_w),
      stride_h_(stride_h), stride_w_(stride_w),
      pad_h_(pad_h), pad_w_(pad_w),
      dilation_h_(dilation_h), dilation_w_(dilation_w),
      groups_(groups),
      offset_groups_(offset_groups),
      namespace_(kPLUGIN_NAMESPACE) {
}

ModulatedDeformConvPlugin::ModulatedDeformConvPlugin(const void* data, size_t length) {
  const char* d = static_cast<const char*>(data);
  const char* a = d;

  kernel_h_ = *reinterpret_cast<const int*>(d); d += sizeof(int);
  kernel_w_ = *reinterpret_cast<const int*>(d); d += sizeof(int);
  stride_h_ = *reinterpret_cast<const int*>(d); d += sizeof(int);
  stride_w_ = *reinterpret_cast<const int*>(d); d += sizeof(int);
  pad_h_ = *reinterpret_cast<const int*>(d); d += sizeof(int);
  pad_w_ = *reinterpret_cast<const int*>(d); d += sizeof(int);
  dilation_h_ = *reinterpret_cast<const int*>(d); d += sizeof(int);
  dilation_w_ = *reinterpret_cast<const int*>(d); d += sizeof(int);
  groups_ = *reinterpret_cast<const int*>(d); d += sizeof(int);
  offset_groups_ = *reinterpret_cast<const int*>(d); d += sizeof(int);

  assert(d == a + length);
  namespace_ = kPLUGIN_NAMESPACE;
}

int ModulatedDeformConvPlugin::getNbOutputs() const noexcept {
  return 1;  // DCN 只有一个输出 tensor
}

nvinfer1::DimsExprs ModulatedDeformConvPlugin::getOutputDimensions(
    int outputIndex,
    const nvinfer1::DimsExprs* inputs,
    int nbInputs,
    nvinfer1::IExprBuilder& exprBuilder) noexcept {
  // 输入：
  // inputs[0]: input    [N, C_in, H_in, W_in]
  // inputs[1]: offset   [N, 2*kH*kW, H_out, W_out]
  // inputs[2]: mask     [N, kH*kW, H_out, W_out]
  // inputs[3]: weight   [C_out, C_in/groups, kH, kW]
  // inputs[4]: bias     [C_out]
  //
  // 输出：
  // output: [N, C_out, H_out, W_out]

  nvinfer1::DimsExprs output(inputs[0]);
  output.nbDims = 4;
  output.d[0] = inputs[0].d[0];  // N (batch size)
  output.d[1] = inputs[3].d[0];  // C_out (从 weight 获取)
  output.d[2] = inputs[1].d[2];  // H_out (从 offset 获取)
  output.d[3] = inputs[1].d[3];  // W_out (从 offset 获取)

  return output;
}

bool ModulatedDeformConvPlugin::supportsFormatCombination(
    int pos,
    const nvinfer1::PluginTensorDesc* inOut,
    int nbInputs,
    int nbOutputs) noexcept {
  // 当前只支持 FP32 和 NCHW 格式
  assert(nbInputs == 5);
  assert(nbOutputs == 1);
  assert(pos < nbInputs + nbOutputs);

  const auto& desc = inOut[pos];
  return desc.type == nvinfer1::DataType::kFLOAT &&
         desc.format == nvinfer1::TensorFormat::kLINEAR;
}

void ModulatedDeformConvPlugin::configurePlugin(
    const nvinfer1::DynamicPluginTensorDesc* in,
    int nbInputs,
    const nvinfer1::DynamicPluginTensorDesc* out,
    int nbOutputs) noexcept {
  // 在这里可以检查输入输出的维度是否符合预期
  assert(nbInputs == 5);
  assert(nbOutputs == 1);
}

size_t ModulatedDeformConvPlugin::getWorkspaceSize(
    const nvinfer1::PluginTensorDesc* inputs,
    int nbInputs,
    const nvinfer1::PluginTensorDesc* outputs,
    int nbOutputs) const noexcept {
  if (nbInputs != 5 || nbOutputs != 1) return 0;
  const auto& input_dims = inputs[0].dims;
  const auto& output_dims = outputs[0].dims;
  if (input_dims.nbDims != 4 || output_dims.nbDims != 4) return 0;
  const size_t batch = static_cast<size_t>(input_dims.d[0]);
  const size_t channels = static_cast<size_t>(input_dims.d[1]);
  const size_t output_elements =
      static_cast<size_t>(output_dims.d[2]) * static_cast<size_t>(output_dims.d[3]);
  return batch * channels * kernel_h_ * kernel_w_ * output_elements * sizeof(float);
}

int ModulatedDeformConvPlugin::enqueue(
    const nvinfer1::PluginTensorDesc* inputDesc,
    const nvinfer1::PluginTensorDesc* outputDesc,
    const void* const* inputs,
    void* const* outputs,
    void* workspace,
    cudaStream_t stream) noexcept {
  // 提取输入参数
  const void* input = inputs[0];
  const void* offset = inputs[1];
  const void* mask = inputs[2];
  const void* weight = inputs[3];
  const void* bias = inputs[4];
  void* output = outputs[0];

  // 提取 shape 信息
  const auto& input_dims = inputDesc[0].dims;
  const auto& output_dims = outputDesc[0].dims;

  int batch = input_dims.d[0];
  int in_channels = input_dims.d[1];
  int in_height = input_dims.d[2];
  int in_width = input_dims.d[3];

  int out_channels = output_dims.d[1];
  int out_height = output_dims.d[2];
  int out_width = output_dims.d[3];

  extern bool modulated_deform_conv_cuda_forward(
      const float* input,
      const float* weight,
      const float* bias,
      const float* offset,
      const float* mask,
      float* output,
      void* workspace,
      int batch,
      int in_channels,
      int in_height,
      int in_width,
      int out_channels,
      int out_height,
      int out_width,
      int kernel_h,
      int kernel_w,
      int stride_h,
      int stride_w,
      int pad_h,
      int pad_w,
      int dilation_h,
      int dilation_w,
      int groups,
      int offset_groups,
      cublasHandle_t cublas_handle,
      cudaStream_t stream);

  // 确保 cublas_handle_ 已初始化
  if (cublas_handle_ == nullptr) {
    std::lock_guard<std::mutex> lock(g_cublas_mutex);
    if (g_cublas_handle == nullptr) {
      cublasStatus_t status = cublasCreate(&g_cublas_handle);
      if (status != CUBLAS_STATUS_SUCCESS) {
        g_cublas_handle = nullptr;
        std::cerr << "[DCN Plugin] cublasCreate failed in enqueue with status: "
                  << status << std::endl;
        return 1;
      }
      status = cublasSetMathMode(g_cublas_handle, CUBLAS_PEDANTIC_MATH);
      if (status != CUBLAS_STATUS_SUCCESS) {
        std::cerr << "[DCN Plugin] cublasSetMathMode failed in enqueue with status: "
                  << status << std::endl;
        return 1;
      }
      std::cerr << "[DCN Plugin] cuBLAS handle lazily initialized" << std::endl;
    }
    cublas_handle_ = g_cublas_handle;
  }
  // 设置 cuBLAS 流
  std::lock_guard<std::mutex> lock(g_cublas_mutex);
  cublasStatus_t stream_status = cublasSetStream(cublas_handle_, stream);
  if (stream_status != CUBLAS_STATUS_SUCCESS) {
    std::cerr << "[DCN Plugin] cublasSetStream failed with status: "
              << stream_status << std::endl;
    return 1;
  }
  if (batch != 1 || kernel_h_ != 3 || kernel_w_ != 3 || stride_h_ != 1 ||
      stride_w_ != 1 || pad_h_ != 1 || pad_w_ != 1 || dilation_h_ != 1 ||
      dilation_w_ != 1 || groups_ != 1 || offset_groups_ != 1) {
    std::cerr << "[DCN Plugin] Unsupported parameters: batch=" << batch
              << " kernel=" << kernel_h_ << "x" << kernel_w_
              << " stride=" << stride_h_ << "x" << stride_w_
              << " groups=" << groups_ << " offset_groups=" << offset_groups_ << std::endl;
    return 1;
  }

  bool success = modulated_deform_conv_cuda_forward(
      static_cast<const float*>(input),
      static_cast<const float*>(weight),
      static_cast<const float*>(bias),
      static_cast<const float*>(offset),
      static_cast<const float*>(mask),
      static_cast<float*>(output),
      workspace,
      batch, in_channels, in_height, in_width,
      out_channels, out_height, out_width,
      kernel_h_, kernel_w_,
      stride_h_, stride_w_,
      pad_h_, pad_w_,
      dilation_h_, dilation_w_,
      groups_, offset_groups_,
      cublas_handle_, stream);

  if (!success) {
    std::cerr << "[DCN Plugin] CUDA forward failed" << std::endl;
    return 1;
  }

  return 0;
}

nvinfer1::DataType ModulatedDeformConvPlugin::getOutputDataType(
    int index,
    const nvinfer1::DataType* inputTypes,
    int nbInputs) const noexcept {
  assert(index == 0);
  return nvinfer1::DataType::kFLOAT;
}

const char* ModulatedDeformConvPlugin::getPluginType() const noexcept {
  return kPLUGIN_NAME;
}

const char* ModulatedDeformConvPlugin::getPluginVersion() const noexcept {
  return kPLUGIN_VERSION;
}

int ModulatedDeformConvPlugin::initialize() noexcept {
  if (cublas_handle_ != nullptr) {
    return 0;
  }
  std::lock_guard<std::mutex> lock(g_cublas_mutex);
  if (g_cublas_handle == nullptr) {
    cublasStatus_t status = cublasCreate(&g_cublas_handle);
    if (status != CUBLAS_STATUS_SUCCESS) {
      g_cublas_handle = nullptr;
      std::cerr << "[DCN Plugin] cublasCreate failed with status: " << status << std::endl;
      return 1;
    }
    status = cublasSetMathMode(g_cublas_handle, CUBLAS_PEDANTIC_MATH);
    if (status != CUBLAS_STATUS_SUCCESS) {
      std::cerr << "[DCN Plugin] cublasSetMathMode failed with status: " << status << std::endl;
      return 1;
    }
    std::cout << "[DCN Plugin] cuBLAS handle created successfully" << std::endl;
  }
  cublas_handle_ = g_cublas_handle;
  return 0;
}

void ModulatedDeformConvPlugin::terminate() noexcept {
  cublas_handle_ = nullptr;
}

size_t ModulatedDeformConvPlugin::getSerializationSize() const noexcept {
  return sizeof(int) * 10;  // 10 个 int 参数
}

void ModulatedDeformConvPlugin::serialize(void* buffer) const noexcept {
  char* d = static_cast<char*>(buffer);

  *reinterpret_cast<int*>(d) = kernel_h_; d += sizeof(int);
  *reinterpret_cast<int*>(d) = kernel_w_; d += sizeof(int);
  *reinterpret_cast<int*>(d) = stride_h_; d += sizeof(int);
  *reinterpret_cast<int*>(d) = stride_w_; d += sizeof(int);
  *reinterpret_cast<int*>(d) = pad_h_; d += sizeof(int);
  *reinterpret_cast<int*>(d) = pad_w_; d += sizeof(int);
  *reinterpret_cast<int*>(d) = dilation_h_; d += sizeof(int);
  *reinterpret_cast<int*>(d) = dilation_w_; d += sizeof(int);
  *reinterpret_cast<int*>(d) = groups_; d += sizeof(int);
  *reinterpret_cast<int*>(d) = offset_groups_; d += sizeof(int);
}

void ModulatedDeformConvPlugin::destroy() noexcept {
  delete this;
}

void ModulatedDeformConvPlugin::setPluginNamespace(const char* pluginNamespace) noexcept {
  namespace_ = pluginNamespace;
}

const char* ModulatedDeformConvPlugin::getPluginNamespace() const noexcept {
  return namespace_.c_str();
}

nvinfer1::IPluginV2DynamicExt* ModulatedDeformConvPlugin::clone() const noexcept {
  auto* plugin = new ModulatedDeformConvPlugin(
      kernel_h_, kernel_w_,
      stride_h_, stride_w_,
      pad_h_, pad_w_,
      dilation_h_, dilation_w_,
      groups_, offset_groups_);
  plugin->setPluginNamespace(namespace_.c_str());
  return plugin;
}

// ============================================================================
// ModulatedDeformConvPluginCreator 实现
// ============================================================================

ModulatedDeformConvPluginCreator::ModulatedDeformConvPluginCreator()
    : namespace_(kPLUGIN_NAMESPACE) {
  // 定义 plugin 的参数列表
  plugin_attributes_.clear();
  plugin_attributes_.emplace_back(nvinfer1::PluginField("kernel_h", nullptr, nvinfer1::PluginFieldType::kINT32, 1));
  plugin_attributes_.emplace_back(nvinfer1::PluginField("kernel_w", nullptr, nvinfer1::PluginFieldType::kINT32, 1));
  plugin_attributes_.emplace_back(nvinfer1::PluginField("stride_h", nullptr, nvinfer1::PluginFieldType::kINT32, 1));
  plugin_attributes_.emplace_back(nvinfer1::PluginField("stride_w", nullptr, nvinfer1::PluginFieldType::kINT32, 1));
  plugin_attributes_.emplace_back(nvinfer1::PluginField("pad_h", nullptr, nvinfer1::PluginFieldType::kINT32, 1));
  plugin_attributes_.emplace_back(nvinfer1::PluginField("pad_w", nullptr, nvinfer1::PluginFieldType::kINT32, 1));
  plugin_attributes_.emplace_back(nvinfer1::PluginField("dilation_h", nullptr, nvinfer1::PluginFieldType::kINT32, 1));
  plugin_attributes_.emplace_back(nvinfer1::PluginField("dilation_w", nullptr, nvinfer1::PluginFieldType::kINT32, 1));
  plugin_attributes_.emplace_back(nvinfer1::PluginField("groups", nullptr, nvinfer1::PluginFieldType::kINT32, 1));
  plugin_attributes_.emplace_back(nvinfer1::PluginField("offset_groups", nullptr, nvinfer1::PluginFieldType::kINT32, 1));

  field_collection_.nbFields = plugin_attributes_.size();
  field_collection_.fields = plugin_attributes_.data();
}

const char* ModulatedDeformConvPluginCreator::getPluginName() const noexcept {
  return kPLUGIN_NAME;
}

const char* ModulatedDeformConvPluginCreator::getPluginVersion() const noexcept {
  return kPLUGIN_VERSION;
}

const nvinfer1::PluginFieldCollection* ModulatedDeformConvPluginCreator::getFieldNames() noexcept {
  return &field_collection_;
}

nvinfer1::IPluginV2* ModulatedDeformConvPluginCreator::createPlugin(
    const char* name,
    const nvinfer1::PluginFieldCollection* fc) noexcept {
  int kernel_h = 3, kernel_w = 3;
  int stride_h = 1, stride_w = 1;
  int pad_h = 1, pad_w = 1;
  int dilation_h = 1, dilation_w = 1;
  int groups = 1, offset_groups = 1;

  for (int i = 0; i < fc->nbFields; ++i) {
    const char* attr_name = fc->fields[i].name;
    if (!strcmp(attr_name, "kernel_h")) {
      kernel_h = *static_cast<const int*>(fc->fields[i].data);
    } else if (!strcmp(attr_name, "kernel_w")) {
      kernel_w = *static_cast<const int*>(fc->fields[i].data);
    } else if (!strcmp(attr_name, "stride_h")) {
      stride_h = *static_cast<const int*>(fc->fields[i].data);
    } else if (!strcmp(attr_name, "stride_w")) {
      stride_w = *static_cast<const int*>(fc->fields[i].data);
    } else if (!strcmp(attr_name, "pad_h")) {
      pad_h = *static_cast<const int*>(fc->fields[i].data);
    } else if (!strcmp(attr_name, "pad_w")) {
      pad_w = *static_cast<const int*>(fc->fields[i].data);
    } else if (!strcmp(attr_name, "dilation_h")) {
      dilation_h = *static_cast<const int*>(fc->fields[i].data);
    } else if (!strcmp(attr_name, "dilation_w")) {
      dilation_w = *static_cast<const int*>(fc->fields[i].data);
    } else if (!strcmp(attr_name, "groups")) {
      groups = *static_cast<const int*>(fc->fields[i].data);
    } else if (!strcmp(attr_name, "offset_groups")) {
      offset_groups = *static_cast<const int*>(fc->fields[i].data);
    }
  }

  auto* plugin = new ModulatedDeformConvPlugin(
      kernel_h, kernel_w, stride_h, stride_w,
      pad_h, pad_w, dilation_h, dilation_w,
      groups, offset_groups);
  plugin->setPluginNamespace(namespace_.c_str());
  return plugin;
}

nvinfer1::IPluginV2* ModulatedDeformConvPluginCreator::deserializePlugin(
    const char* name,
    const void* serialData,
    size_t serialLength) noexcept {
  auto* plugin = new ModulatedDeformConvPlugin(serialData, serialLength);
  plugin->setPluginNamespace(namespace_.c_str());
  return plugin;
}

void ModulatedDeformConvPluginCreator::setPluginNamespace(const char* pluginNamespace) noexcept {
  namespace_ = pluginNamespace;
}

const char* ModulatedDeformConvPluginCreator::getPluginNamespace() const noexcept {
  return namespace_.c_str();
}

// 注册 plugin creator 到 TensorRT plugin registry
REGISTER_TENSORRT_PLUGIN(ModulatedDeformConvPluginCreator);

}  // namespace centerfusion::trt_runtime::plugins
