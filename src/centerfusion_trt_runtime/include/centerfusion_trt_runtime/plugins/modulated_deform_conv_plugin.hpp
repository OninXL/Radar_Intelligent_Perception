#pragma once

#include <cublas_v2.h>
#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <NvInferRuntime.h>

#include <string>
#include <vector>

namespace centerfusion::trt_runtime::plugins {

// ModulatedDeformConv TensorRT Plugin
// 实现 Modulated Deformable Convolution v2 (DCNv2)
// 对应 ONNX 自定义算子: com.centerfusion::ModulatedDeformConv
class ModulatedDeformConvPlugin : public nvinfer1::IPluginV2DynamicExt {
 public:
  // 构造函数（用于从 ONNX 解析时创建）
  ModulatedDeformConvPlugin(
      int kernel_h, int kernel_w,
      int stride_h, int stride_w,
      int pad_h, int pad_w,
      int dilation_h, int dilation_w,
      int groups,
      int offset_groups);

  // 构造函数（用于从序列化数据恢复）
  ModulatedDeformConvPlugin(const void* data, size_t length);

  ~ModulatedDeformConvPlugin() override = default;

  // IPluginV2DynamicExt 必须实现的方法

  // 获取输出数量
  int getNbOutputs() const noexcept override;

  // 获取输出维度（动态 shape 支持）
  nvinfer1::DimsExprs getOutputDimensions(
      int outputIndex,
      const nvinfer1::DimsExprs* inputs,
      int nbInputs,
      nvinfer1::IExprBuilder& exprBuilder) noexcept override;

  // 数据类型支持检查
  bool supportsFormatCombination(
      int pos,
      const nvinfer1::PluginTensorDesc* inOut,
      int nbInputs,
      int nbOutputs) noexcept override;

  // 配置 plugin（TensorRT 在构建引擎时调用）
  void configurePlugin(
      const nvinfer1::DynamicPluginTensorDesc* in,
      int nbInputs,
      const nvinfer1::DynamicPluginTensorDesc* out,
      int nbOutputs) noexcept override;

  // 获取 workspace 大小
  size_t getWorkspaceSize(
      const nvinfer1::PluginTensorDesc* inputs,
      int nbInputs,
      const nvinfer1::PluginTensorDesc* outputs,
      int nbOutputs) const noexcept override;

  // 执行推理（核心算子实现）
  int enqueue(
      const nvinfer1::PluginTensorDesc* inputDesc,
      const nvinfer1::PluginTensorDesc* outputDesc,
      const void* const* inputs,
      void* const* outputs,
      void* workspace,
      cudaStream_t stream) noexcept override;

  // IPluginV2Ext 方法

  nvinfer1::DataType getOutputDataType(
      int index,
      const nvinfer1::DataType* inputTypes,
      int nbInputs) const noexcept override;

  // IPluginV2 方法

  const char* getPluginType() const noexcept override;
  const char* getPluginVersion() const noexcept override;
  int initialize() noexcept override;
  void terminate() noexcept override;
  size_t getSerializationSize() const noexcept override;
  void serialize(void* buffer) const noexcept override;
  void destroy() noexcept override;
  void setPluginNamespace(const char* pluginNamespace) noexcept override;
  const char* getPluginNamespace() const noexcept override;
  IPluginV2DynamicExt* clone() const noexcept override;

 private:
  // 卷积参数
  int kernel_h_, kernel_w_;
  int stride_h_, stride_w_;
  int pad_h_, pad_w_;
  int dilation_h_, dilation_w_;
  int groups_;
  int offset_groups_;

  cublasHandle_t cublas_handle_ = nullptr;
  std::string namespace_;
};

// ModulatedDeformConv Plugin Creator
// 用于注册到 TensorRT plugin registry，让 TensorRT 能够从 ONNX 创建 plugin 实例
class ModulatedDeformConvPluginCreator : public nvinfer1::IPluginCreator {
 public:
  ModulatedDeformConvPluginCreator();

  const char* getPluginName() const noexcept override;
  const char* getPluginVersion() const noexcept override;
  const nvinfer1::PluginFieldCollection* getFieldNames() noexcept override;

  // 创建 plugin 实例（用于从 ONNX 解析时创建）
  nvinfer1::IPluginV2* createPlugin(
      const char* name,
      const nvinfer1::PluginFieldCollection* fc) noexcept override;

  // 反序列化 plugin 实例（用于从序列化数据恢复）
  nvinfer1::IPluginV2* deserializePlugin(
      const char* name,
      const void* serialData,
      size_t serialLength) noexcept override;

  void setPluginNamespace(const char* pluginNamespace) noexcept override;
  const char* getPluginNamespace() const noexcept override;

 private:
  std::string namespace_;
  nvinfer1::PluginFieldCollection field_collection_;
  std::vector<nvinfer1::PluginField> plugin_attributes_;
};

}  // namespace centerfusion::trt_runtime::plugins
