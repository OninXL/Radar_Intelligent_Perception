#pragma once

#include <cublas_v2.h>
#include <NvInfer.h>

#include <vector>

namespace centerfusion::trt_runtime::plugins {

// TensorRT IPlugin V3 实现 Modulated Deformable Convolution v2 (DCNv2)
class ModulatedDeformConvPlugin final : public nvinfer1::IPluginV3,
                                       public nvinfer1::IPluginV3OneCore,
                                       public nvinfer1::IPluginV3OneBuild,
                                       public nvinfer1::IPluginV3OneRuntime {
 public:
  ModulatedDeformConvPlugin(
      int kernel_h, int kernel_w,
      int stride_h, int stride_w,
      int pad_h, int pad_w,
      int dilation_h, int dilation_w,
      int groups,
      int offset_groups);
  
  // 拷贝构造函数，用于 clone() 方法
  ModulatedDeformConvPlugin(const ModulatedDeformConvPlugin& other);

  nvinfer1::IPluginCapability* getCapabilityInterface(
      nvinfer1::PluginCapabilityType type) noexcept override;
  nvinfer1::IPluginV3* clone() noexcept override;

  const char* getPluginName() const noexcept override;
  const char* getPluginVersion() const noexcept override;
  const char* getPluginNamespace() const noexcept override;

  int32_t getNbOutputs() const noexcept override;
  int32_t configurePlugin(
      const nvinfer1::DynamicPluginTensorDesc* in,
      int32_t nb_inputs,
      const nvinfer1::DynamicPluginTensorDesc* out,
      int32_t nb_outputs) noexcept override;
  int32_t getOutputDataTypes(
      nvinfer1::DataType* output_types,
      int32_t nb_outputs,
      const nvinfer1::DataType* input_types,
      int32_t nb_inputs) const noexcept override;
  int32_t getOutputShapes(
      const nvinfer1::DimsExprs* inputs,
      int32_t nb_inputs,
      const nvinfer1::DimsExprs* shape_inputs,
      int32_t nb_shape_inputs,
      nvinfer1::DimsExprs* outputs,
      int32_t nb_outputs,
      nvinfer1::IExprBuilder& expr_builder) noexcept override;
  bool supportsFormatCombination(
      int32_t pos,
      const nvinfer1::DynamicPluginTensorDesc* in_out,
      int32_t nb_inputs,
      int32_t nb_outputs) noexcept override;
  size_t getWorkspaceSize(
      const nvinfer1::DynamicPluginTensorDesc* inputs,
      int32_t nb_inputs,
      const nvinfer1::DynamicPluginTensorDesc* outputs,
      int32_t nb_outputs) const noexcept override;

  int32_t onShapeChange(
      const nvinfer1::PluginTensorDesc* in,
      int32_t nb_inputs,
      const nvinfer1::PluginTensorDesc* out,
      int32_t nb_outputs) noexcept override;
  int32_t enqueue(
      const nvinfer1::PluginTensorDesc* input_desc,
      const nvinfer1::PluginTensorDesc* output_desc,
      const void* const* inputs,
      void* const* outputs,
      void* workspace,
      cudaStream_t stream) noexcept override;
  nvinfer1::IPluginV3* attachToContext(
      nvinfer1::IPluginResourceContext* context) noexcept override;
  const nvinfer1::PluginFieldCollection* getFieldsToSerialize() noexcept override;

 private:
  void InitializeSerializationFields();

  int kernel_h_;
  int kernel_w_;
  int stride_h_;
  int stride_w_;
  int pad_h_;
  int pad_w_;
  int dilation_h_;
  int dilation_w_;
  int groups_;
  int offset_groups_;
  std::vector<nvinfer1::PluginField> serialization_fields_;
  nvinfer1::PluginFieldCollection serialization_field_collection_{};
};

class ModulatedDeformConvPluginCreator final : public nvinfer1::IPluginCreatorV3One {
 public:
  ModulatedDeformConvPluginCreator();

  const char* getPluginName() const noexcept override;
  const char* getPluginVersion() const noexcept override;
  const nvinfer1::PluginFieldCollection* getFieldNames() noexcept override;
  nvinfer1::IPluginV3* createPlugin(
      const char* name,
      const nvinfer1::PluginFieldCollection* fields,
      nvinfer1::TensorRTPhase phase) noexcept override;
  const char* getPluginNamespace() const noexcept override;

 private:
  nvinfer1::PluginFieldCollection field_collection_{};
  std::vector<nvinfer1::PluginField> plugin_attributes_;
};

}  // namespace centerfusion::trt_runtime::plugins
