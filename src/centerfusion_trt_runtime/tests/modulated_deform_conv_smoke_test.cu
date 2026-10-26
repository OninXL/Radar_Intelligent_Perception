#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace centerfusion::trt_runtime::plugins {

bool modulated_deform_conv_cuda_forward(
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

}  // namespace centerfusion::trt_runtime::plugins

namespace {

void Check(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
  }
}

void Check(cublasStatus_t status, const char* operation) {
  if (status != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(std::string(operation) + " failed");
  }
}

float Bilinear(const float* input, int height, int width, float y, float x) {
  if (y <= -1.0F || y >= static_cast<float>(height) || x <= -1.0F ||
      x >= static_cast<float>(width)) {
    return 0.0F;
  }
  const int y_low = static_cast<int>(std::floor(y));
  const int x_low = static_cast<int>(std::floor(x));
  const int y_high = y_low + 1;
  const int x_high = x_low + 1;
  const float ly = y - y_low;
  const float lx = x - x_low;
  const float hy = 1.0F - ly;
  const float hx = 1.0F - lx;

  float value = 0.0F;
  if (y_low >= 0 && x_low >= 0) value += hy * hx * input[y_low * width + x_low];
  if (y_low >= 0 && x_high < width) value += hy * lx * input[y_low * width + x_high];
  if (y_high < height && x_low >= 0) value += ly * hx * input[y_high * width + x_low];
  if (y_high < height && x_high < width) value += ly * lx * input[y_high * width + x_high];
  return value;
}

std::vector<float> Reference(
    const std::vector<float>& input,
    const std::vector<float>& weight,
    const std::vector<float>& bias,
    const std::vector<float>& offset,
    const std::vector<float>& mask,
    int in_channels,
    int height,
    int width,
    int out_channels) {
  constexpr int kKernel = 3;
  const int spatial = height * width;
  std::vector<float> output(out_channels * spatial, 0.0F);
  for (int output_channel = 0; output_channel < out_channels; ++output_channel) {
    for (int output_y = 0; output_y < height; ++output_y) {
      for (int output_x = 0; output_x < width; ++output_x) {
        const int output_index = output_y * width + output_x;
        float sum = bias[output_channel];
        for (int input_channel = 0; input_channel < in_channels; ++input_channel) {
          const float* input_plane = input.data() + input_channel * spatial;
          for (int kernel_y = 0; kernel_y < kKernel; ++kernel_y) {
            for (int kernel_x = 0; kernel_x < kKernel; ++kernel_x) {
              const int kernel_index = kernel_y * kKernel + kernel_x;
              const float sample_y = output_y - 1 + kernel_y + offset[kernel_index * spatial + output_index];
              const float sample_x = output_x - 1 + kernel_x + offset[(kKernel * kKernel + kernel_index) * spatial + output_index];
              const float sampled = Bilinear(input_plane, height, width, sample_y, sample_x);
              const float kernel_weight = weight[
                  (output_channel * in_channels + input_channel) * kKernel * kKernel + kernel_index];
              sum += kernel_weight * sampled * mask[kernel_index * spatial + output_index];
            }
          }
        }
        output[output_channel * spatial + output_index] = sum;
      }
    }
  }
  return output;
}

}  // namespace

int main() {
  try {
    constexpr int kBatch = 1;
    constexpr int kInChannels = 2;
    constexpr int kOutChannels = 3;
    constexpr int kHeight = 4;
    constexpr int kWidth = 5;
    constexpr int kKernel = 3;
    constexpr int kSpatial = kHeight * kWidth;

    std::vector<float> input(kBatch * kInChannels * kSpatial);
    std::vector<float> weight(kOutChannels * kInChannels * kKernel * kKernel);
    std::vector<float> bias(kOutChannels);
    std::vector<float> offset(2 * kKernel * kKernel * kSpatial);
    std::vector<float> mask(kKernel * kKernel * kSpatial);
    for (size_t index = 0; index < input.size(); ++index) input[index] = (static_cast<int>(index % 17) - 8) * 0.125F;
    for (size_t index = 0; index < weight.size(); ++index) weight[index] = (static_cast<int>(index % 11) - 5) * 0.0625F;
    for (size_t index = 0; index < bias.size(); ++index) bias[index] = (static_cast<int>(index) - 1) * 0.25F;
    for (size_t index = 0; index < offset.size(); ++index) offset[index] = (static_cast<int>(index % 7) - 3) * 0.11F;
    for (size_t index = 0; index < mask.size(); ++index) mask[index] = 0.2F + (index % 5) * 0.15F;

    const std::vector<float> expected = Reference(
        input, weight, bias, offset, mask, kInChannels, kHeight, kWidth, kOutChannels);
    float *device_input = nullptr, *device_weight = nullptr, *device_bias = nullptr;
    float *device_offset = nullptr, *device_mask = nullptr, *device_output = nullptr;
    void* workspace = nullptr;
    cudaStream_t stream = nullptr;
    cublasHandle_t cublas_handle = nullptr;
    const size_t workspace_bytes = kInChannels * kKernel * kKernel * kSpatial * sizeof(float);

    Check(cudaMalloc(&device_input, input.size() * sizeof(float)), "cudaMalloc(input)");
    Check(cudaMalloc(&device_weight, weight.size() * sizeof(float)), "cudaMalloc(weight)");
    Check(cudaMalloc(&device_bias, bias.size() * sizeof(float)), "cudaMalloc(bias)");
    Check(cudaMalloc(&device_offset, offset.size() * sizeof(float)), "cudaMalloc(offset)");
    Check(cudaMalloc(&device_mask, mask.size() * sizeof(float)), "cudaMalloc(mask)");
    Check(cudaMalloc(&device_output, expected.size() * sizeof(float)), "cudaMalloc(output)");
    Check(cudaMalloc(&workspace, workspace_bytes), "cudaMalloc(workspace)");
    Check(cudaStreamCreate(&stream), "cudaStreamCreate");
    Check(cublasCreate(&cublas_handle), "cublasCreate");
    Check(cudaMemcpyAsync(device_input, input.data(), input.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "copy input");
    Check(cudaMemcpyAsync(device_weight, weight.data(), weight.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "copy weight");
    Check(cudaMemcpyAsync(device_bias, bias.data(), bias.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "copy bias");
    Check(cudaMemcpyAsync(device_offset, offset.data(), offset.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "copy offset");
    Check(cudaMemcpyAsync(device_mask, mask.data(), mask.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "copy mask");

    if (!centerfusion::trt_runtime::plugins::modulated_deform_conv_cuda_forward(
            device_input, device_weight, device_bias, device_offset, device_mask, device_output,
            workspace, kBatch, kInChannels, kHeight, kWidth, kOutChannels, kHeight, kWidth,
            kKernel, kKernel, 1, 1, 1, 1, 1, 1, 1, 1, cublas_handle, stream)) {
      throw std::runtime_error("modulated_deform_conv_cuda_forward failed");
    }

    std::vector<float> actual(expected.size());
    Check(cudaMemcpyAsync(actual.data(), device_output, actual.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "copy output");
    Check(cudaStreamSynchronize(stream), "cudaStreamSynchronize");

    float maximum_error = 0.0F;
    for (size_t index = 0; index < actual.size(); ++index) {
      maximum_error = std::max(maximum_error, std::abs(actual[index] - expected[index]));
    }
    std::cout << "max_abs_error=" << maximum_error << '\n';
    if (maximum_error > 1.0e-4F) {
      throw std::runtime_error("DCNv2 smoke test exceeds tolerance");
    }

    cublasDestroy(cublas_handle);
    cudaStreamDestroy(stream);
    cudaFree(workspace);
    cudaFree(device_output);
    cudaFree(device_mask);
    cudaFree(device_offset);
    cudaFree(device_bias);
    cudaFree(device_weight);
    cudaFree(device_input);
    return EXIT_SUCCESS;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return EXIT_FAILURE;
  }
}
