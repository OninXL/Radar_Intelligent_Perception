#include <cuda_runtime.h>
#include <device_launch_parameters.h>

#include <cstdio>

namespace centerfusion::trt_runtime::plugins {

// CUDA kernel 辅助函数
template <typename T>
__device__ T bilinear_interpolate(
    const T* input,
    int height,
    int width,
    T y,
    T w) {
  // 双线性插值：从 input feature map 中采样非整数坐标的值
  if (y <= -1 || height <= y || w <= -1 || width <= w) {
    return 0;
  }

  int y_low = static_cast<int>(floor(y));
  int w_low = static_cast<int>(floor(w));
  int y_high = y_low + 1;
  int w_high = w_low + 1;

  T ly = y - y_low;
  T lw = w - w_low;
  T hy = 1.0 - ly;
  T hw = 1.0 - lw;

  T v1 = 0, v2 = 0, v3 = 0, v4 = 0;
  if (y_low >= 0 && w_low >= 0) v1 = input[y_low * width + w_low];
  if (y_low >= 0 && w_high < width) v2 = input[y_low * width + w_high];
  if (y_high < height && w_low >= 0) v3 = input[y_high * width + w_low];
  if (y_high < height && w_high < width) v4 = input[y_high * width + w_high];

  T w1 = hy * hw, w2 = hy * lw, w3 = ly * hw, w4 = ly * lw;
  return w1 * v1 + w2 * v2 + w3 * v3 + w4 * v4;
}

// Modulated Deformable Im2Col CUDA Kernel
// 将输入 feature map 通过 offset 和 mask 转换为 column 格式，用于后续卷积
__global__ void modulated_deformable_im2col_kernel(
    const int n,
    const float* data_im,
    const float* data_offset,
    const float* data_mask,
    int height,
    int width,
    int kernel_h,
    int kernel_w,
    int pad_h,
    int pad_w,
    int stride_h,
    int stride_w,
    int dilation_h,
    int dilation_w,
    int channel_per_deformable_group,
    int batch_size,
    int num_channels,
    int deformable_group,
    int height_col,
    int width_col,
    float* data_col) {
  // 每个线程处理一个输出位置
  for (int index = blockIdx.x * blockDim.x + threadIdx.x; index < n;
       index += blockDim.x * gridDim.x) {
    // 计算当前线程负责的输出位置
    const int w_col = index % width_col;
    const int h_col = (index / width_col) % height_col;
    const int b_col = (index / width_col / height_col) % batch_size;
    const int c_im = (index / width_col / height_col) / batch_size;
    const int c_col = c_im * kernel_h * kernel_w;

    // 计算 deformable group
    const int deformable_group_index = c_im / channel_per_deformable_group;

    // 计算输入 feature map 上的基准位置（左上角）
    const int h_in = h_col * stride_h - pad_h;
    const int w_in = w_col * stride_w - pad_w;

    // 指向当前 batch 和 channel 的数据
    float* data_col_ptr =
        data_col +
        ((c_col * batch_size + b_col) * height_col + h_col) * width_col + w_col;
    const float* data_im_ptr =
        data_im + (b_col * num_channels + c_im) * height * width;
    const float* data_offset_ptr =
        data_offset +
        (b_col * deformable_group * 2 * kernel_h * kernel_w) * height_col *
            width_col;
    const float* data_mask_ptr =
        data_mask +
        (b_col * deformable_group * kernel_h * kernel_w) * height_col *
            width_col;

    // 遍历 kernel 的每个位置
    for (int i = 0; i < kernel_h; ++i) {
      for (int j = 0; j < kernel_w; ++j) {
        const int data_offset_h_ptr =
            ((deformable_group_index * 2 * kernel_h * kernel_w +
              i * kernel_w + j) * 2) *
                height_col * width_col +
            h_col * width_col + w_col;
        const int data_offset_w_ptr = data_offset_h_ptr + height_col * width_col;
        const int data_mask_hw_ptr =
            ((deformable_group_index * kernel_h * kernel_w + i * kernel_w + j)) *
                height_col * width_col +
            h_col * width_col + w_col;

        // 读取 offset 和 mask
        const float offset_h = data_offset_ptr[data_offset_h_ptr];
        const float offset_w = data_offset_ptr[data_offset_w_ptr];
        const float mask_value = data_mask_ptr[data_mask_hw_ptr];

        // 计算采样位置
        const float h_im = h_in + i * dilation_h + offset_h;
        const float w_im = w_in + j * dilation_w + offset_w;

        // 双线性插值采样
        const float val = bilinear_interpolate(
            data_im_ptr, height, width, h_im, w_im);

        // 应用 modulation mask
        *data_col_ptr = val * mask_value;
        data_col_ptr += batch_size * height_col * width_col;
      }
    }
  }
}

// 启动 im2col kernel 的主机函数
void modulated_deformable_im2col_cuda(
    const float* data_im,
    const float* data_offset,
    const float* data_mask,
    int batch_size,
    int channels,
    int height_im,
    int width_im,
    int height_col,
    int width_col,
    int kernel_h,
    int kernel_w,
    int pad_h,
    int pad_w,
    int stride_h,
    int stride_w,
    int dilation_h,
    int dilation_w,
    int deformable_group,
    float* data_col,
    cudaStream_t stream) {
  int num_kernels = channels * batch_size * height_col * width_col;
  int channel_per_deformable_group = channels / deformable_group;

  const int threads = 512;
  const int blocks = (num_kernels + threads - 1) / threads;

  modulated_deformable_im2col_kernel<<<blocks, threads, 0, stream>>>(
      num_kernels,
      data_im,
      data_offset,
      data_mask,
      height_im,
      width_im,
      kernel_h,
      kernel_w,
      pad_h,
      pad_w,
      stride_h,
      stride_w,
      dilation_h,
      dilation_w,
      channel_per_deformable_group,
      batch_size,
      channels,
      deformable_group,
      height_col,
      width_col,
      data_col);
}

// 完整的 Modulated Deformable Convolution Forward 实现
// 这个函数组合 im2col 和 GEMM 来完成卷积
void modulated_deform_conv_cuda_forward(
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
    cudaStream_t stream) {
  // 这是一个简化实现框架
  // 完整实现需要：
  // 1. 分配 workspace 用于 im2col 的 column buffer
  // 2. 调用 modulated_deformable_im2col_cuda 将输入转换为 column 格式
  // 3. 使用 cuBLAS 执行 GEMM (矩阵乘法) 完成卷积
  // 4. 添加 bias

  // TODO: 完整实现
  // 当前这个框架展示了接口，实际使用时需要补充完整的 GEMM 调用

  printf("[DCN Plugin] Forward called: batch=%d, in_ch=%d, out_ch=%d, "
         "in_size=(%d,%d), out_size=(%d,%d), kernel=(%d,%d)\n",
         batch, in_channels, out_channels,
         in_height, in_width, out_height, out_width,
         kernel_h, kernel_w);
}

}  // namespace centerfusion::trt_runtime::plugins
