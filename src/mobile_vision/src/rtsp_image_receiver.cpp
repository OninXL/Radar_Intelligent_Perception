#include "mobile_vision/rtsp_image_receiver.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <sstream>
#include <utility>

#include <gst/video/video.h>

namespace mobile_vision
{

// 构造函数：ROS2 节点初始化、参数声明、合法性校验、启动接收线程
RtspImageReceiver::RtspImageReceiver()
: Node("rtsp_image_receiver")
{
  // 声明 ROS2 参数，默认值和 yaml/launch 传入值合并，优先取 launch 覆盖后的值
  rtsp_url_ = declare_parameter<std::string>("rtsp_url", "");
  image_topic_ = declare_parameter<std::string>("image_topic", "/mobile/camera/image");
  frame_id_ = declare_parameter<std::string>("frame_id", "mobile_camera");
  rtsp_transport_ = declare_parameter<std::string>("rtsp_transport", "tcp");
  custom_pipeline_ = declare_parameter<std::string>("gstreamer_pipeline", "");
  latency_ms_ = declare_parameter<int>("latency_ms", 100);
  reconnect_interval_ms_ = declare_parameter<int>("reconnect_interval_ms", 2000);

  // 传输协议校验及参数下限保护
  if (rtsp_transport_ != "tcp" && rtsp_transport_ != "udp") {
    RCLCPP_WARN(
      get_logger(), "rtsp_transport 应为 tcp 或 udp，当前值为 '%s'，将使用 tcp",
      rtsp_transport_.c_str());
    rtsp_transport_ = "tcp";
  }
  latency_ms_ = std::max(latency_ms_, 0);
  reconnect_interval_ms_ = std::max(reconnect_interval_ms_, 100);

  image_publisher_ = create_publisher<sensor_msgs::msg::Image>(image_topic_, rclcpp::SensorDataQoS());

  if (rtsp_url_.empty() && custom_pipeline_.empty()) {
    RCLCPP_ERROR(
      get_logger(),
      "未配置 rtsp_url。请通过 launch 参数或配置文件提供手机 RTSP 地址。");
    return;
  }

  running_.store(true);
  // 启动独立线程执行 GStreamer 拉流循环，避免阻塞 ROS2 节点主线程
  capture_thread_ = std::thread(&RtspImageReceiver::capture_loop, this);
}

// 析构函数：销毁 GStreamer 管线资源
RtspImageReceiver::~RtspImageReceiver()
{
  running_.store(false);
  if (capture_thread_.joinable()) {
    capture_thread_.join();
  }
  stop_pipeline();
}

// 转义 GStreamer 字符串，用于处理引号、反斜杠
std::string RtspImageReceiver::escape_gstreamer_string(const std::string & value)
{
  std::string escaped;
  escaped.reserve(value.size());
  for (const char character : value) {
    if (character == '\\' || character == '"') {
      escaped.push_back('\\');
    }
    escaped.push_back(character);
  }
  return escaped;
}

// 检查系统是否安装了指定的 GStreamer 元素
bool RtspImageReceiver::has_gstreamer_element(const char * factory_name)
{
  GstElementFactory * factory = gst_element_factory_find(factory_name);
  if (factory == nullptr) {
    return false;
  }
  gst_object_unref(factory);
  return true;
}

// 构建默认 GStreamer 管线：rtspsrc 拉流 → h264 解包解码 → 格式转换 → appsink 输出 BGR
std::string RtspImageReceiver::build_default_pipeline()
{
  // 手机推流通常为 H.264；Jetson 优先硬件解码，appsink 统一输出 BGR
  const char * protocol = rtsp_transport_ == "udp" ? "udp" : "tcp";
  std::ostringstream pipeline;
  pipeline
    << "rtspsrc location=\"" << escape_gstreamer_string(rtsp_url_) << "\" "
    << "protocols=" << protocol << " latency=" << latency_ms_ << " drop-on-latency=true "
    << "! rtph264depay ! h264parse ! ";

  if (has_gstreamer_element("nvv4l2decoder") && has_gstreamer_element("nvvidconv")) {
    RCLCPP_INFO(get_logger(), "默认管线使用 Jetson nvv4l2decoder 硬件解码");
    pipeline
      << "nvv4l2decoder enable-max-performance=1 disable-dpb=true "
      << "! nvvidconv ! video/x-raw,format=BGRx "
      << "! videoconvert ! video/x-raw,format=BGR ";
  } else if (has_gstreamer_element("avdec_h264")) {
    RCLCPP_INFO(get_logger(), "默认管线使用 avdec_h264 软件解码");
    pipeline << "avdec_h264 ! videoconvert ! video/x-raw,format=BGR ";
  } else {
    RCLCPP_ERROR(
      get_logger(),
      "未找到 H.264 解码器：需要 nvv4l2decoder + nvvidconv 或 avdec_h264。");
    return "";
  }

  pipeline << "! appsink name=video_sink max-buffers=1 drop=true sync=false";
  return pipeline.str();
}

// 启动 GStreamer 管线，优先使用自定义管线，无自定义则用默认管线
bool RtspImageReceiver::start_pipeline()
{
  const std::string pipeline_description =
    custom_pipeline_.empty() ? build_default_pipeline() : custom_pipeline_;
  if (pipeline_description.empty()) {
    return false;
  }

  GError * error = nullptr;
  pipeline_ = gst_parse_launch(pipeline_description.c_str(), &error);
  if (error != nullptr) {
    RCLCPP_ERROR(get_logger(), "GStreamer 管线解析失败: %s", error->message);
    g_error_free(error);
    stop_pipeline();
    return false;
  }
  if (pipeline_ == nullptr) {
    RCLCPP_ERROR(get_logger(), "GStreamer 未能创建管线");
    return false;
  }
  if (!GST_IS_BIN(pipeline_)) {
    RCLCPP_ERROR(get_logger(), "GStreamer 管线必须包含名为 video_sink 的 appsink");
    stop_pipeline();
    return false;
  }

  // 查找 appsink，要求名称为 video_sink，供后续拉帧
  GstElement * sink_element = gst_bin_get_by_name(GST_BIN(pipeline_), "video_sink");
  if (sink_element == nullptr || !GST_IS_APP_SINK(sink_element)) {
    RCLCPP_ERROR(
      get_logger(), "管线中需要名为 video_sink 的 appsink，且其输出格式应为 BGR");
    if (sink_element != nullptr) {
      gst_object_unref(sink_element);
    }
    stop_pipeline();
    return false;
  }
  // appsink 参数：只保留最新一帧、丢旧帧、关闭时钟同步降低延迟
  app_sink_ = GST_APP_SINK(sink_element);
  g_object_set(app_sink_, "max-buffers", 1, "drop", TRUE, "sync", FALSE, nullptr);
  bus_ = gst_element_get_bus(pipeline_);

  // GStreamer 有状态机为：NULL → READY → PAUSED → PLAYING
  // 切换到 PLAYING 管线开始拉流
  const GstStateChangeReturn state_change = gst_element_set_state(pipeline_, GST_STATE_PLAYING);
  if (state_change == GST_STATE_CHANGE_FAILURE) {
    RCLCPP_ERROR(get_logger(), "GStreamer 管线无法进入播放状态");
    stop_pipeline();
    return false;
  }
  return true;
}

// 释放 GStreamer 管线、bus 和 appsink 资源
void RtspImageReceiver::stop_pipeline()
{
  if (pipeline_ != nullptr) {
    gst_element_set_state(pipeline_, GST_STATE_NULL);
  }
  if (bus_ != nullptr) {
    gst_object_unref(bus_);
    bus_ = nullptr;
  }
  if (app_sink_ != nullptr) {
    gst_object_unref(app_sink_);
    app_sink_ = nullptr;
  }
  if (pipeline_ != nullptr) {
    gst_object_unref(pipeline_);
    pipeline_ = nullptr;
  }
}

// 处理 GStreamer 总线消息，包括捕获警告、错误、流结束 EOS，异常时返回 false 以触发重连
bool RtspImageReceiver::handle_bus_messages()
{
  GstMessage * message = nullptr;
  while ((message = gst_bus_pop_filtered(
      bus_, static_cast<GstMessageType>(GST_MESSAGE_WARNING | GST_MESSAGE_ERROR | GST_MESSAGE_EOS))) != nullptr)
  {
    const GstMessageType message_type = GST_MESSAGE_TYPE(message);
    if (message_type == GST_MESSAGE_WARNING) {
      GError * warning = nullptr;
      gchar * debug = nullptr;
      gst_message_parse_warning(message, &warning, &debug);
      RCLCPP_WARN(get_logger(), "GStreamer 警告: %s", warning == nullptr ? "未知" : warning->message);
      if (warning != nullptr) {
        g_error_free(warning);
      }
      g_free(debug);
    } else if (message_type == GST_MESSAGE_ERROR) {
      GError * error = nullptr;
      gchar * debug = nullptr;
      gst_message_parse_error(message, &error, &debug);
      RCLCPP_ERROR(get_logger(), "GStreamer 错误，将重连: %s", error == nullptr ? "未知" : error->message);
      if (error != nullptr) {
        g_error_free(error);
      }
      g_free(debug);
      gst_message_unref(message);
      return false;
    } else if (message_type == GST_MESSAGE_EOS) {
      RCLCPP_WARN(get_logger(), "RTSP 流已结束，将重连");
      gst_message_unref(message);
      return false;
    }
    gst_message_unref(message);
  }
  return true;
}

// 从 GstSample 读取 BGR 帧并发布，同时处理 GStreamer stride 对齐填充问题
bool RtspImageReceiver::publish_sample(GstSample * sample)
{
  GstCaps * caps = gst_sample_get_caps(sample);
  GstBuffer * buffer = gst_sample_get_buffer(sample);
  if (caps == nullptr || buffer == nullptr) {
    RCLCPP_WARN(get_logger(), "收到不完整的 GStreamer 视频帧");
    return false;
  }

  GstVideoInfo video_info;
  // 校验caps，强制 BGR 格式和 ROS-bgr8 编码匹配
  if (!gst_video_info_from_caps(&video_info, caps) ||
    GST_VIDEO_INFO_FORMAT(&video_info) != GST_VIDEO_FORMAT_BGR)
  {
    RCLCPP_ERROR(get_logger(), "appsink 输出必须是 video/x-raw,format=BGR");
    return false;
  }

  GstVideoFrame video_frame;
  if (!gst_video_frame_map(&video_frame, &video_info, buffer, GST_MAP_READ)) {
    RCLCPP_WARN(get_logger(), "无法读取 GStreamer 视频帧");
    return false;
  }

  // 预计算图像尺寸、stride 和源数据指针
  // stride 表示 GStreamer 内存里这一行实际占用的总字节长度，可能大于 width * 3，因为 GStreamer 视频帧每行可能包含字节对齐填充
  const auto width = static_cast<uint32_t>(GST_VIDEO_FRAME_WIDTH(&video_frame));
  const auto height = static_cast<uint32_t>(GST_VIDEO_FRAME_HEIGHT(&video_frame));
  const auto row_bytes = static_cast<size_t>(width) * 3U;
  const auto stride = static_cast<size_t>(GST_VIDEO_FRAME_PLANE_STRIDE(&video_frame, 0));
  const auto * source = static_cast<const uint8_t *>(GST_VIDEO_FRAME_PLANE_DATA(&video_frame, 0));

  sensor_msgs::msg::Image image;
  image.header.stamp = now();
  image.header.frame_id = frame_id_;
  image.height = height;
  image.width = width;
  image.encoding = "bgr8";
  image.is_bigendian = false;
  image.step = static_cast<sensor_msgs::msg::Image::_step_type>(row_bytes);
  image.data.resize(row_bytes * static_cast<size_t>(height));

  // 由于可能包含字节对齐填充，因此逐行拷贝到紧凑 ROS2 图像缓冲区
  for (uint32_t row = 0; row < height; ++row) {
    std::memcpy(
      image.data.data() + static_cast<size_t>(row) * row_bytes,
      source + static_cast<size_t>(row) * stride,
      row_bytes);
  }
  gst_video_frame_unmap(&video_frame);

  image_publisher_->publish(std::move(image));
  return true;
}

// 拉流子线程，包含自动重连主逻辑，超时拉取 sample 防止卡死
void RtspImageReceiver::capture_loop()
{
  while (running_.load()) {
    // 管线启动失败，休眠后重试
    if (!start_pipeline()) {
      if (running_.load()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(reconnect_interval_ms_));
      }
      continue;
    }

    RCLCPP_INFO(get_logger(), "已连接 RTSP 视频流，正在发布话题: %s", image_topic_.c_str());
    bool reconnect_required = false;
    // 正常拉流，直到收到错误/EOS或节点退出
    while (running_.load() && !reconnect_required) {
      if (!handle_bus_messages()) {
        reconnect_required = true;
        continue;
      }

      // 使用有限超时，确保关闭节点时线程能及时退出
      GstSample * sample = gst_app_sink_try_pull_sample(app_sink_, 100 * GST_MSECOND);
      if (sample != nullptr) {
        publish_sample(sample);
        gst_sample_unref(sample);
      } else if (gst_app_sink_is_eos(app_sink_)) {
        RCLCPP_WARN(get_logger(), "appsink 到达 EOS，将重连");
        reconnect_required = true;
      }
    }

    stop_pipeline();
    if (running_.load()) {
      std::this_thread::sleep_for(std::chrono::milliseconds(reconnect_interval_ms_));
    }
  }
}

}  // namespace mobile_vision
