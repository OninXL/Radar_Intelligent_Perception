#include "mobile_vision/rtsp_image_receiver.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <sstream>
#include <utility>

#include <gst/video/video.h>

namespace mobile_vision
{

RtspImageReceiver::RtspImageReceiver()
: Node("rtsp_image_receiver")
{
  rtsp_url_ = declare_parameter<std::string>("rtsp_url", "");
  image_topic_ = declare_parameter<std::string>("image_topic", "/mobile/camera/image");
  frame_id_ = declare_parameter<std::string>("frame_id", "mobile_camera");
  rtsp_transport_ = declare_parameter<std::string>("rtsp_transport", "tcp");
  custom_pipeline_ = declare_parameter<std::string>("gstreamer_pipeline", "");
  latency_ms_ = declare_parameter<int>("latency_ms", 100);
  reconnect_interval_ms_ = declare_parameter<int>("reconnect_interval_ms", 2000);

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
  capture_thread_ = std::thread(&RtspImageReceiver::capture_loop, this);
}

RtspImageReceiver::~RtspImageReceiver()
{
  running_.store(false);
  if (capture_thread_.joinable()) {
    capture_thread_.join();
  }
  stop_pipeline();
}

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

std::string RtspImageReceiver::build_default_pipeline() const
{
  // 手机推流通常为 H.264；appsink 统一输出 BGR，便于直接发布 ROS 图像消息。
  const char * protocol = rtsp_transport_ == "udp" ? "udp" : "tcp";
  std::ostringstream pipeline;
  pipeline
    << "rtspsrc location=\"" << escape_gstreamer_string(rtsp_url_) << "\" "
    << "protocols=" << protocol << " latency=" << latency_ms_ << " drop-on-latency=true "
    << "! rtph264depay ! h264parse ! avdec_h264 ! videoconvert "
    << "! video/x-raw,format=BGR "
    << "! appsink name=video_sink max-buffers=1 drop=true sync=false";
  return pipeline.str();
}

bool RtspImageReceiver::start_pipeline()
{
  const std::string pipeline_description =
    custom_pipeline_.empty() ? build_default_pipeline() : custom_pipeline_;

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
  app_sink_ = GST_APP_SINK(sink_element);
  g_object_set(app_sink_, "max-buffers", 1, "drop", TRUE, "sync", FALSE, nullptr);
  bus_ = gst_element_get_bus(pipeline_);

  const GstStateChangeReturn state_change = gst_element_set_state(pipeline_, GST_STATE_PLAYING);
  if (state_change == GST_STATE_CHANGE_FAILURE) {
    RCLCPP_ERROR(get_logger(), "GStreamer 管线无法进入播放状态");
    stop_pipeline();
    return false;
  }
  return true;
}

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

bool RtspImageReceiver::publish_sample(GstSample * sample)
{
  GstCaps * caps = gst_sample_get_caps(sample);
  GstBuffer * buffer = gst_sample_get_buffer(sample);
  if (caps == nullptr || buffer == nullptr) {
    RCLCPP_WARN(get_logger(), "收到不完整的 GStreamer 视频帧");
    return false;
  }

  GstVideoInfo video_info;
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

  // GStreamer 单行可能包含字节对齐填充，因此逐行拷贝到紧凑 ROS 图像缓冲区。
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

void RtspImageReceiver::capture_loop()
{
  while (running_.load()) {
    if (!start_pipeline()) {
      if (running_.load()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(reconnect_interval_ms_));
      }
      continue;
    }

    RCLCPP_INFO(get_logger(), "已连接 RTSP 视频流，正在发布话题: %s", image_topic_.c_str());
    bool reconnect_required = false;
    while (running_.load() && !reconnect_required) {
      if (!handle_bus_messages()) {
        reconnect_required = true;
        continue;
      }

      // 使用有限超时，确保关闭节点时线程能及时退出。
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
