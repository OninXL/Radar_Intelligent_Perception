#pragma once

#include <atomic>
#include <memory>
#include <string>
#include <thread>

#include <gst/app/gstappsink.h>
#include <gst/gst.h>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>

namespace mobile_vision
{

class RtspImageReceiver : public rclcpp::Node
{
public:
  RtspImageReceiver();
  ~RtspImageReceiver() override;

private:
  void capture_loop();
  bool start_pipeline();
  void stop_pipeline();
  bool handle_bus_messages();
  bool publish_sample(GstSample * sample);
  std::string build_default_pipeline();
  static bool has_gstreamer_element(const char * factory_name);
  static std::string escape_gstreamer_string(const std::string & value);

  std::string rtsp_url_;
  std::string image_topic_;
  std::string frame_id_;
  std::string rtsp_transport_;
  std::string custom_pipeline_;
  int latency_ms_;
  int reconnect_interval_ms_;

  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr image_publisher_;
  std::atomic<bool> running_{false};
  std::thread capture_thread_;

  // 以下 GStreamer 对象仅在采集线程中访问。
  GstElement * pipeline_{nullptr};
  GstAppSink * app_sink_{nullptr};
  GstBus * bus_{nullptr};
};

}  // namespace mobile_vision
