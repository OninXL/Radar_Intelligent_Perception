#include <gst/gst.h>
#include <rclcpp/rclcpp.hpp>

#include "mobile_vision/rtsp_image_receiver.hpp"

int main(int argc, char * argv[])
{
  rclcpp::init(argc, argv);
  gst_init(&argc, &argv);

  auto node = std::make_shared<mobile_vision::RtspImageReceiver>();
  rclcpp::spin(node);

  node.reset();
  rclcpp::shutdown();
  return 0;
}
