cmake_minimum_required(VERSION 3.8)
project(mobile_vision)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()

find_package(ament_cmake REQUIRED)
find_package(PkgConfig REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)

pkg_check_modules(GSTREAMER REQUIRED IMPORTED_TARGET
  gstreamer-1.0
  gstreamer-app-1.0
  gstreamer-video-1.0
)

add_executable(rtsp_image_receiver
  src/mobile_vision_node.cpp
  src/rtsp_image_receiver.cpp
)
target_include_directories(rtsp_image_receiver PRIVATE include)
target_compile_features(rtsp_image_receiver PRIVATE cxx_std_17)
ament_target_dependencies(rtsp_image_receiver rclcpp sensor_msgs)
target_link_libraries(rtsp_image_receiver PkgConfig::GSTREAMER)

install(TARGETS rtsp_image_receiver
  DESTINATION lib/${PROJECT_NAME}
)
install(DIRECTORY config launch
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
