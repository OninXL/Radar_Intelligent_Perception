from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory

import os


def launch_setup(context):
    config_file = os.path.join(
        get_package_share_directory("mobile_vision"), "config", "mobile_vision.yaml"
    )
    parameters = [config_file]
    rtsp_url = LaunchConfiguration("rtsp_url").perform(context)
    gstreamer_pipeline = LaunchConfiguration("gstreamer_pipeline").perform(context)
    # 仅在命令行显式提供地址时覆盖 YAML，保留配置文件中的默认值。
    if rtsp_url:
        parameters.append({"rtsp_url": rtsp_url})
    # 自定义管线包含 RTSP 地址与解码流程，无需同时传入 rtsp_url。
    if gstreamer_pipeline:
        parameters.append({"gstreamer_pipeline": gstreamer_pipeline})

    return [
        Node(
            package="mobile_vision",
            executable="rtsp_image_receiver",
            name="rtsp_image_receiver",
            output="screen",
            parameters=parameters,
        )
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            "rtsp_url",
            default_value="",
            description="手机摄像头的 RTSP 地址",
        ),
        DeclareLaunchArgument(
            "gstreamer_pipeline",
            default_value="",
            description="完整 GStreamer 管线；需要包含 name=video_sink 的 BGR appsink",
        ),
        OpaqueFunction(function=launch_setup),
    ])
