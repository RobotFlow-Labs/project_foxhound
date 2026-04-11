"""ROS2 launch file for FOXHOUND tracker."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("backend", default_value="auto"),
        DeclareLaunchArgument("config_path", default_value=""),
        DeclareLaunchArgument("checkpoint_path", default_value=""),

        Node(
            package="foxhound",
            executable="foxhound_node",
            name="foxhound_tracker",
            output="screen",
            parameters=[{
                "backend": LaunchConfiguration("backend"),
                "config_path": LaunchConfiguration("config_path"),
                "checkpoint_path": LaunchConfiguration("checkpoint_path"),
            }],
            remappings=[
                ("/camera/image_raw", "/camera/image_raw"),
                ("/detections/yolo26", "/detections/yolo26"),
            ],
        ),
    ])
