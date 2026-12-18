"""ROS 2 hardware bringup for CRANE-X7 in 2-DOF planar effort mode.

Joints 1 (pan) and 4 (elbow rotate) are effort-controlled; joints 2, 3, 5, 6, 7
and the gripper are position-locked to maintain a horizontal planar workspace.
"""

import os

from ament_index_python.packages import get_package_share_directory
from crane_x7_description.robot_description_loader import RobotDescriptionLoader
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg_share = get_package_share_directory("crane_x7_adaptive_energy_ros2")
    control_share = get_package_share_directory("crane_x7_control")

    config_file_path = os.path.join(control_share, "config", "manipulator_config.yaml")
    links_file_path = os.path.join(control_share, "config", "manipulator_links.csv")
    default_controllers_yaml = os.path.join(
        pkg_share, "config", "crane_x7_controllers.yaml"
    )

    declare_port = DeclareLaunchArgument(
        "port_name", default_value="/dev/ttyUSB0", description="Dynamixel serial port."
    )
    declare_baudrate = DeclareLaunchArgument(
        "baudrate", default_value="3000000", description="Dynamixel baudrate."
    )
    declare_controllers_file = DeclareLaunchArgument(
        "controllers_file",
        default_value=default_controllers_yaml,
        description="Path to ros2_control controller configuration YAML.",
    )

    description_loader = RobotDescriptionLoader()
    description_loader.port_name = "/dev/ttyUSB0"
    description_loader.baudrate = "3000000"
    description_loader.timeout_seconds = "1.0"
    description_loader.manipulator_config_file_path = config_file_path
    description_loader.manipulator_links_file_path = links_file_path

    declare_loaded_description = DeclareLaunchArgument(
        "loaded_description",
        default_value=description_loader.load(),
        description="URDF robot_description XML string.",
    )

    robot_state_publisher = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        parameters=[{"robot_description": LaunchConfiguration("loaded_description")}],
        output="screen",
    )

    controller_manager = Node(
        package="controller_manager",
        executable="ros2_control_node",
        parameters=[LaunchConfiguration("controllers_file")],
        output="screen",
    )

    spawn_joint_state_broadcaster = ExecuteProcess(
        cmd=["ros2 run controller_manager spawner joint_state_broadcaster"],
        shell=True,
        output="screen",
    )

    spawn_effort_controller = ExecuteProcess(
        cmd=["ros2 run controller_manager spawner forward_effort_controller"],
        shell=True,
        output="screen",
    )

    spawn_position_controller = ExecuteProcess(
        cmd=["ros2 run controller_manager spawner forward_position_controller"],
        shell=True,
        output="screen",
    )

    # Lock joints 2, 3, 5, 6, 7 and gripper in planar configuration
    lock_auxiliary_joints = ExecuteProcess(
        cmd=[
            "ros2 topic pub -r 20 /forward_position_controller/commands "
            "std_msgs/msg/Float64MultiArray "
            "'{data: [-1.5707963, -1.5707963, 0.0, 0.0, -1.5707963, 0.0]}'"
        ],
        shell=True,
        output="screen",
    )

    return LaunchDescription(
        [
            declare_port,
            declare_baudrate,
            declare_controllers_file,
            declare_loaded_description,
            robot_state_publisher,
            controller_manager,
            spawn_joint_state_broadcaster,
            spawn_effort_controller,
            spawn_position_controller,
            lock_auxiliary_joints,
        ]
    )

