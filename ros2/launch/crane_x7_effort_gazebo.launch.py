"""Ignition Gazebo bringup for CRANE-X7 in planar effort mode."""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import ExecuteProcess
from launch_ros.actions import Node, SetParameter


def generate_launch_description():
    pkg_share = get_package_share_directory("crane_x7_adaptive_energy_ros2")
    gazebo_share = get_package_share_directory("crane_x7_gazebo")

    env = {
        "IGN_GAZEBO_SYSTEM_PLUGIN_PATH": os.environ.get("LD_LIBRARY_PATH", ""),
        "IGN_GAZEBO_RESOURCE_PATH": os.path.dirname(
            get_package_share_directory("crane_x7_description")
        ),
    }

    world_file = os.path.join(gazebo_share, "worlds", "table.sdf")
    gui_config = os.path.join(gazebo_share, "gui", "gui.config")

    ign_gazebo = ExecuteProcess(
        cmd=["ign gazebo -r", world_file, "--gui-config", gui_config],
        output="screen",
        additional_env=env,
        shell=True,
    )

    urdf_file = os.path.join(
        pkg_share, "config", "crane_x7_adaptive_energy_gazebo.urdf"
    )
    controllers_yaml = os.path.join(pkg_share, "config", "crane_x7_controllers.yaml")
    with open(urdf_file, "r", encoding="utf-8") as f:
        description = f.read().replace("@CONTROLLERS_YAML@", controllers_yaml)

    robot_state_publisher = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        output="both",
        parameters=[{"robot_description": description}],
    )

    ignition_spawn_entity = Node(
        package="ros_gz_sim",
        executable="create",
        output="screen",
        arguments=[
            "-topic",
            "/robot_description",
            "-name",
            "crane_x7",
            "-z",
            "1.015",
            "-allow_renaming",
            "true",
        ],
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

    clock_bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        arguments=["/clock@rosgraph_msgs/msg/Clock[ignition.msgs.Clock"],
        output="screen",
    )

    return LaunchDescription(
        [
            SetParameter(name="use_sim_time", value=True),
            ign_gazebo,
            robot_state_publisher,
            ignition_spawn_entity,
            spawn_joint_state_broadcaster,
            spawn_effort_controller,
            clock_bridge,
        ]
    )

