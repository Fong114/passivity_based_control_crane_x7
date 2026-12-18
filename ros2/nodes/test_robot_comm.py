#!/usr/bin/env python3
"""CRANE-X7 ROS 2 hardware communication check and live joint monitor."""

import math
import sys
import time

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray


class RobotCommTester(Node):
    def __init__(self) -> None:
        super().__init__("robot_comm_tester")
        self.joint_sub = self.create_subscription(
            JointState, "/joint_states", self.joint_state_callback, 10
        )
        self.cmd_pub = self.create_publisher(
            Float64MultiArray, "/forward_effort_controller/commands", 10
        )
        self.timer = self.create_timer(0.01, self.timer_callback)

        self.msg_count = 0
        self.last_time = time.time()
        self.current_hz = 0.0
        self.latest_msg = None
        self.zero_torque = [0.0, 0.0]

    def joint_state_callback(self, msg: JointState) -> None:
        self.msg_count += 1
        now = time.time()
        dt = now - self.last_time
        if dt >= 1.0:
            self.current_hz = self.msg_count / dt
            self.msg_count = 0
            self.last_time = now
        self.latest_msg = msg
        self.render_dashboard()

    def timer_callback(self) -> None:
        msg = Float64MultiArray()
        msg.data = self.zero_torque
        self.cmd_pub.publish(msg)

    def render_dashboard(self) -> None:
        if not self.latest_msg:
            return
        sys.stdout.write("\033[2J\033[H")
        print(f"CRANE-X7 ROS 2 Monitor | /joint_states: {self.current_hz:.1f} Hz | "
              f"Torque cmd: {self.zero_torque} Nm")
        print("-" * 78)
        print(f"{'#':<4} {'Joint Name':<42} {'Pos [rad]':<12} {'Pos [deg]':<10} {'Effort':<8}")
        print("-" * 78)
        for i, name in enumerate(self.latest_msg.name):
            pos = self.latest_msg.position[i] if i < len(self.latest_msg.position) else 0.0
            eff = self.latest_msg.effort[i] if i < len(self.latest_msg.effort) else 0.0
            tag = " (EFFORT)" if any(k in name for k in ("pan", "rotate", "lower_arm_revolute")) else " (LOCKED)"
            print(f"{i+1:<4} {name + tag:<42} {pos:<12.4f} {math.degrees(pos):<10.1f} {eff:<8.3f}")
        sys.stdout.flush()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = RobotCommTester()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
