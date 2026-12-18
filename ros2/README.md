# ROS 2 Hardware Package (`crane_x7_adaptive_energy_ros2`)

ROS 2 Jazzy package for deploying the **Adaptive Energy-Based Controller** on a physical CRANE-X7 manipulator (or Ignition Gazebo) in 2-DOF planar effort mode (Joint 1 pan + Joint 4 elbow rotate, with remaining joints position-locked).

## Package Contents

- **C++ Controller Nodes (`src/`):**
  - `energy_based_controller`: 500 Hz Adaptive Energy-Based Controller with fixed admittance, Leptrino F/T force sensor auto-tare, hold state machine, optional deterministic LSTM feedforward, and CSV telemetry logging.
  - `varying_admittance_controller`: 500 Hz Adaptive Energy-Based Controller with passivity-constrained varying admittance, Leptrino F/T force sensor auto-tare, hold state machine, and optional deterministic async LSTM feedforward.
- **Launch Files (`launch/`):**
  - `crane_x7_hardware_effort.launch.py`: Brings up `robot_state_publisher`, `ros2_control_node`, `joint_state_broadcaster`, `forward_effort_controller` (Joints 1 & 4), and `forward_position_controller` (locks Joints 2, 3, 5, 6, 7 and gripper).
  - `crane_x7_effort_gazebo.launch.py`: Launches CRANE-X7 in Ignition Gazebo with effort control and `/clock` bridge.
- **Configuration (`config/`):**
  - `crane_x7_controllers.yaml`: `ros2_control` configuration for 2-DOF effort + 6-DOF locked joints.
  - `crane_x7_adaptive_energy_gazebo.urdf`: Ignition Gazebo URDF description.
- **Utility Node (`nodes/`):**
  - `test_robot_comm.py`: Live `/joint_states` frequency monitor publishing zero torque commands for safe communication checks.

## Build

```bash
source /opt/ros/jazzy/setup.bash
colcon build --base-paths ros2
source install/setup.bash
```

## Usage (Hardware)

1. Launch hardware bringup (requires `crane_x7_description` and `crane_x7_control`):

```bash
ros2 launch crane_x7_adaptive_energy_ros2 crane_x7_hardware_effort.launch.py
```

2. Verify joint communication before enabling active control:

```bash
ros2 run crane_x7_adaptive_energy_ros2 test_robot_comm.py
```

3. Run one of the Adaptive Energy-Based Control nodes:

```bash
# Fixed admittance + Leptrino F/T sensor + adaptive energy controller
ros2 run crane_x7_adaptive_energy_ros2 energy_based_controller --ros-args -p log_path:=results/adaptive_energy_hw.csv

# Varying admittance + Leptrino F/T sensor + adaptive energy controller
ros2 run crane_x7_adaptive_energy_ros2 varying_admittance_controller --ros-args -p log_path:=results/varying_admittance_hw.csv
```
