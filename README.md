# Adaptive Energy-Based Control for CRANE-X7

Passivity-preserving **Adaptive Energy-Based Control** (energy tank + adaptive power-flow valve and gain adaptation) for planar physical human–robot interaction (pHRI) on the CRANE-X7 manipulator, with MuJoCo physics simulation and ROS 2 hardware integration.

## Repository Structure

```text
.
├── CMakeLists.txt
├── config/
│   ├── crane_x7_adaptive_energy.urdf
│   ├── crane_x7_adaptive_energy.xml
│   └── meshes/
├── include/crane_x7/
│   ├── adaptive_energy_controller.hpp
│   ├── admittance_generator.hpp
│   ├── admittance_passivity_qp.hpp
│   ├── async_lstm.hpp
│   ├── hold_state_machine.hpp
│   ├── lstm_approximator.hpp
│   ├── mujoco_interface.hpp
│   ├── planar_2link.hpp
│   ├── quintic_spline.hpp
│   ├── robot_model.hpp
│   └── varying_admittance_generator.hpp
├── src/
│   ├── controller/
│   │   ├── adaptive_energy_controller.cpp
│   │   └── lstm_approximator.cpp
│   ├── mujoco/
│   │   └── mujoco_interface.cpp
│   └── robot/
│       └── robot_model.cpp
├── sim/
│   ├── main.cpp
│   ├── sim_config.hpp
│   └── sim_viewer.hpp
├── ros2/
│   ├── CMakeLists.txt
│   ├── package.xml
│   ├── README.md
│   ├── config/
│   │   ├── crane_x7_adaptive_energy_gazebo.urdf
│   │   └── crane_x7_controllers.yaml
│   ├── launch/
│   │   ├── crane_x7_effort_gazebo.launch.py
│   │   └── crane_x7_hardware_effort.launch.py
│   ├── nodes/
│   │   └── test_robot_comm.py
│   └── src/
│       ├── energy_based_controller.cpp
│       └── varying_admittance_controller.cpp
└── scripts/
    └── plot_sim_results.py
```

## Dependencies

- C++17 compiler, CMake >= 3.16
- Eigen3, Pinocchio, ProxSuite (for varying-admittance passivity QP)
- MuJoCo 3.x (`MUJOCO_ROOT` or `~/.mujoco/mujoco-3.4.0`), GLFW3, OpenGL
- Python 3 (`numpy`, `pandas`, `matplotlib`) for plotting
- ROS 2 Jazzy (for physical CRANE-X7 hardware deployment under `ros2/`)

## Build and Run Simulation

```bash
cmake -S . -B build
cmake --build build -j$(nproc)

# Headless batch run (saves results/mujoco_adaptive_energy.csv)
./build/bin/adaptive_energy_sim --batch --cycles 5

# Interactive MuJoCo 3D viewer (Ctrl + Left Drag or I/J/K/L/F to apply external 2D forces)
./build/bin/adaptive_energy_sim

# Generate summary figures in results/
python3 scripts/plot_sim_results.py
```

## Simulation Summary

Running 5 cycles (33 s) at 200 Hz control / 1000 Hz physics with quantized encoder feedback, alpha-beta velocity estimation, joint friction, communication delay, and two smooth 5 N planar pHRI disturbance pulses:

| Metric | Value |
| --- | --- |
| Tracking RMSE | `19.07 mm` |
| Peak compliant deflection (5 N push) | `125.58 mm` (with automatic recovery) |
| Energy tank $E_2$ range | `[1.250, 2.224] J` (bounded within `[1.0, 3.0] J`) |

Run `python3 scripts/plot_sim_results.py` after the batch simulation to generate all publication figures (`tank_energy_and_K.png`, `power_flow.png`, `tracking_control_gains.png`, `adaptive_energy_results_overview.png`, and `adaptive_energy_trajectory_xy.png`) locally in `results/`.

## ROS 2 Hardware Integration

The `ros2/` package (`crane_x7_adaptive_energy_ros2`) provides the hardware bringup launch files, `ros2_control` 2-DOF effort configuration, communication monitor (`test_robot_comm.py`), and C++ real-robot controller nodes (`energy_based_controller`, `varying_admittance_controller`).

See [ros2/README.md](ros2/README.md) for build and launch instructions.
