#pragma once

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "crane_x7/adaptive_energy_controller.hpp"

namespace sim {

struct SimConfig {
  std::string urdf_path;
  std::string xml_path;
  std::string csv_path{"results/mujoco_adaptive_energy.csv"};
  bool batch_mode{false};
  bool inject_batch_pulse{true};

  double dt_control{0.005};
  double dt_sim{0.001};
  double approach_time{3.0};
  double segment_time{3.0};
  int cycles{5};

  Eigen::Vector2d q_init{0.0, -M_PI / 4.0};
  Eigen::Vector2d point_a{0.30, 0.30};
  Eigen::Vector2d point_b{0.40, -0.15};
  Eigen::Vector2d max_torque{3.5, 2.5};
};

class SegmentTrajectory2D {
public:
  SegmentTrajectory2D(const Eigen::Vector2d &x_init,
                      const Eigen::Vector2d &pt_a,
                      const Eigen::Vector2d &pt_b,
                      double approach_time,
                      double segment_time,
                      int cycles)
      : x_init_(x_init),
        pt_a_(pt_a),
        pt_b_(pt_b),
        approach_time_(approach_time),
        segment_time_(segment_time),
        total_segments_(cycles * 2) {}

  void evaluate(double t, Eigen::Vector2d &pos, Eigen::Vector2d &vel) const {
    if (t < approach_time_) {
      interpolate(x_init_, pt_a_, t, approach_time_, pos, vel);
      return;
    }

    const double t_cycle = t - approach_time_;
    const int seg_idx = static_cast<int>(t_cycle / segment_time_);
    if (seg_idx >= total_segments_) {
      pos = pt_a_;
      vel.setZero();
      return;
    }

    const double t_seg = t_cycle - seg_idx * segment_time_;
    const Eigen::Vector2d &start = (seg_idx % 2 == 0) ? pt_a_ : pt_b_;
    const Eigen::Vector2d &end = (seg_idx % 2 == 0) ? pt_b_ : pt_a_;
    interpolate(start, end, t_seg, segment_time_, pos, vel);
  }

  double totalDuration() const {
    return approach_time_ + total_segments_ * segment_time_;
  }

private:
  static void interpolate(const Eigen::Vector2d &start,
                          const Eigen::Vector2d &end,
                          double t,
                          double duration,
                          Eigen::Vector2d &pos,
                          Eigen::Vector2d &vel) {
    const double u = std::clamp(t / duration, 0.0, 1.0);
    const double u2 = u * u;
    const double u3 = u2 * u;
    const double u4 = u3 * u;
    const double s = u3 * (10.0 - 15.0 * u + 6.0 * u2);
    const double ds = (30.0 * u2 - 60.0 * u3 + 30.0 * u4) / duration;
    pos = start + s * (end - start);
    vel = ds * (end - start);
  }

  Eigen::Vector2d x_init_;
  Eigen::Vector2d pt_a_;
  Eigen::Vector2d pt_b_;
  double approach_time_;
  double segment_time_;
  int total_segments_;
};

inline crane_x7::AdaptiveEnergyGains makeDefaultGains(
    const Eigen::Vector2d &max_torque) {
  crane_x7::AdaptiveEnergyGains gains(2);
  gains.lambda = Eigen::Vector2d(5.0, 5.0);
  gains.max_edot = 2.0;

  gains.E2_lower = 1.0;
  gains.E2_upper = 3.0;
  gains.epsilon1 = 0.5;
  gains.epsilon2 = 0.5;
  gains.E2_init = 1.25;

  gains.gamma_p = Eigen::Vector2d(4.0, 4.0);
  gains.eta_p = Eigen::Vector2d(0.25, 0.25);
  gains.p_bar_0 = Eigen::Vector2d(0.18, 0.12);
  gains.p_bar_min = Eigen::Vector2d(0.0, 0.0);
  gains.p_bar_max = Eigen::Vector2d(0.60, 0.40);

  gains.gamma_kappa = Eigen::Vector2d(2.0, 1.5);
  gains.eta_kappa = Eigen::Vector2d(1.0, 1.0);
  gains.kappa_0 = Eigen::Vector2d(1.6, 0.80);
  gains.kappa_min = Eigen::Vector2d(0.2, 0.2);
  gains.kappa_max = Eigen::Vector2d(3.0, 3.0);
  gains.s_deadband = Eigen::Vector2d(0.04, 0.04);

  gains.gamma_K = Eigen::Vector2d(10.0, 10.0);
  gains.eta_K = Eigen::Vector2d(1.0, 1.0);
  gains.K_0 = Eigen::Vector2d(10.0, 10.0);
  gains.K_min = Eigen::Vector2d(0.1, 0.1);
  gains.K_max = Eigen::Vector2d(20.0, 20.0);

  gains.max_torque_vec = max_torque;
  gains.compensate_gravity = false;
  gains.use_deep_lstm = false;
  return gains;
}

inline std::string resolvePath(const std::string &override_path,
                               const std::vector<std::string> &candidates) {
  if (!override_path.empty() && std::ifstream(override_path).good()) {
    return override_path;
  }
  for (const auto &path : candidates) {
    if (std::ifstream(path).good()) return path;
  }
  return candidates.empty() ? "" : candidates.front();
}

inline void printUsage() {
  std::cout << "Usage: adaptive_energy_sim [options]\n"
            << "  --batch, -b          Run headless and save CSV results\n"
            << "  --cycles <N>         Number of back-and-forth cycles (default: 5)\n"
            << "  --no-pulse           Disable scripted force pulse in batch mode\n"
            << "  --output <path>      Output CSV path (default: results/mujoco_adaptive_energy.csv)\n"
            << "  --urdf <path>        Override URDF file path\n"
            << "  --xml <path>         Override MuJoCo XML file path\n";
}

inline bool parseCli(int argc, char *argv[], SimConfig &cfg) {
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--batch" || arg == "-b") {
      cfg.batch_mode = true;
    } else if (arg == "--no-pulse") {
      cfg.inject_batch_pulse = false;
    } else if (arg == "--cycles" && i + 1 < argc) {
      cfg.cycles = std::max(1, std::stoi(argv[++i]));
    } else if (arg == "--output" && i + 1 < argc) {
      cfg.csv_path = argv[++i];
    } else if (arg == "--urdf" && i + 1 < argc) {
      cfg.urdf_path = argv[++i];
    } else if (arg == "--xml" && i + 1 < argc) {
      cfg.xml_path = argv[++i];
    } else if (arg == "--help" || arg == "-h") {
      printUsage();
      return false;
    } else {
      std::cerr << "Unknown option: " << arg << "\n";
      printUsage();
      return false;
    }
  }
  return true;
}

} // namespace sim

