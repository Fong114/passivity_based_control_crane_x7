#pragma once

#include <Eigen/Dense>

namespace crane_x7 {

class HoldStateMachine {
public:
  void reset(const Eigen::Vector2d &anchor) {
    active_ = true;
    entered_ = true;
    entering_ = false;
    releasing_ = false;
    anchor_ = anchor;
    enter_t_ = 0.0;
    exit_t_ = 0.0;
  }

  void triggerHold(const Eigen::Vector2d &anchor) {
    active_ = true;
    entered_ = true;
    entering_ = false;
    releasing_ = false;
    anchor_ = anchor;
  }

  bool active() const { return active_; }
  bool justEntered() const { return entered_; }
  const Eigen::Vector2d &anchor() const { return anchor_; }

  void update(double t_rel, double force_norm, double hold_speed_norm,
              const Eigen::Vector2d &x_des, bool active_brake = false) {
    constexpr double k_hold_enter_speed = 0.030;
    constexpr double k_hold_enter_force = 0.18;
    constexpr double k_hold_exit_force_enter = 0.60;
    constexpr double k_hold_exit_force_clear = 0.28;
    constexpr double k_hold_exit_speed = 0.08;
    constexpr double k_hold_dwell = 0.12;
    constexpr double k_hold_release = 0.10;

    if (active_brake) {
      triggerHold(x_des);
      return;
    }

    const bool near_still = hold_speed_norm < k_hold_enter_speed;
    const bool force_low = force_norm < k_hold_enter_force;
    const bool hold_candidate = force_low && near_still;

    if (!active_) {
      if (hold_candidate) {
        if (!entering_) {
          entering_ = true;
          enter_t_ = t_rel;
        }
        if (t_rel - enter_t_ >= k_hold_dwell) {
          active_ = true;
          entered_ = true;
          entering_ = false;
          anchor_ = x_des;
        }
      } else {
        entering_ = false;
        enter_t_ = t_rel;
      }
    } else {
      const bool release_candidate =
          (force_norm > k_hold_exit_force_enter) ||
          ((force_norm > k_hold_exit_force_clear) &&
           (hold_speed_norm > k_hold_exit_speed));
      if (release_candidate) {
        if (!releasing_) {
          releasing_ = true;
          exit_t_ = t_rel;
        }
        if (t_rel - exit_t_ >= k_hold_release) {
          active_ = false;
          entered_ = false;
          releasing_ = false;
          anchor_.setZero();
        }
      } else {
        releasing_ = false;
        exit_t_ = t_rel;
      }
    }
  }

  void clearJustEntered() { entered_ = false; }

private:
  bool active_{true};
  bool entered_{false};
  bool entering_{false};
  bool releasing_{false};
  double enter_t_{0.0};
  double exit_t_{0.0};
  Eigen::Vector2d anchor_{Eigen::Vector2d::Zero()};
};

} // namespace crane_x7
