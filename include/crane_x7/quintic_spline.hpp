#pragma once

#include <Eigen/Dense>
#include <algorithm>

namespace crane_x7 {

class QuinticInterpolator2D {
public:
  QuinticInterpolator2D() = default;

  void reset(const Eigen::Vector2d &p_init,
             const Eigen::Vector2d &v_init = Eigen::Vector2d::Zero(),
             const Eigen::Vector2d &a_init = Eigen::Vector2d::Zero()) {
    p0_ = p_init;
    v0_ = v_init;
    a0_ = a_init;
    p1_ = p_init;
    v1_ = v_init;
    a1_ = a_init;
    T_ = 0.016;
    t_ = T_;
    initialized_ = true;
    computeCoefficients();
  }

  void setGoal(const Eigen::Vector2d &p_goal, const Eigen::Vector2d &v_goal,
               double expected_duration,
               const Eigen::Vector2d &a_goal = Eigen::Vector2d::Zero()) {
    if (!initialized_) {
      reset(p_goal, v_goal);
      return;
    }

    Eigen::Vector2d current_p, current_v, current_a;
    evaluate(current_p, current_v, current_a);

    p0_ = current_p;
    v0_ = current_v;
    a0_ = current_a;
    p1_ = p_goal;
    v1_ = v_goal;
    a1_ = a_goal;
    T_ = std::max(expected_duration, 0.002);
    t_ = 0.0;
    computeCoefficients();
  }

  void step(double dt) {
    if (!initialized_) return;
    t_ = std::min(t_ + dt, T_);
  }

  void evaluate(Eigen::Vector2d &pos, Eigen::Vector2d &vel,
                Eigen::Vector2d &acc) const {
    if (!initialized_) {
      pos.setZero();
      vel.setZero();
      acc.setZero();
      return;
    }

    const double tau = (T_ > 1e-6) ? std::clamp(t_ / T_, 0.0, 1.0) : 1.0;
    const double tau2 = tau * tau;
    const double tau3 = tau2 * tau;
    const double tau4 = tau3 * tau;
    const double tau5 = tau4 * tau;

    pos = a_vec_ * tau5 + b_vec_ * tau4 + c_vec_ * tau3 + d_vec_ * tau2 +
          e_vec_ * tau + f_vec_;

    const double inv_T = (T_ > 1e-6) ? (1.0 / T_) : 0.0;
    const double inv_T2 = inv_T * inv_T;

    vel = (5.0 * a_vec_ * tau4 + 4.0 * b_vec_ * tau3 + 3.0 * c_vec_ * tau2 +
           2.0 * d_vec_ * tau + e_vec_) *
          inv_T;
    acc = (20.0 * a_vec_ * tau3 + 12.0 * b_vec_ * tau2 + 6.0 * c_vec_ * tau +
           2.0 * d_vec_) *
          inv_T2;
  }

  void evaluate(Eigen::Vector2d &pos, Eigen::Vector2d &vel) const {
    Eigen::Vector2d acc;
    evaluate(pos, vel, acc);
  }

  bool isFinished() const { return t_ >= T_; }
  bool initialized() const { return initialized_; }

private:
  void computeCoefficients() {
    const double T2 = T_ * T_;
    f_vec_ = p0_;
    e_vec_ = v0_ * T_;
    d_vec_ = 0.5 * a0_ * T2;

    const Eigen::Vector2d dp = p1_ - p0_;
    const Eigen::Vector2d v0_T = v0_ * T_;
    const Eigen::Vector2d v1_T = v1_ * T_;
    const Eigen::Vector2d a0_T2 = a0_ * T2;
    const Eigen::Vector2d a1_T2 = a1_ * T2;

    a_vec_ = 6.0 * dp - 3.0 * (v0_T + v1_T) + 0.5 * (a1_T2 - a0_T2);
    b_vec_ = -15.0 * dp + 8.0 * v0_T + 7.0 * v1_T + 1.5 * a0_T2 - a1_T2;
    c_vec_ = 10.0 * dp - 6.0 * v0_T - 4.0 * v1_T - 1.5 * a0_T2 + 0.5 * a1_T2;
  }

  Eigen::Vector2d p0_{Eigen::Vector2d::Zero()};
  Eigen::Vector2d v0_{Eigen::Vector2d::Zero()};
  Eigen::Vector2d a0_{Eigen::Vector2d::Zero()};
  Eigen::Vector2d p1_{Eigen::Vector2d::Zero()};
  Eigen::Vector2d v1_{Eigen::Vector2d::Zero()};
  Eigen::Vector2d a1_{Eigen::Vector2d::Zero()};

  double T_{0.015};
  double t_{0.015};
  bool initialized_{false};

  Eigen::Vector2d a_vec_{Eigen::Vector2d::Zero()};
  Eigen::Vector2d b_vec_{Eigen::Vector2d::Zero()};
  Eigen::Vector2d c_vec_{Eigen::Vector2d::Zero()};
  Eigen::Vector2d d_vec_{Eigen::Vector2d::Zero()};
  Eigen::Vector2d e_vec_{Eigen::Vector2d::Zero()};
  Eigen::Vector2d f_vec_{Eigen::Vector2d::Zero()};
};

} // namespace crane_x7
