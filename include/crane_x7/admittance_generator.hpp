#pragma once

#include <Eigen/Dense>
#include <algorithm>

namespace crane_x7 {

class AdmittanceGenerator {
public:
  using Vector3d = Eigen::Vector3d;
  using Matrix3d = Eigen::Matrix3d;

  AdmittanceGenerator(double mass = 2.0, double damping = 5.0,
                      double stiffness = 10.0) {
    setParams(mass, damping, stiffness);
    reset(Vector3d::Zero());
  }

  void setParams(double mass, double damping, double stiffness = 10.0) {
    m_ = Matrix3d::Identity() * mass;
    m_inv_ = Matrix3d::Identity() * (1.0 / mass);
    d_ = Matrix3d::Identity() * damping;
    k_ = Matrix3d::Identity() * stiffness;
  }

  void reset(const Vector3d &p0) {
    p_ = p0;
    v_ = Vector3d::Zero();
    a_ = Vector3d::Zero();
  }

  void setState(const Vector3d &pos, const Vector3d &vel) {
    p_ = pos;
    v_ = vel;
    a_ = Vector3d::Zero();
  }

  void update(const Vector3d &x_hat, const Vector3d &x_hat_dot,
              const Vector3d &x_hat_ddot, const Vector3d &f_ext, double dt) {
    (void)x_hat_ddot;
    const Vector3d pos_err = p_ - x_hat;
    const Vector3d vel_err = v_ - x_hat_dot;
    a_ = m_inv_ * (f_ext - d_ * vel_err - k_ * pos_err);

    v_ += a_ * dt;
    p_ += v_ * dt;
  }

  void update(const Vector3d &x_hat, const Vector3d &x_hat_dot,
              const Vector3d &f_ext, double dt) {
    update(x_hat, x_hat_dot, Vector3d::Zero(), f_ext, dt);
  }

  const Vector3d &position() const { return p_; }
  const Vector3d &velocity() const { return v_; }
  const Vector3d &acceleration() const { return a_; }

private:
  Matrix3d m_;
  Matrix3d m_inv_;
  Matrix3d d_;
  Matrix3d k_;

  Vector3d p_{Vector3d::Zero()};
  Vector3d v_{Vector3d::Zero()};
  Vector3d a_{Vector3d::Zero()};
};

} // namespace crane_x7
