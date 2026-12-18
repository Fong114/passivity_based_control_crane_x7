#include "crane_x7/adaptive_energy_controller.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>

namespace crane_x7 {

AdaptiveEnergyGains::AdaptiveEnergyGains() : AdaptiveEnergyGains(2) {}

AdaptiveEnergyGains::AdaptiveEnergyGains(int dof) : n(dof) {
  lambda = Eigen::VectorXd::Constant(n, 1.0);

  E2_lower = 1.0;
  E2_upper = 3.0;
  epsilon1 = 0.5;
  epsilon2 = 0.5;
  E2_init = 2.0;

  gamma_p = Eigen::VectorXd::Constant(n, 1.0);
  eta_p = Eigen::VectorXd::Constant(n, 0.5);
  p_bar_0 = Eigen::VectorXd::Constant(n, 0.1);
  p_bar_min = Eigen::VectorXd::Constant(n, 0.0);
  p_bar_max = Eigen::VectorXd::Constant(n, 0.2);

  if (n == 3) {
    gamma_kappa = Eigen::Vector3d(2.0, 2.0, 0.1);
    eta_kappa = Eigen::Vector3d(1.0, 1.0, 0.01);
    kappa_0 = Eigen::Vector3d(0.5, 0.5, 0.001);
    kappa_min = Eigen::Vector3d(0.1, 0.1, 0.001);
    kappa_max = Eigen::Vector3d(3.0, 3.0, 0.5);
  } else {
    gamma_kappa = Eigen::VectorXd::Constant(n, 2.0);
    eta_kappa = Eigen::VectorXd::Constant(n, 1.0);
    kappa_0 = Eigen::VectorXd::Constant(n, 0.5);
    kappa_min = Eigen::VectorXd::Constant(n, 0.1);
    kappa_max = Eigen::VectorXd::Constant(n, 3.0);
  }
  s_deadband = Eigen::VectorXd::Constant(n, 0.15);

  gamma_K = Eigen::VectorXd::Constant(n, 10.0);
  eta_K = Eigen::VectorXd::Constant(n, 1.0);
  K_0 = Eigen::VectorXd::Constant(n, 10.0);
  K_min = Eigen::VectorXd::Constant(n, 0.1);
  K_max = Eigen::VectorXd::Constant(n, 20.0);

  D_v = Eigen::VectorXd::Zero(n);
  compensate_gravity = true;
  use_deep_lstm = false;
  max_torque = 10.0;
  max_torque_vec = Eigen::VectorXd::Zero(n);
  if (n == 2) {
    max_torque_vec(0) = 10.0;
    max_torque_vec(1) = 4.0;
  } else if (n >= 3) {
    max_torque_vec(0) = 10.0;
    max_torque_vec(1) = 10.0;
    max_torque_vec(2) = 4.0;
    for (int i = 3; i < n; ++i) {
      max_torque_vec(i) = 4.0;
    }
  } else {
    max_torque_vec = Eigen::VectorXd::Constant(n, 10.0);
  }
}

AdaptiveEnergyController::AdaptiveEnergyController(
    const AdaptiveEnergyGains &gains)
    : gains_(gains), lstm_(12, 64, 3) {
  reset();
}

void AdaptiveEnergyController::setGains(const AdaptiveEnergyGains &gains) {
  gains_ = gains;
  const int n = gains_.n;

  if (gains_.lambda.size() != n)
    gains_.lambda = Eigen::VectorXd::Constant(n, 1.0);

  if (gains_.gamma_p.size() != n)
    gains_.gamma_p = Eigen::VectorXd::Constant(n, 1.0);
  if (gains_.eta_p.size() != n)
    gains_.eta_p = Eigen::VectorXd::Constant(n, 0.5);
  if (gains_.p_bar_0.size() != n)
    gains_.p_bar_0 = Eigen::VectorXd::Constant(n, 0.1);
  if (gains_.p_bar_min.size() != n)
    gains_.p_bar_min = Eigen::VectorXd::Constant(n, 0.0);
  if (gains_.p_bar_max.size() != n)
    gains_.p_bar_max = Eigen::VectorXd::Constant(n, 0.2);

  if (gains_.gamma_kappa.size() != n)
    gains_.gamma_kappa = (n >= 3) ? Eigen::Vector3d(2.0, 2.0, 0.1)
                                  : Eigen::VectorXd::Constant(n, 2.0);
  if (gains_.eta_kappa.size() != n)
    gains_.eta_kappa = (n >= 3) ? Eigen::Vector3d(1.0, 1.0, 0.01)
                                : Eigen::VectorXd::Constant(n, 1.0);
  if (gains_.kappa_0.size() != n)
    gains_.kappa_0 = (n >= 3) ? Eigen::Vector3d(0.5, 0.5, 0.001)
                              : Eigen::VectorXd::Constant(n, 0.5);
  if (gains_.kappa_min.size() != n)
    gains_.kappa_min = (n >= 3) ? Eigen::Vector3d(0.1, 0.1, 0.001)
                                : Eigen::VectorXd::Constant(n, 0.1);
  if (gains_.kappa_max.size() != n)
    gains_.kappa_max = (n >= 3) ? Eigen::Vector3d(3.0, 3.0, 0.5)
                                : Eigen::VectorXd::Constant(n, 3.0);
  if (gains_.s_deadband.size() != n)
    gains_.s_deadband = Eigen::VectorXd::Constant(n, 0.15);

  if (gains_.gamma_K.size() != n)
    gains_.gamma_K = Eigen::VectorXd::Constant(n, 10.0);
  if (gains_.eta_K.size() != n)
    gains_.eta_K = Eigen::VectorXd::Constant(n, 1.0);
  if (gains_.K_0.size() != n)
    gains_.K_0 = Eigen::VectorXd::Constant(n, 10.0);
  if (gains_.K_min.size() != n)
    gains_.K_min = Eigen::VectorXd::Constant(n, 0.1);
  if (gains_.K_max.size() != n)
    gains_.K_max = Eigen::VectorXd::Constant(n, 20.0);

  if (gains_.D_v.size() != n)
    gains_.D_v = Eigen::VectorXd::Zero(n);

  use_lstm_ = gains_.use_deep_lstm;
}

void AdaptiveEnergyController::reset() {
  const int n = gains_.n;
  setGains(gains_);

  setTankEnergy(gains_.E2_init);

  p_bar_hat_ = gains_.p_bar_0;
  kappa_hat_ = gains_.kappa_0;
  K_hat_ = gains_.K_0;

  lstm_.reset();
  use_lstm_ = gains_.use_deep_lstm;

  last_f_E2_ = 0.0;
  last_e_ = VectorXd::Zero(n);
  last_e_dot_ = VectorXd::Zero(n);
  last_s_ = VectorXd::Zero(n);
  last_p_ = VectorXd::Zero(n);
  last_psi_ = VectorXd::Ones(n);
  last_tau_lstm_ = VectorXd::Zero(n);
  last_tau_star_ = VectorXd::Zero(n);
  last_tau_ = VectorXd::Zero(n);
}

void AdaptiveEnergyController::setTankEnergy(double E2) {
  E2_ = std::max(E2, 1e-6);
  T_state_ = std::sqrt(2.0 * E2_);
}

bool AdaptiveEnergyController::loadLSTMWeights(
    const std::string &weights_path) {
  bool success = lstm_.loadWeights(weights_path);
  if (success) {
    use_lstm_ = true;
  }
  return success;
}

double AdaptiveEnergyController::computeSaturationF(double E2, double E2_lower,
                                                    double E2_upper,
                                                    double eps1, double eps2) {
  if (E2 > E2_upper) {
    return 1.0;
  } else if (E2 > E2_upper - eps1) {
    double f1 = 1.0 - std::cos((M_PI / eps1) * (E2 - E2_upper + eps1));
    return 0.5 * f1;
  } else if (E2 >= E2_lower + eps2) {
    return 0.0;
  } else if (E2 >= E2_lower) {
    double f2 = 1.0 - std::cos((M_PI / eps2) * (E2 - E2_lower - eps2));
    return -0.5 * f2;
  } else {
    return -1.0;
  }
}

double AdaptiveEnergyController::project(double phi, double x, double x_min,
                                         double x_max) {
  if (x >= x_max && phi > 0.0) {
    return 0.0;
  }
  if (x <= x_min && phi < 0.0) {
    return 0.0;
  }
  return phi;
}

AdaptiveEnergyController::VectorXd
AdaptiveEnergyController::compute(const VectorXd &q, const VectorXd &qdot,
                                  const VectorXd &qd, const VectorXd &qd_dot,
                                  RobotModel &model, double t, double dt) {
  (void)t;
  const int n = gains_.n;

  VectorXd e = qd - q;
  VectorXd e_dot = qd_dot - qdot;
  VectorXd s = e_dot + gains_.lambda.cwiseProduct(e);

  last_e_ = e;
  last_e_dot_ = e_dot;
  last_s_ = s;

  double f_E2 = computeSaturationF(E2_, gains_.E2_lower, gains_.E2_upper,
                                   gains_.epsilon1, gains_.epsilon2);
  last_f_E2_ = f_E2;

  VectorXd p(n);
  VectorXd psi(n);
  VectorXd phi_p(n);
  VectorXd phi_kappa(n);
  VectorXd phi_K(n);

  double tank_valve = 1.0;
  if (E2_ <= gains_.E2_lower) {
    tank_valve = 0.0;
  } else if (E2_ < gains_.E2_lower + gains_.epsilon2) {
    tank_valve = (E2_ - gains_.E2_lower) / std::max(1e-6, gains_.epsilon2);
  }

  for (int i = 0; i < n; ++i) {
    p(i) = qdot(i) * kappa_hat_(i) * s(i);

    if (p(i) > p_bar_hat_(i) && p(i) > 1e-9) {
      psi(i) = p_bar_hat_(i) / p(i);
    } else {
      psi(i) = 1.0;
    }
    psi(i) = std::min(psi(i), tank_valve);
    psi(i) = std::clamp(psi(i), 0.0, 1.0);

    double s_eff = std::max(0.0, std::abs(s(i)) - gains_.s_deadband(i));
    phi_p(i) = (1.0 - psi(i)) * gains_.gamma_p(i) * std::abs(s(i)) -
               gains_.eta_p(i) * (p_bar_hat_(i) - gains_.p_bar_0(i));
    phi_kappa(i) = psi(i) * gains_.gamma_kappa(i) * s_eff -
                   gains_.eta_kappa(i) * (kappa_hat_(i) - gains_.kappa_0(i));
    phi_K(i) = gains_.gamma_K(i) * std::abs(f_E2) -
               gains_.eta_K(i) * (K_hat_(i) - gains_.K_0(i));
  }

  last_p_ = p;
  last_psi_ = psi;

  VectorXd tau_star = psi.cwiseProduct(kappa_hat_).cwiseProduct(s);
  last_tau_star_ = tau_star;

  double dissipation_term = 0.0;
  for (int i = 0; i < n; ++i) {
    dissipation_term += qdot(i) * K_hat_(i) * f_E2 * qdot(i);
  }
  double work_term = qdot.dot(tau_star);
  double E2_dot = -dissipation_term - work_term;

  if (dt > 0.0) {
    E2_ += E2_dot * dt;
    E2_ = std::clamp(E2_, gains_.E2_lower, gains_.E2_upper);
    T_state_ = std::sqrt(2.0 * E2_);

    for (int i = 0; i < n; ++i) {
      double p_dot = project(phi_p(i), p_bar_hat_(i), gains_.p_bar_min(i),
                             gains_.p_bar_max(i));
      p_bar_hat_(i) += p_dot * dt;
      p_bar_hat_(i) =
          std::clamp(p_bar_hat_(i), gains_.p_bar_min(i), gains_.p_bar_max(i));

      double kappa_dot = project(phi_kappa(i), kappa_hat_(i),
                                 gains_.kappa_min(i), gains_.kappa_max(i));
      kappa_hat_(i) += kappa_dot * dt;
      kappa_hat_(i) =
          std::clamp(kappa_hat_(i), gains_.kappa_min(i), gains_.kappa_max(i));

      double K_dot =
          project(phi_K(i), K_hat_(i), gains_.K_min(i), gains_.K_max(i));
      K_hat_(i) += K_dot * dt;
      K_hat_(i) = std::clamp(K_hat_(i), gains_.K_min(i), gains_.K_max(i));
    }
  }

  VectorXd tau = tau_star;
  if (gains_.compensate_gravity && model.hasModel()) {
    model.setState(q, qdot);
    model.updateKinematics();
    VectorXd G = model.gravityVector();
    tau += G;
  }

  for (int i = 0; i < n; ++i) {
    double limit = (gains_.max_torque_vec.size() == n)
                       ? gains_.max_torque_vec(i)
                       : gains_.max_torque;
    tau(i) = std::clamp(tau(i), -limit, limit);
  }

  last_tau_ = tau;
  return tau;
}

} // namespace crane_x7
