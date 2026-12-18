#pragma once

#include "crane_x7/lstm_approximator.hpp"
#include "crane_x7/robot_model.hpp"
#include <Eigen/Dense>
#include <memory>
#include <string>

namespace crane_x7 {

struct AdaptiveEnergyGains {
  int n = 2;

  Eigen::VectorXd lambda;

  double E2_lower = 1.0;
  double E2_upper = 5.0;
  double epsilon1 = 0.5;
  double epsilon2 = 0.5;
  double E2_init = 2.5;

  Eigen::VectorXd gamma_p;
  Eigen::VectorXd eta_p;
  Eigen::VectorXd p_bar_0;
  Eigen::VectorXd p_bar_min;
  Eigen::VectorXd p_bar_max;

  Eigen::VectorXd gamma_kappa;
  Eigen::VectorXd eta_kappa;
  Eigen::VectorXd kappa_0;
  Eigen::VectorXd kappa_min;
  Eigen::VectorXd kappa_max;
  Eigen::VectorXd s_deadband;

  Eigen::VectorXd gamma_K;
  Eigen::VectorXd eta_K;
  Eigen::VectorXd K_0;
  Eigen::VectorXd K_min;
  Eigen::VectorXd K_max;

  Eigen::VectorXd D_v;
  double max_edot = 1.0;
  bool compensate_gravity = true;
  bool use_deep_lstm = false;
  double max_torque = 10.0;
  Eigen::VectorXd max_torque_vec;

  AdaptiveEnergyGains();
  explicit AdaptiveEnergyGains(int dof);
};

class AdaptiveEnergyController {
public:
  using VectorXd = Eigen::VectorXd;
  using MatrixXd = Eigen::MatrixXd;

  explicit AdaptiveEnergyController(
      const AdaptiveEnergyGains &gains = AdaptiveEnergyGains(2));
  ~AdaptiveEnergyController() = default;

  void setGains(const AdaptiveEnergyGains &gains);
  const AdaptiveEnergyGains &gains() const { return gains_; }

  void reset();
  void setTankEnergy(double E2);

  bool loadLSTMWeights(const std::string &weights_path);
  void enableLSTM(bool enable) { use_lstm_ = enable; }
  bool isLSTMEnabled() const { return use_lstm_; }
  LSTMApproximator &lstm() { return lstm_; }

  VectorXd compute(const VectorXd &q, const VectorXd &qdot, const VectorXd &qd,
                   const VectorXd &qd_dot, RobotModel &model, double t,
                   double dt);

  static double computeSaturationF(double E2, double E2_lower, double E2_upper,
                                   double eps1, double eps2);

  static double project(double phi, double x, double x_min, double x_max);

  double tankEnergy() const { return E2_; }
  double tankState() const { return T_state_; }
  double saturationF() const { return last_f_E2_; }

  const VectorXd &slidingSurface() const { return last_s_; }
  const VectorXd &trackingError() const { return last_e_; }
  const VectorXd &trackingErrorDot() const { return last_e_dot_; }
  const VectorXd &powerFlow() const { return last_p_; }
  const VectorXd &powerFlowUpperBound() const { return p_bar_hat_; }
  const VectorXd &valveGain() const { return last_psi_; }
  const VectorXd &adaptiveKappa() const { return kappa_hat_; }
  const VectorXd &adaptiveKComp() const { return K_hat_; }
  const VectorXd &lstmCompTorque() const { return last_tau_lstm_; }
  const VectorXd &rawControlTorque() const { return last_tau_star_; }
  const VectorXd &commandedTorque() const { return last_tau_; }

private:
  AdaptiveEnergyGains gains_;

  double T_state_{0.0};
  double E2_{0.0};
  VectorXd p_bar_hat_;
  VectorXd kappa_hat_;
  VectorXd K_hat_;

  bool use_lstm_{false};
  LSTMApproximator lstm_;

  double last_f_E2_{0.0};
  VectorXd last_e_;
  VectorXd last_e_dot_;
  VectorXd last_s_;
  VectorXd last_p_;
  VectorXd last_psi_;
  VectorXd last_tau_lstm_;
  VectorXd last_tau_star_;
  VectorXd last_tau_;
};

} // namespace crane_x7
