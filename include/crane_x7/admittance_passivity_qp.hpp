#pragma once

#include <Eigen/Dense>
#include <algorithm>
#include <chrono>
#include <iostream>
#include <optional>
#if defined(__GNUC__) && (__GNUC__ >= 13)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdangling-reference"
#endif
#include <proxsuite/proxqp/dense/dense.hpp>
#if defined(__GNUC__) && (__GNUC__ >= 13)
#pragma GCC diagnostic pop
#endif
#include <string>

namespace crane_x7 {

struct PassivityQPResult {
  bool success{false};
  Eigen::Vector2d optimal_rates{Eigen::Vector2d::Zero()};
  double stability_margin{0.0};
  double cost{0.0};
  int iterations{0};
  int status{0};
  double solve_time_us{0.0};
  std::string status_msg{"UNINITIALIZED"};
};

class AdmittancePassivityQPSolver {
public:
  AdmittancePassivityQPSolver() : qp_(2, 0, 1, true) {
    qp_.settings.eps_abs = 1e-7;
    qp_.settings.eps_rel = 1e-7;
    qp_.settings.max_iter = 50;
    qp_.settings.verbose = false;

    weights_ = Eigen::Vector2d(1.0, 1.0);
    h_ = Eigen::Matrix2d::Identity();
  }

  void setWeights(double w_d, double w_k) {
    weights_ = Eigen::Vector2d(std::max(1e-4, w_d), std::max(1e-4, w_k));
    h_ = weights_.asDiagonal();
  }

  [[nodiscard]] const Eigen::Vector2d &weights() const { return weights_; }
  [[nodiscard]] const PassivityQPResult &lastResult() const { return last_result_; }

  Eigen::Vector2d solve(const Eigen::Vector2d &target,
                        const Eigen::Vector2d &lower,
                        const Eigen::Vector2d &upper,
                        double gamma,
                        double rhs_stability) {
    const auto t_start = std::chrono::high_resolution_clock::now();
    last_result_ = PassivityQPResult();

    Eigen::Vector2d lower_safe = lower;
    Eigen::Vector2d upper_safe = upper;
    for (int j = 0; j < 2; ++j) {
      if (lower_safe(j) > upper_safe(j)) {
        const double mid = 0.5 * (lower_safe(j) + upper_safe(j));
        lower_safe(j) = mid;
        upper_safe(j) = mid;
      }
    }

    const Eigen::Vector2d g = -weights_.cwiseProduct(target);
    Eigen::Matrix<double, 1, 2> c;
    c << gamma, 1.0;
    Eigen::Matrix<double, 1, 1> l_c;
    l_c << -1e20;
    Eigen::Matrix<double, 1, 1> u_c;
    u_c << rhs_stability;

    qp_.init(h_, g, std::nullopt, std::nullopt, c, l_c, u_c, lower_safe, upper_safe);
    qp_.solve();

    const auto t_end = std::chrono::high_resolution_clock::now();
    last_result_.solve_time_us =
        std::chrono::duration<double, std::micro>(t_end - t_start).count();
    last_result_.status = static_cast<int>(qp_.results.info.status);
    last_result_.iterations = static_cast<int>(qp_.results.info.iter);

    if (qp_.results.info.status == proxsuite::proxqp::QPSolverOutput::PROXQP_SOLVED) {
      last_result_.optimal_rates = qp_.results.x;
      last_result_.stability_margin =
          gamma * last_result_.optimal_rates(0) + last_result_.optimal_rates(1) - rhs_stability;
      const Eigen::Vector2d diff = last_result_.optimal_rates - target;
      last_result_.cost =
          0.5 * (weights_(0) * diff(0) * diff(0) + weights_(1) * diff(1) * diff(1));
      last_result_.success = true;
      last_result_.status_msg = "PROXQP_SOLVED";
      return last_result_.optimal_rates;
    }

    last_result_.success = false;
    last_result_.status_msg = "QP_FALLBACK_CLAMPED (status=" + std::to_string(last_result_.status) + ")";

    Eigen::Vector2d fallback(std::clamp(target(0), lower_safe(0), upper_safe(0)),
                             std::clamp(target(1), lower_safe(1), upper_safe(1)));
    double violation = gamma * fallback(0) + fallback(1) - rhs_stability;
    if (violation > 0.0) {
      fallback(1) = std::clamp(rhs_stability - gamma * fallback(0), lower_safe(1), upper_safe(1));
      violation = gamma * fallback(0) + fallback(1) - rhs_stability;
      if (violation > 0.0 && std::abs(gamma) > 1e-6) {
        fallback(0) = std::clamp((rhs_stability - fallback(1)) / gamma, lower_safe(0), upper_safe(0));
      }
    }

    last_result_.optimal_rates = fallback;
    last_result_.stability_margin = gamma * fallback(0) + fallback(1) - rhs_stability;
    return fallback;
  }

private:
  Eigen::Vector2d weights_{1.0, 1.0};
  Eigen::Matrix2d h_{Eigen::Matrix2d::Identity()};
  mutable proxsuite::proxqp::dense::QP<double> qp_;
  PassivityQPResult last_result_;
};

} // namespace crane_x7
