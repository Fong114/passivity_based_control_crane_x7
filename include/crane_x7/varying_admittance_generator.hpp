#pragma once

#include "crane_x7/admittance_passivity_qp.hpp"

#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <cmath>

namespace crane_x7 {

template <int Dim = 2>
class VaryingAdmittanceGenerator {
 public:
  using Vector = Eigen::Matrix<double, Dim, 1>;
  using Matrix = Eigen::Matrix<double, Dim, Dim>;

  struct Params {
    Vector M;
    Vector D_init;
    Vector K_init;

    Vector D_min;
    Vector D_max;
    Vector K_min;
    Vector K_max;

    Vector dD_max;
    Vector dD_min;
    Vector dK_max;
    Vector dK_min;

    Vector lambda_D;
    Vector lambda_K;

    Vector gamma;
    Vector epsilon2;
    Vector epsilon3;

    double F0{0.04};
    double phi{1e-6};
    double max_vel{0.45};
    double alpha_relax{1.5};

    Params() {
      if constexpr (Dim == 3) {
        M << 1.0, 1.0, 0.5;
        D_init << 5.0, 5.0, 1.0;
        K_init << 5.0, 5.0, 0.5;
        D_min << 1.5, 1.5, 0.75;
        D_max << 40.0, 40.0, 10.0;
        K_min << 0.5, 0.5, 0.25;
        K_max << 40.0, 40.0, 10.0;
        dD_max << 50.0, 50.0, 10.0;
        dD_min << -50.0, -50.0, -10.0;
        dK_max << 50.0, 50.0, 10.0;
        dK_min << -50.0, -50.0, -10.0;
        lambda_D << 15.0, 7.5, 7.5;
        lambda_K << 28.0, 14.0, 14.0;
        gamma << 1.0, 1.0, 1.0;
        epsilon2 << 0.5, 0.5, 0.5;
        epsilon3 << 0.5, 0.5, 0.5;
      } else {
        M = Vector::Constant(1.0);
        D_init = Vector::Constant(5.0);
        K_init = Vector::Constant(5.0);
        D_min = Vector::Constant(1.5);
        D_max = Vector::Constant(40.0);
        K_min = Vector::Constant(0.5);
        K_max = Vector::Constant(40.0);
        dD_max = Vector::Constant(50.0);
        dD_min = Vector::Constant(-50.0);
        dK_max = Vector::Constant(50.0);
        dK_min = Vector::Constant(-50.0);
        lambda_D = Vector::Constant(15.0);
        lambda_K = Vector::Constant(28.0);
        gamma = Vector::Constant(1.0);
        epsilon2 = Vector::Constant(0.5);
        epsilon3 = Vector::Constant(0.5);
      }
    }
  };

  VaryingAdmittanceGenerator() {
    initFromParams(params_);
    reset(Vector::Zero());
  }

  explicit VaryingAdmittanceGenerator(const Params &params) : params_(params) {
    initFromParams(params_);
    reset(Vector::Zero());
  }

  void reset(const Vector &initial_pos) {
    x_ = initial_pos;
    v_ = Vector::Zero();
    a_ = Vector::Zero();

    d_ = params_.D_init;
    k_ = params_.K_init;
    d_d_ = Vector::Zero();
    d_k_ = Vector::Zero();
    d_d_nom_ = Vector::Zero();
    d_k_nom_ = Vector::Zero();
    mu_ = 1.0;

    updateMatrices();
  }

  void setParameters(const Vector &mass, const Vector &damping,
                     const Vector &stiffness) {
    params_.M = mass;
    params_.D_init = damping;
    params_.K_init = stiffness;
    d_ = damping;
    k_ = stiffness;
    initFromParams(params_);
  }

  double computeConflictIndex(const Vector &f_tau, const Vector &f_ext) const {
    const double f_ext_norm = f_ext.norm();
    if (f_ext_norm < 1e-4) {
      return 1.0;
    }

    const double f_tau_norm = f_tau.norm();
    if (f_tau_norm < 1e-6) {
      return 0.0;
    }

    const double mu =
        f_tau.dot(f_ext) / (f_tau_norm * f_ext_norm + params_.phi);
    return std::clamp(mu, -1.0, 1.0);
  }

  void update(const Vector &x_hat, const Vector &x_hat_dot, const Vector &f_ext,
              const Vector &f_tau, double dt) {
    if (dt <= 0.0) {
      return;
    }

    mu_ = computeConflictIndex(f_tau, f_ext);

    Vector m_f = Vector::Zero();
    for (int i = 0; i < Dim; ++i) {
      const double f_abs = std::abs(f_ext(i));
      if (f_abs > params_.F0) {
        m_f(i) = f_abs - params_.F0;
      }
    }

    for (int i = 0; i < Dim; ++i) {
      d_d_nom_(i) = params_.lambda_D(i) * mu_ * m_f(i);
      d_k_nom_(i) = params_.lambda_K(i) * mu_ * m_f(i);
    }

    for (int i = 0; i < Dim; ++i) {
      double dD_max_i =
          std::min(params_.dD_max(i), (params_.D_max(i) - d_(i)) / dt);
      double dD_min_i =
          std::max(params_.dD_min(i), (params_.D_min(i) - d_(i)) / dt);
      if (dD_max_i < dD_min_i) {
        dD_max_i = dD_min_i;
      }

      double dK_max_i =
          std::min(params_.dK_max(i), (params_.K_max(i) - k_(i)) / dt);
      double dK_min_i =
          std::max(params_.dK_min(i), (params_.K_min(i) - k_(i)) / dt);
      if (dK_max_i < dK_min_i) {
        dK_max_i = dK_min_i;
      }

      const Eigen::Vector2d target_rate(d_d_nom_(i), d_k_nom_(i));
      const Eigen::Vector2d lower_bound(dD_min_i, dK_min_i);
      const Eigen::Vector2d upper_bound(dD_max_i, dK_max_i);

      const double gamma_i = params_.gamma(i);
      const double rhs_stability =
          2.0 * gamma_i * k_(i) - gamma_i * params_.epsilon3(i);
      const Eigen::Vector2d feasible_rate = qp_solvers_[i].solve(
          target_rate, lower_bound, upper_bound, gamma_i, rhs_stability);

      d_d_(i) = feasible_rate(0);
      d_k_(i) = feasible_rate(1);

      d_(i) =
          std::clamp(d_(i) + d_d_(i) * dt, params_.D_min(i), params_.D_max(i));
      k_(i) =
          std::clamp(k_(i) + d_k_(i) * dt, params_.K_min(i), params_.K_max(i));
    }

    updateMatrices();

    const Vector pos_error = x_ - x_hat;
    const Vector vel_error = v_ - x_hat_dot;
    a_ = M_inv_ * (f_ext - D_ * vel_error - K_ * pos_error);
    v_ += a_ * dt;

    const double v_norm = v_.norm();
    if (v_norm > params_.max_vel) {
      v_ = v_ * (params_.max_vel / v_norm);
    }

    x_ += v_ * dt;
  }

  void update(const Vector &x_hat, const Vector &x_hat_dot, const Vector &f_ext,
              double dt) {
    update(x_hat, x_hat_dot, f_ext, Vector::Zero(), dt);
  }

  const Vector &position() const { return x_; }
  const Vector &velocity() const { return v_; }
  const Vector &acceleration() const { return a_; }

  void setPositionAndVelocity(const Vector &pos, const Vector &vel) {
    x_ = pos;
    v_ = vel;
  }

  const Matrix &M_d() const { return M_; }
  const Matrix &D_d() const { return D_; }
  const Matrix &K_d() const { return K_; }

  const Vector &damping() const { return d_; }
  const Vector &stiffness() const { return k_; }
  const Vector &dampingRate() const { return d_d_; }
  const Vector &stiffnessRate() const { return d_k_; }
  const Vector &nominalDampingRate() const { return d_d_nom_; }
  const Vector &nominalStiffnessRate() const { return d_k_nom_; }

  double conflictIndex() const { return mu_; }

  const AdmittancePassivityQPSolver &qpSolver(int dim) const {
    return qp_solvers_[dim];
  }
  const PassivityQPResult &lastQPResult(int dim) const {
    return qp_solvers_[dim].lastResult();
  }

  const Params &params() const { return params_; }
  void setParams(const Params &params) {
    params_ = params;
    initFromParams(params_);
  }

  void decayToHold(const Vector &target_damping, const Vector &target_stiffness,
                   double dt) {
    if (dt <= 0.0) {
      return;
    }

    for (int i = 0; i < Dim; ++i) {
      const double target_d =
          std::clamp(target_damping(i), params_.D_min(i), params_.D_max(i));
      const double target_k =
          std::clamp(target_stiffness(i), params_.K_min(i), params_.K_max(i));

      const double d_step = std::clamp(target_d - d_(i), params_.dD_min(i) * dt,
                                       params_.dD_max(i) * dt);
      const double k_step = std::clamp(target_k - k_(i), params_.dK_min(i) * dt,
                                       params_.dK_max(i) * dt);

      d_(i) = std::clamp(d_(i) + d_step, params_.D_min(i), params_.D_max(i));
      k_(i) = std::clamp(k_(i) + k_step, params_.K_min(i), params_.K_max(i));
    }

    updateMatrices();
  }

 private:
  void initFromParams(const Params &params) {
    M_ = params.M.asDiagonal();
    M_inv_ = params.M.cwiseInverse().asDiagonal();
    d_ = params.D_init;
    k_ = params.K_init;
    updateMatrices();
  }

  void updateMatrices() {
    D_ = d_.asDiagonal();
    K_ = k_.asDiagonal();
  }

  Params params_;
  std::array<AdmittancePassivityQPSolver, Dim> qp_solvers_;

  Matrix M_{Matrix::Identity()};
  Matrix M_inv_{Matrix::Identity()};
  Matrix D_{Matrix::Identity()};
  Matrix K_{Matrix::Identity()};

  Vector x_{Vector::Zero()};
  Vector v_{Vector::Zero()};
  Vector a_{Vector::Zero()};

  Vector d_{Vector::Zero()};
  Vector k_{Vector::Zero()};
  Vector d_d_{Vector::Zero()};
  Vector d_k_{Vector::Zero()};
  Vector d_d_nom_{Vector::Zero()};
  Vector d_k_nom_{Vector::Zero()};

  double mu_{1.0};
};

using VaryingAdmittanceGenerator2D = VaryingAdmittanceGenerator<2>;
using VaryingAdmittanceGenerator3D = VaryingAdmittanceGenerator<3>;

}  // namespace crane_x7
