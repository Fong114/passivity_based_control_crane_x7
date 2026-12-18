#include <Eigen/Dense>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "geometry_msgs/msg/wrench_stamped.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/joint_state.hpp"
#include "std_msgs/msg/float64_multi_array.hpp"

#include "crane_x7/adaptive_energy_controller.hpp"
#include "crane_x7/async_lstm.hpp"
#include "crane_x7/hold_state_machine.hpp"
#include "crane_x7/lstm_approximator.hpp"
#include "crane_x7/planar_2link.hpp"
#include "crane_x7/quintic_spline.hpp"
#include "crane_x7/robot_model.hpp"
#include "crane_x7/varying_admittance_generator.hpp"

using namespace std::chrono_literals;

namespace {

struct TelemetryRecord {
  double time;
  double q1, q2, qd1, qd2, dq1, dq2, qd_dot1, qd_dot2;
  double tau1, tau2, tau_act1, tau_act2;
  double x_act, y_act, x_des, y_des;
  double x_lstm, y_lstm;
  double fx_ext, fy_ext, f_norm;
  double Dd1, Dd2, Kd1, Kd2;
  double dDd1, dDd2, dKd1, dKd2;
  double conflict_index;
  double E2;
  double kappa1, kappa2;
  double psi1, psi2;
  double cycle_time_us;
  double lstm_time_us;
  double avg_cycle_time_us;
};

struct ControlStateSnapshot {
  Eigen::Vector2d q{Eigen::Vector2d::Zero()};
  Eigen::Vector2d dq{Eigen::Vector2d::Zero()};
  Eigen::Vector2d tau{Eigen::Vector2d::Zero()};
  Eigen::Vector2d x{Eigen::Vector2d::Zero()};
  Eigen::Vector2d dx{Eigen::Vector2d::Zero()};
  Eigen::Matrix2d J{Eigen::Matrix2d::Identity()};
};

}  // namespace

class VaryingAdmittanceControllerNode : public rclcpp::Node {
 public:
  VaryingAdmittanceControllerNode()
      : Node("varying_admittance_controller"), lstm_(4, 64, 4) {
    declare_parameter<std::string>("weights_path", "weights/deep_lstm_motion.bin");
    declare_parameter<std::string>("log_path", "results/varying_admittance_hw.csv");
    declare_parameter<double>("max_torque_j1", 3.5);
    declare_parameter<double>("max_torque_j4", 2.5);

    const std::string weights_path = get_parameter("weights_path").as_string();
    log_path_ = get_parameter("log_path").as_string();
    max_tau_j1_ = get_parameter("max_torque_j1").as_double();
    max_tau_j4_ = get_parameter("max_torque_j4").as_double();

    lstm_loaded_ = lstm_.loadWeights(weights_path);
    if (lstm_loaded_) {
      RCLCPP_INFO(get_logger(), "Loaded Deep LSTM weights from: %s",
                  weights_path.c_str());
    } else {
      RCLCPP_WARN(get_logger(),
                  "Deep LSTM weights not found at %s; running without LSTM feedforward.",
                  weights_path.c_str());
    }

    crane_x7::VaryingAdmittanceGenerator2D::Params adm_params;
    adm_params.M = Eigen::Vector2d(1.0, 1.0);
    adm_params.D_init = Eigen::Vector2d(5.0, 5.0);
    adm_params.K_init = Eigen::Vector2d(5.0, 5.0);
    adm_params.D_min = Eigen::Vector2d(1.0, 1.0);
    adm_params.D_max = Eigen::Vector2d(40.0, 40.0);
    adm_params.K_min = Eigen::Vector2d(0.5, 0.5);
    adm_params.K_max = Eigen::Vector2d(40.0, 40.0);
    adm_params.dD_max = Eigen::Vector2d(50.0, 50.0);
    adm_params.dD_min = Eigen::Vector2d(-50.0, -50.0);
    adm_params.dK_max = Eigen::Vector2d(50.0, 50.0);
    adm_params.dK_min = Eigen::Vector2d(-50.0, -50.0);
    adm_params.lambda_D = Eigen::Vector2d(15.0, 7.5);
    adm_params.lambda_K = Eigen::Vector2d(28.0, 14.0);
    adm_params.gamma = Eigen::Vector2d(1.0, 1.0);
    adm_params.epsilon2 = Eigen::Vector2d(0.5, 0.5);
    adm_params.epsilon3 = Eigen::Vector2d(0.5, 0.5);
    adm_params.F0 = 0.04;
    adm_params.phi = 1e-6;
    adm_params.max_vel = 0.45;
    adm_params.alpha_relax = 1.5;
    varying_admittance_.setParams(adm_params);

    crane_x7::AdaptiveEnergyGains gains(2);
    gains.lambda = Eigen::Vector2d(5.0, 5.0);
    gains.max_edot = 1.0;

    gains.E2_lower = 0.5;
    gains.E2_upper = 3.0;
    gains.epsilon1 = 0.5;
    gains.epsilon2 = 0.5;
    gains.E2_init = 1.0;

    gains.gamma_p = Eigen::Vector2d(1.0, 1.0);
    gains.eta_p = Eigen::Vector2d(0.5, 0.5);
    gains.p_bar_0 = Eigen::Vector2d(0.3, 0.3);
    gains.p_bar_min = Eigen::Vector2d(0.01, 0.01);
    gains.p_bar_max = Eigen::Vector2d(2.0, 2.0);

    gains.gamma_kappa = Eigen::Vector2d(0.5, 0.5);
    gains.eta_kappa = Eigen::Vector2d(2.0, 2.0);
    gains.kappa_0 = Eigen::Vector2d(0.15, 0.15);
    gains.kappa_min = Eigen::Vector2d(0.01, 0.01);
    gains.kappa_max = Eigen::Vector2d(0.5, 0.5);
    gains.s_deadband = Eigen::Vector2d(0.15, 0.15);

    gains.gamma_K = Eigen::Vector2d(10.0, 10.0);
    gains.eta_K = Eigen::Vector2d(1.0, 1.0);
    gains.K_0 = Eigen::Vector2d(10.0, 10.0);
    gains.K_min = Eigen::Vector2d(0.1, 0.1);
    gains.K_max = Eigen::Vector2d(25.0, 25.0);

    gains.max_torque_vec = Eigen::Vector2d(max_tau_j1_, max_tau_j4_);
    gains.compensate_gravity = false;
    gains.use_deep_lstm = false;
    energy_ctrl_.setGains(gains);
    energy_ctrl_.reset();

    joint_state_sub_ = create_subscription<sensor_msgs::msg::JointState>(
        "/joint_states", 10,
        std::bind(&VaryingAdmittanceControllerNode::jointStateCallback, this,
                  std::placeholders::_1));

    wrench_sub_ = create_subscription<geometry_msgs::msg::WrenchStamped>(
        "/leptrino_force_sensor/sensor_wrench", 10,
        std::bind(&VaryingAdmittanceControllerNode::wrenchCallback, this,
                  std::placeholders::_1));

    effort_pub_ = create_publisher<std_msgs::msg::Float64MultiArray>(
        "/forward_effort_controller/commands", 10);
    pos_lock_pub_ = create_publisher<std_msgs::msg::Float64MultiArray>(
        "/forward_position_controller/commands", 10);

    timer_ = create_wall_timer(
        2ms, std::bind(&VaryingAdmittanceControllerNode::controlLoop, this));

    telemetry_buffer_.reserve(kMaxTelemetrySamples);

    if (lstm_loaded_) {
      async_lstm_.setModel(&lstm_);
      async_lstm_.start();
      RCLCPP_INFO(get_logger(), "Started async deterministic LSTM worker.");
    }

    RCLCPP_INFO(get_logger(),
                "CRANE-X7 Varying Admittance Controller (Force Sensor, 500 Hz, dt=2 ms)");
    RCLCPP_INFO(get_logger(), "Telemetry log path: %s", log_path_.c_str());
  }

  ~VaryingAdmittanceControllerNode() override {
    async_lstm_.stop();
    flushTelemetry();
  }

 private:
  static constexpr int kMaxTelemetrySamples{120000};
  static constexpr int kTareSamplesNeeded{750};
  static constexpr double kForceDeadband{0.10};
  static constexpr double kForceFilterAlpha{0.15};
  static constexpr double kMaxDesiredPoseError{0.04};
  static constexpr double kTorqueFilterAlpha{0.10};
  static constexpr double kHoldVelocityFilterAlpha{0.05};
  static constexpr double kHandsOffForceThreshold{0.22};
  static constexpr double kBrakeOpposingForceThreshold{0.60};
  static constexpr double kLstmControlHorizonSec{0.015};
  static constexpr double kCurrentToTorque{1.783};

  static constexpr double kL1{0.250};
  static constexpr double kL2{0.371};
  static constexpr double kQ4Offset{0.8168140899333463};

  void wrenchCallback(const geometry_msgs::msg::WrenchStamped::SharedPtr msg) {
    std::lock_guard<std::mutex> lock(wrench_mutex_);
    const Eigen::Vector3d raw(msg->wrench.force.x, msg->wrench.force.y,
                              msg->wrench.force.z);
    if (!has_sensor_data_) {
      f_sensor_raw_ = raw;
      has_sensor_data_ = true;
    } else {
      constexpr double kSensorFilterAlpha = 0.055;
      f_sensor_raw_ = (1.0 - kSensorFilterAlpha) * f_sensor_raw_ +
                      kSensorFilterAlpha * raw;
    }

    if (!sensor_tared_) {
      tare_accum_ += raw;
      ++tare_sample_count_;
      if (tare_sample_count_ >= kTareSamplesNeeded) {
        f_sensor_bias_ = tare_accum_ / static_cast<double>(tare_sample_count_);
        sensor_tared_ = true;
        RCLCPP_INFO(get_logger(),
                    "Force sensor tare complete: bias = [%.3f, %.3f, %.3f] N",
                    f_sensor_bias_.x(), f_sensor_bias_.y(), f_sensor_bias_.z());
      }
    }
  }

  void jointStateCallback(const sensor_msgs::msg::JointState::SharedPtr msg) {
    if (idx_j1_ < 0 || idx_j4_ < 0) {
      for (size_t i = 0; i < msg->name.size(); ++i) {
        if (msg->name[i] == "crane_x7_shoulder_fixed_part_pan_joint") {
          idx_j1_ = static_cast<int>(i);
        } else if (msg->name[i] ==
                   "crane_x7_upper_arm_revolute_part_rotate_joint") {
          idx_j4_ = static_cast<int>(i);
        }
      }
    }
    if (idx_j1_ < 0 || idx_j4_ < 0) {
      return;
    }

    const size_t max_idx = static_cast<size_t>(std::max(idx_j1_, idx_j4_));
    if (msg->position.size() <= max_idx) {
      return;
    }

    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      q_meas_(0) = msg->position[idx_j1_];
      q_meas_(1) = msg->position[idx_j4_] - kQ4Offset;

      if (msg->velocity.size() > max_idx) {
        const Eigen::Vector2d dq_raw(msg->velocity[idx_j1_],
                                     msg->velocity[idx_j4_]);
        if (!initialized_.load(std::memory_order_acquire)) {
          q_est_ = q_meas_;
          dq_est_ = dq_raw;
          dq_meas_ = dq_raw;
        } else {
          constexpr double kDtSample = 0.002;
          constexpr double kAlphaAb = 0.35;
          constexpr double kBetaAb = 0.01;
          for (int i = 0; i < 2; ++i) {
            const double q_pred = q_est_(i) + dq_est_(i) * kDtSample;
            const double res = q_meas_(i) - q_pred;
            q_est_(i) = q_pred + kAlphaAb * res;
            dq_est_(i) += (kBetaAb / kDtSample) * res;
          }
          dq_meas_ = dq_est_;
        }
      }

      if (msg->effort.size() > max_idx) {
        const Eigen::Vector2d tau_raw(msg->effort[idx_j1_] * kCurrentToTorque,
                                      msg->effort[idx_j4_] * kCurrentToTorque);
        if (!initialized_.load(std::memory_order_acquire)) {
          tau_filtered_ = tau_raw;
          tau_meas_ = tau_raw;
        } else {
          tau_filtered_ = (1.0 - kTorqueFilterAlpha) * tau_filtered_ +
                          kTorqueFilterAlpha * tau_raw;
          tau_meas_ = tau_filtered_;
        }
      }
    }

    if (!initialized_.load(std::memory_order_acquire)) {
      start_time_ = now();
      last_time_ = start_time_;
      elbow_sign_ = (q_meas_(1) < 0.0) ? -1 : 1;

      const Eigen::Vector2d x_init =
          crane_x7::Planar2LinkKinematics::fk(q_meas_(0), q_meas_(1), kL1, kL2);
      x_act_ = x_init;
      x_des_ = x_init;
      dx_des_.setZero();
      x_lstm_ = x_init;
      vx_lstm_.setZero();
      filtered_pos_ = x_init;
      filtered_vel_.setZero();
      quintic_interpolator_.reset(x_init, Eigen::Vector2d::Zero());
      varying_admittance_.reset(x_init);
      hold_state_.reset(x_init);
      hold_anchor_ = x_init;
      f_ext_filtered_.setZero();
      hold_active_ = true;
      qd_ = q_meas_;
      qd_dot_.setZero();

      std_msgs::msg::Float64MultiArray lock_msg;
      lock_msg.data = {-1.5707963, -1.5707963, 0.0, 0.0, -1.5707963, 0.0};
      pos_lock_pub_->publish(lock_msg);

      RCLCPP_INFO(get_logger(),
                  "Connected to robot. Initial pose: (%.3f, %.3f) m | "
                  "q1=%.3f, q4=%.3f rad",
                  x_init(0), x_init(1), q_meas_(0), q_meas_(1));
      initialized_.store(true, std::memory_order_release);
    }
  }

  ControlStateSnapshot sampleControlState() const {
    ControlStateSnapshot snapshot;
    std::lock_guard<std::mutex> lock(state_mutex_);
    snapshot.q = q_meas_;
    snapshot.dq = dq_meas_;
    snapshot.tau = tau_meas_;
    snapshot.x = crane_x7::Planar2LinkKinematics::fk(snapshot.q(0), snapshot.q(1),
                                                     kL1, kL2);
    snapshot.J = crane_x7::Planar2LinkKinematics::jacobian(
        snapshot.q(0), snapshot.q(1), kL1, kL2);
    snapshot.dx = snapshot.J * snapshot.dq;
    return snapshot;
  }

  Eigen::Vector2d readExternalForceBase2D(const Eigen::Vector2d &q_now) {
    Eigen::Vector3d f_sensor_local = Eigen::Vector3d::Zero();
    {
      std::lock_guard<std::mutex> lock(wrench_mutex_);
      if (sensor_tared_) {
        f_sensor_local = f_sensor_raw_ - f_sensor_bias_;
      }
    }

    const double theta_ee = q_now(0) + q_now(1);
    const double c_th = std::cos(theta_ee);
    const double s_th = std::sin(theta_ee);

    Eigen::Matrix3d R_base_ee;
    R_base_ee.col(0) << 0.0, 0.0, -1.0;
    R_base_ee.col(1) << -s_th, c_th, 0.0;
    R_base_ee.col(2) << c_th, s_th, 0.0;

    const Eigen::Vector3d f_base_3d = R_base_ee * f_sensor_local;
    return Eigen::Vector2d(f_base_3d(0), f_base_3d(1));
  }

  double updateReferenceTarget(double dt, double force_norm, bool active_braking,
                               const Eigen::Matrix2d &J) {
    double lstm_time_us = 0.0;
    Eigen::Vector2d pred_pos = x_act_;
    Eigen::Vector2d pred_vel = Eigen::Vector2d::Zero();
    bool has_new_pred = false;

    crane_x7::LstmPredictionSnapshot snap;
    if (lstm_loaded_ && async_lstm_.latest(snap)) {
      pred_pos = snap.pos;
      pred_vel = snap.vel;
      lstm_time_us = snap.elapsed_us;
      if (snap.sequence_id != last_lstm_seq_id_) {
        last_lstm_seq_id_ = snap.sequence_id;
        has_new_pred = true;
        const bool in_startup =
            (now() - start_time_).seconds() < startup_lstm_smoothing_window_sec_;
        const double alpha =
            in_startup ? initial_target_filter_alpha_ : lstm_prediction_filter_alpha_;
        filtered_pos_ = (1.0 - alpha) * filtered_pos_ + alpha * pred_pos;
        filtered_vel_ = (1.0 - alpha) * filtered_vel_ + alpha * pred_vel;
        pred_pos = filtered_pos_;
        pred_vel = filtered_vel_;
      }
    }

    if (hold_active_ || active_braking) {
      quintic_interpolator_.reset(x_act_, Eigen::Vector2d::Zero());
      const Eigen::Vector2d hold_d =
          varying_admittance_.damping().cwiseMin(Eigen::Vector2d(4.5, 4.5));
      const Eigen::Vector2d hold_k =
          varying_admittance_.stiffness().cwiseMin(Eigen::Vector2d(5.5, 5.5));
      varying_admittance_.decayToHold(hold_d, hold_k, dt);
      hold_anchor_ = x_act_;
      x_des_ = x_act_;
      dx_des_.setZero();
      x_lstm_ = x_act_;
      vx_lstm_.setZero();
      return lstm_time_us;
    }

    if (force_norm < kHandsOffForceThreshold) {
      quintic_interpolator_.setGoal(x_act_, Eigen::Vector2d::Zero(), 0.12);
      if (dx_act_.norm() < 0.025) {
        quintic_interpolator_.reset(x_act_, Eigen::Vector2d::Zero());
      }
    } else if (has_new_pred) {
      quintic_interpolator_.setGoal(pred_pos, pred_vel, kLstmControlHorizonSec);
    }

    quintic_interpolator_.step(dt);
    quintic_interpolator_.evaluate(x_lstm_, vx_lstm_);

    const Eigen::Matrix2d JJT =
        J * J.transpose() + Eigen::Matrix2d::Identity() * 5e-3;
    const Eigen::Vector2d f_tau = JJT.ldlt().solve(J * tau_cmd_);
    varying_admittance_.update(x_lstm_, vx_lstm_, f_ext_filtered_, f_tau, dt);
    x_des_ = varying_admittance_.position();
    dx_des_ = varying_admittance_.velocity();
    return lstm_time_us;
  }

  void clampDesiredPoseIfNeeded() {
    const Eigen::Vector2d pose_error = x_des_ - x_act_;
    const double pose_error_norm = pose_error.norm();
    if (!hold_active_ && pose_error_norm > kMaxDesiredPoseError) {
      const Eigen::Vector2d n = pose_error / pose_error_norm;
      x_des_ = x_act_ + n * kMaxDesiredPoseError;
      const double v_out = dx_des_.dot(n);
      if (v_out > 0.0) {
        dx_des_ -= v_out * n;
      }
      pose_clamped_ = true;
    } else {
      pose_clamped_ = false;
    }
  }

  void controlLoop() {
    if (!initialized_.load(std::memory_order_acquire)) {
      return;
    }

    const auto t_cycle_start = std::chrono::high_resolution_clock::now();
    const rclcpp::Time current_time = now();
    double dt = (current_time - last_time_).seconds();
    if (dt <= 0.0 || dt > 0.005) {
      dt = 0.002;
    }
    last_time_ = current_time;
    const double t_rel = (current_time - start_time_).seconds();

    const ControlStateSnapshot state = sampleControlState();
    const Eigen::Matrix2d JJT =
        state.J * state.J.transpose() + Eigen::Matrix2d::Identity() * 5e-3;

    async_lstm_.setSample(state.q, state.dq);
    x_act_ = state.x;
    dx_act_ = state.dx;
    pose_clamped_ = false;

    const Eigen::Vector2d f_ext_2d = readExternalForceBase2D(state.q);
    const double raw_force_norm = f_ext_2d.norm();

    Eigen::Vector2d f_deadbanded_2d = Eigen::Vector2d::Zero();
    if (raw_force_norm > kForceDeadband) {
      f_deadbanded_2d =
          ((raw_force_norm - kForceDeadband) / raw_force_norm) * f_ext_2d;
    }
    f_ext_filtered_ = (1.0 - kForceFilterAlpha) * f_ext_filtered_ +
                      kForceFilterAlpha * f_deadbanded_2d;
    const double f_norm = f_ext_filtered_.norm();

    hold_speed_filtered_ =
        (1.0 - kHoldVelocityFilterAlpha) * hold_speed_filtered_ +
        kHoldVelocityFilterAlpha * dx_act_.norm();

    const double act_speed = dx_act_.norm();
    const double f_oppose =
        (act_speed > 0.02) ? (-f_ext_filtered_.dot(dx_act_) / act_speed) : 0.0;
    const bool active_braking =
        (act_speed > 0.02 && f_oppose > kBrakeOpposingForceThreshold);

    hold_state_.update(t_rel, f_norm, hold_speed_filtered_, x_des_,
                       active_braking);
    hold_active_ = hold_state_.active();
    hold_anchor_ = hold_state_.anchor();

    const double lstm_time_us =
        updateReferenceTarget(dt, f_norm, active_braking, state.J);
    clampDesiredPoseIfNeeded();

    qd_ = crane_x7::Planar2LinkKinematics::ik(x_des_(0), x_des_(1), state.q(1),
                                              kL1, kL2, elbow_sign_);
    qd_dot_ = state.J.transpose() * JJT.ldlt().solve(dx_des_);

    dummy_model_.setState(state.q, state.dq);
    Eigen::Vector2d tau_out = energy_ctrl_.compute(
        state.q, state.dq, qd_, qd_dot_, dummy_model_, t_rel, dt);
    tau_out(0) = std::clamp(tau_out(0), -max_tau_j1_, max_tau_j1_);
    tau_out(1) = std::clamp(tau_out(1), -max_tau_j4_, max_tau_j4_);

    constexpr double kTorqueCmdAlpha = 0.35;
    tau_cmd_ = (1.0 - kTorqueCmdAlpha) * tau_cmd_ + kTorqueCmdAlpha * tau_out;

    std_msgs::msg::Float64MultiArray cmd_msg;
    cmd_msg.data = {tau_cmd_(0), tau_cmd_(1)};
    effort_pub_->publish(cmd_msg);

    const auto t_cycle_end = std::chrono::high_resolution_clock::now();
    const double cycle_time_us =
        std::chrono::duration<double, std::micro>(t_cycle_end - t_cycle_start)
            .count();
    ++total_cycle_count_;
    total_cycle_time_us_ += cycle_time_us;
    const double avg_cycle_time_us =
        total_cycle_time_us_ / static_cast<double>(total_cycle_count_);

    if (static_cast<int>(telemetry_buffer_.size()) < kMaxTelemetrySamples) {
      const auto &kappa = energy_ctrl_.adaptiveKappa();
      const auto &psi = energy_ctrl_.valveGain();
      const auto &D_d = varying_admittance_.damping();
      const auto &K_d = varying_admittance_.stiffness();
      const auto &dD_d = varying_admittance_.dampingRate();
      const auto &dK_d = varying_admittance_.stiffnessRate();
      telemetry_buffer_.push_back({
          t_rel,
          state.q(0), state.q(1), qd_(0), qd_(1),
          state.dq(0), state.dq(1), qd_dot_(0), qd_dot_(1),
          tau_cmd_(0), tau_cmd_(1), state.tau(0), state.tau(1),
          x_act_(0), x_act_(1), x_des_(0), x_des_(1),
          x_lstm_(0), x_lstm_(1),
          f_ext_filtered_(0), f_ext_filtered_(1), f_norm,
          D_d(0), D_d(1), K_d(0), K_d(1),
          dD_d(0), dD_d(1), dK_d(0), dK_d(1),
          varying_admittance_.conflictIndex(),
          energy_ctrl_.tankEnergy(),
          kappa.size() >= 2 ? kappa(0) : 0.0, kappa.size() >= 2 ? kappa(1) : 0.0,
          psi.size() >= 2 ? psi(0) : 1.0, psi.size() >= 2 ? psi(1) : 1.0,
          cycle_time_us, lstm_time_us, avg_cycle_time_us,
      });
    }

    const auto cur_time = std::chrono::steady_clock::now();
    if (std::chrono::duration_cast<std::chrono::milliseconds>(
            cur_time - last_print_time_)
            .count() >= 500) {
      last_print_time_ = cur_time;
      const auto &D_d = varying_admittance_.damping();
      const auto &K_d = varying_admittance_.stiffness();
      const double pos_err_mm = (x_des_ - x_act_).norm() * 1000.0;
      const double q_err_deg = (qd_ - state.q).norm() * (180.0 / M_PI);
      RCLCPP_INFO(
          get_logger(),
          "t=%5.1fs | dt=%4.1fus (avg %4.1fus) | EE=(%5.2f,%5.2f)m | "
          "F=[%4.1f,%4.1f]N | mu=%+4.2f | D=[%4.1f,%4.1f] | K=[%4.1f,%4.1f] | "
          "Err=%3.0fmm (%4.1f deg) | Tau=[%5.2f,%5.2f]Nm | E2=%.2fJ",
          t_rel, cycle_time_us, avg_cycle_time_us, x_act_(0), x_act_(1),
          f_ext_filtered_(0), f_ext_filtered_(1),
          varying_admittance_.conflictIndex(), D_d(0), D_d(1), K_d(0), K_d(1),
          pos_err_mm, q_err_deg, tau_cmd_(0), tau_cmd_(1),
          energy_ctrl_.tankEnergy());
    }
  }

  void flushTelemetry() {
    if (telemetry_buffer_.empty()) {
      return;
    }
    std::ofstream csv_file(log_path_, std::ios::out | std::ios::trunc);
    if (!csv_file.is_open()) {
      std::cerr << "[WARN] Could not open telemetry log file: " << log_path_
                << "\n";
      return;
    }
    csv_file << "time,q1,q2,qd1,qd2,qdot1,qdot2,qd_dot1,qd_dot2,"
             << "tau1,tau2,tau_act1,tau_act2,x_act,y_act,x_des,y_des,"
             << "x_lstm,y_lstm,fx_ext,fy_ext,f_norm,"
             << "Dd1,Dd2,Kd1,Kd2,dDd1,dDd2,dKd1,dKd2,"
             << "conflict_index,E2,kappa1,kappa2,psi1,psi2,"
             << "cycle_time_us,lstm_time_us,avg_cycle_time_us\n";
    for (const auto &r : telemetry_buffer_) {
      csv_file << std::fixed << std::setprecision(5) << r.time << "," << r.q1
               << "," << r.q2 << "," << r.qd1 << "," << r.qd2 << "," << r.dq1
               << "," << r.dq2 << "," << r.qd_dot1 << "," << r.qd_dot2 << ","
               << r.tau1 << "," << r.tau2 << "," << r.tau_act1 << ","
               << r.tau_act2 << "," << r.x_act << "," << r.y_act << ","
               << r.x_des << "," << r.y_des << "," << r.x_lstm << ","
               << r.y_lstm << "," << r.fx_ext << "," << r.fy_ext << ","
               << r.f_norm << "," << r.Dd1 << "," << r.Dd2 << "," << r.Kd1
               << "," << r.Kd2 << "," << r.dDd1 << "," << r.dDd2 << ","
               << r.dKd1 << "," << r.dKd2 << "," << r.conflict_index << ","
               << r.E2 << "," << r.kappa1 << "," << r.kappa2 << "," << r.psi1
               << "," << r.psi2 << "," << r.cycle_time_us << ","
               << r.lstm_time_us << "," << r.avg_cycle_time_us << "\n";
    }
    std::cout << "[INFO] Saved " << telemetry_buffer_.size()
              << " records to: " << log_path_ << "\n";
  }

  crane_x7::LSTMApproximator lstm_;
  crane_x7::VaryingAdmittanceGenerator2D varying_admittance_;
  crane_x7::AdaptiveEnergyController energy_ctrl_;
  crane_x7::RobotModel dummy_model_;
  crane_x7::AsyncLstm async_lstm_;
  crane_x7::HoldStateMachine hold_state_;
  crane_x7::QuinticInterpolator2D quintic_interpolator_;

  std::atomic<bool> initialized_{false};
  bool lstm_loaded_{false};
  bool hold_active_{true};
  bool pose_clamped_{false};
  int elbow_sign_{1};

  rclcpp::Time start_time_;
  rclcpp::Time last_time_;
  std::chrono::steady_clock::time_point last_print_time_{
      std::chrono::steady_clock::now()};

  Eigen::Vector2d q_meas_{Eigen::Vector2d::Zero()};
  Eigen::Vector2d dq_meas_{Eigen::Vector2d::Zero()};
  Eigen::Vector2d tau_meas_{Eigen::Vector2d::Zero()};
  Eigen::Vector2d tau_filtered_{Eigen::Vector2d::Zero()};

  Eigen::Vector2d x_act_{Eigen::Vector2d::Zero()};
  Eigen::Vector2d dx_act_{Eigen::Vector2d::Zero()};
  Eigen::Vector2d hold_anchor_{Eigen::Vector2d::Zero()};
  Eigen::Vector2d f_ext_filtered_{Eigen::Vector2d::Zero()};
  double hold_speed_filtered_{0.0};

  Eigen::Vector2d x_des_{Eigen::Vector2d::Zero()};
  Eigen::Vector2d dx_des_{Eigen::Vector2d::Zero()};
  Eigen::Vector2d qd_{Eigen::Vector2d::Zero()};
  Eigen::Vector2d qd_dot_{Eigen::Vector2d::Zero()};

  Eigen::Vector2d q_est_{Eigen::Vector2d::Zero()};
  Eigen::Vector2d dq_est_{Eigen::Vector2d::Zero()};

  Eigen::Vector2d x_lstm_{Eigen::Vector2d::Zero()};
  Eigen::Vector2d vx_lstm_{Eigen::Vector2d::Zero()};
  Eigen::Vector2d filtered_pos_{Eigen::Vector2d::Zero()};
  Eigen::Vector2d filtered_vel_{Eigen::Vector2d::Zero()};
  double lstm_prediction_filter_alpha_{0.45};
  double initial_target_filter_alpha_{0.75};
  double startup_lstm_smoothing_window_sec_{0.75};

  mutable std::mutex state_mutex_;
  std::mutex wrench_mutex_;
  Eigen::Vector3d f_sensor_raw_{Eigen::Vector3d::Zero()};
  Eigen::Vector3d f_sensor_bias_{Eigen::Vector3d::Zero()};
  Eigen::Vector3d tare_accum_{Eigen::Vector3d::Zero()};
  bool has_sensor_data_{false};
  bool sensor_tared_{false};
  int tare_sample_count_{0};

  uint64_t last_lstm_seq_id_{0};
  uint64_t total_cycle_count_{0};
  double total_cycle_time_us_{0.0};

  Eigen::Vector2d tau_cmd_{Eigen::Vector2d::Zero()};
  double max_tau_j1_{3.5};
  double max_tau_j4_{2.5};
  int idx_j1_{-1};
  int idx_j4_{-1};

  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joint_state_sub_;
  rclcpp::Subscription<geometry_msgs::msg::WrenchStamped>::SharedPtr wrench_sub_;
  rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr effort_pub_;
  rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr pos_lock_pub_;
  rclcpp::TimerBase::SharedPtr timer_;

  std::string log_path_;
  std::vector<TelemetryRecord> telemetry_buffer_;
};

int main(int argc, char **argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<VaryingAdmittanceControllerNode>());
  rclcpp::shutdown();
  return 0;
}

