#include <algorithm>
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
#include "crane_x7/admittance_generator.hpp"
#include "crane_x7/lstm_approximator.hpp"
#include "crane_x7/planar_2link.hpp"
#include "crane_x7/robot_model.hpp"

using namespace std::chrono_literals;

namespace {

struct TelemetryRecord {
  double time;
  double q1, q2, qd1, qd2, dq1, dq2, qd_dot1, qd_dot2;
  double tau1, tau2, tau_act1, tau_act2;
  double x_act, y_act, x_des, y_des;
  double x_lstm, y_lstm;
  double fx_ext, fy_ext, f_norm, f_norm_raw;
  double hold_active, hold_speed, pose_clamped, pose_err_norm;
  double E2;
  double p1, p2;
  double p_bar1, p_bar2;
  double K1, K2;
  double kappa1, kappa2;
  double psi1, psi2;
};

}  // namespace

class EnergyBasedControllerNode : public rclcpp::Node {
 public:
  EnergyBasedControllerNode()
      : Node("energy_based_controller"),
        lstm_(4, 64, 4),
        admittance_(1.0, 5.0, 8.0) {
    declare_parameter<std::string>("weights_path", "weights/deep_lstm_motion.bin");
    declare_parameter<std::string>("log_path", "results/adaptive_energy_hw.csv");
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

    crane_x7::AdaptiveEnergyGains gains(2);
    gains.lambda = Eigen::Vector2d(3.0, 3.0);
    gains.max_edot = 1.0;

    gains.E2_lower = 0.5;
    gains.E2_upper = 10.0;
    gains.epsilon1 = 0.5;
    gains.epsilon2 = 0.5;
    gains.E2_init = 4.0;

    gains.gamma_p = Eigen::Vector2d(1.0, 1.0);
    gains.eta_p = Eigen::Vector2d(0.5, 0.5);
    gains.p_bar_0 = Eigen::Vector2d(0.1, 0.1);
    gains.p_bar_min = Eigen::Vector2d(0.0, 0.0);
    gains.p_bar_max = Eigen::Vector2d(0.2, 0.2);

    gains.gamma_kappa = Eigen::Vector2d(2.0, 2.0);
    gains.eta_kappa = Eigen::Vector2d(1.0, 1.0);
    gains.kappa_0 = Eigen::Vector2d(0.2, 0.2);
    gains.kappa_min = Eigen::Vector2d(0.01, 0.01);
    gains.kappa_max = Eigen::Vector2d(1.2, 1.2);

    gains.gamma_K = Eigen::Vector2d(10.0, 10.0);
    gains.eta_K = Eigen::Vector2d(1.0, 1.0);
    gains.K_0 = Eigen::Vector2d(10.0, 10.0);
    gains.K_min = Eigen::Vector2d(0.1, 0.1);
    gains.K_max = Eigen::Vector2d(25.0, 25.0);

    gains.max_torque_vec = Eigen::Vector2d(max_tau_j1_, max_tau_j4_);
    gains.compensate_gravity = false;
    gains.use_deep_lstm = false;
    energy_ctrl_.setGains(gains);

    joint_state_sub_ = create_subscription<sensor_msgs::msg::JointState>(
        "/joint_states", 10,
        std::bind(&EnergyBasedControllerNode::jointStateCallback, this,
                  std::placeholders::_1));

    wrench_sub_ = create_subscription<geometry_msgs::msg::WrenchStamped>(
        "/leptrino_force_sensor/sensor_wrench", 10,
        std::bind(&EnergyBasedControllerNode::wrenchCallback, this,
                  std::placeholders::_1));

    effort_pub_ = create_publisher<std_msgs::msg::Float64MultiArray>(
        "/forward_effort_controller/commands", 10);
    pos_lock_pub_ = create_publisher<std_msgs::msg::Float64MultiArray>(
        "/forward_position_controller/commands", 10);

    timer_ = create_wall_timer(
        2ms, std::bind(&EnergyBasedControllerNode::controlLoop, this));

    telemetry_buffer_.reserve(kMaxTelemetrySamples);

    RCLCPP_INFO(get_logger(),
                "CRANE-X7 Adaptive Energy-Based Controller started (500 Hz, dt=2 ms)");
    RCLCPP_INFO(get_logger(), "Telemetry log path: %s", log_path_.c_str());
  }

  ~EnergyBasedControllerNode() override { flushTelemetry(); }

 private:
  static constexpr int kMaxTelemetrySamples{120000};
  static constexpr double kLstmSmoothingAlpha{0.08};
  static constexpr double kHoldEnterForceThreshold{0.18};
  static constexpr double kHoldExitForceThreshold{0.45};
  static constexpr double kHoldEnterVelocityThreshold{0.015};
  static constexpr double kHoldExitVelocityThreshold{0.04};
  static constexpr double kHoldDwellTimeSec{0.20};
  static constexpr double kHoldReleaseMinTimeSec{0.12};
  static constexpr double kForceDeadband{0.04};
  static constexpr double kMaxDesiredPoseError{0.04};
  static constexpr double kTorqueFilterAlpha{0.15};
  static constexpr double kHoldVelocityFilterAlpha{0.03};
  static constexpr double kCurrentToTorque{1.783};
  static constexpr int kTareSamplesNeeded{750};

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
      constexpr double kForceFilterAlpha = 0.055;
      f_sensor_raw_ = (1.0 - kForceFilterAlpha) * f_sensor_raw_ +
                      kForceFilterAlpha * raw;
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
    int idx_j1 = -1;
    int idx_j4 = -1;
    for (size_t i = 0; i < msg->name.size(); ++i) {
      if (msg->name[i] == "crane_x7_shoulder_fixed_part_pan_joint") {
        idx_j1 = static_cast<int>(i);
      } else if (msg->name[i] == "crane_x7_upper_arm_revolute_part_rotate_joint") {
        idx_j4 = static_cast<int>(i);
      }
    }
    if (idx_j1 < 0 || idx_j4 < 0) {
      return;
    }

    const size_t max_idx = static_cast<size_t>(std::max(idx_j1, idx_j4));
    if (msg->position.size() <= max_idx) {
      return;
    }

    q_meas_(0) = msg->position[idx_j1];
    q_meas_(1) = msg->position[idx_j4] - kQ4Offset;

    if (msg->velocity.size() > max_idx) {
      const Eigen::Vector2d dq_raw(msg->velocity[idx_j1], msg->velocity[idx_j4]);
      if (!initialized_) {
        q_est_ = q_meas_;
        dq_est_ = dq_raw;
        dq_meas_ = dq_raw;
      } else {
        constexpr double kDtSample = 0.001;
        constexpr double kAlphaAb = 0.40;
        constexpr double kBetaAb = 0.05;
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
      const Eigen::Vector2d cur_raw(msg->effort[idx_j1], msg->effort[idx_j4]);
      const Eigen::Vector2d tau_raw = cur_raw * kCurrentToTorque;
      if (!initialized_) {
        current_meas_ = cur_raw;
        tau_filtered_ = tau_raw;
        tau_meas_ = tau_raw;
      } else {
        current_meas_ = (1.0 - kTorqueFilterAlpha) * current_meas_ +
                        kTorqueFilterAlpha * cur_raw;
        tau_filtered_ = (1.0 - kTorqueFilterAlpha) * tau_filtered_ +
                        kTorqueFilterAlpha * tau_raw;
        tau_meas_ = tau_filtered_;
      }
    }

    if (!initialized_) {
      initialized_ = true;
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
      x_lstm_smooth_ = x_init;
      vx_lstm_smooth_.setZero();
      admittance_.reset(Eigen::Vector3d(x_init(0), x_init(1), 0.0));
      hold_anchor_ = x_init;
      qd_ = q_meas_;
      qd_dot_.setZero();

      std_msgs::msg::Float64MultiArray lock_msg;
      lock_msg.data = {-1.5707963, -1.5707963, 0.0, 0.0, -1.5707963, 0.0};
      pos_lock_pub_->publish(lock_msg);

      RCLCPP_INFO(get_logger(),
                  "Connected to robot. Initial pose: (%.3f, %.3f) m | "
                  "q1=%.3f, q4=%.3f rad",
                  x_init(0), x_init(1), q_meas_(0), q_meas_(1));
    }
  }

  void controlLoop() {
    if (!initialized_) {
      return;
    }

    const rclcpp::Time current_time = now();
    double dt = (current_time - last_time_).seconds();
    if (dt <= 0.0 || dt > 0.005) {
      dt = 0.002;
    }
    last_time_ = current_time;
    const double t_rel = (current_time - start_time_).seconds();

    x_act_ = crane_x7::Planar2LinkKinematics::fk(q_meas_(0), q_meas_(1), kL1, kL2);
    const Eigen::Matrix2d J =
        crane_x7::Planar2LinkKinematics::jacobian(q_meas_(0), q_meas_(1), kL1, kL2);
    const Eigen::Matrix2d JJT =
        J * J.transpose() + Eigen::Matrix2d::Identity() * 5e-3;
    dx_act_ = J * dq_meas_;
    pose_clamped_ = false;

    Eigen::Vector3d f_sensor_local = Eigen::Vector3d::Zero();
    {
      std::lock_guard<std::mutex> lock(wrench_mutex_);
      if (sensor_tared_) {
        f_sensor_local = f_sensor_raw_ - f_sensor_bias_;
      }
    }

    const double theta_ee = q_meas_(0) + q_meas_(1);
    const double c_th = std::cos(theta_ee);
    const double s_th = std::sin(theta_ee);

    Eigen::Matrix3d R_base_ee;
    R_base_ee.col(0) << 0.0, 0.0, -1.0;
    R_base_ee.col(1) << -s_th, c_th, 0.0;
    R_base_ee.col(2) << c_th, s_th, 0.0;

    const Eigen::Vector3d f_base_3d = R_base_ee * f_sensor_local;
    const Eigen::Vector2d f_ext_2d(f_base_3d(0), f_base_3d(1));
    const double raw_force_norm = f_ext_2d.norm();

    Eigen::Vector2d f_deadbanded_2d = Eigen::Vector2d::Zero();
    if (raw_force_norm > kForceDeadband) {
      f_deadbanded_2d =
          ((raw_force_norm - kForceDeadband) / raw_force_norm) * f_ext_2d;
    }
    const double f_norm = f_deadbanded_2d.norm();

    hold_speed_filtered_ =
        (1.0 - kHoldVelocityFilterAlpha) * hold_speed_filtered_ +
        kHoldVelocityFilterAlpha * dx_act_.norm();
    const double hold_speed_norm = hold_speed_filtered_;

    updateHoldState(t_rel, f_norm, hold_speed_norm);

    x_lstm_ = x_act_;
    vx_lstm_.setZero();
    if (lstm_loaded_) {
      Eigen::VectorXd state_4d(4);
      state_4d << x_act_(0), x_act_(1), dx_act_(0), dx_act_(1);
      const Eigen::VectorXd pred = lstm_.step(state_4d);
      if (pred.size() >= 4) {
        x_lstm_ = pred.head(2);
        vx_lstm_ = pred.tail(2);
      }
    }

    if (hold_active_) {
      if (hold_just_entered_) {
        admittance_.setState(Eigen::Vector3d(x_des_(0), x_des_(1), 0.0),
                             Eigen::Vector3d(dx_des_(0), dx_des_(1), 0.0));
        hold_just_entered_ = false;
      }
      admittance_.update(Eigen::Vector3d(hold_anchor_(0), hold_anchor_(1), 0.0),
                         Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(), dt);
      x_des_ = admittance_.position().head<2>();
      dx_des_ = admittance_.velocity().head<2>();
      vx_lstm_smooth_.setZero();
      x_lstm_smooth_ = x_des_;
    } else {
      x_lstm_smooth_ = (1.0 - kLstmSmoothingAlpha) * x_lstm_smooth_ +
                       kLstmSmoothingAlpha * x_lstm_;
      vx_lstm_smooth_ = (1.0 - kLstmSmoothingAlpha) * vx_lstm_smooth_ +
                        kLstmSmoothingAlpha * vx_lstm_;

      admittance_.update(
          Eigen::Vector3d(x_lstm_smooth_(0), x_lstm_smooth_(1), 0.0),
          Eigen::Vector3d(vx_lstm_smooth_(0), vx_lstm_smooth_(1), 0.0),
          Eigen::Vector3d(f_deadbanded_2d(0), f_deadbanded_2d(1), 0.0), dt);
      x_des_ = admittance_.position().head<2>();
      dx_des_ = admittance_.velocity().head<2>();
    }

    const Eigen::Vector2d pose_error = x_des_ - x_act_;
    const double pose_error_norm = pose_error.norm();
    if (!hold_active_ && pose_error_norm > kMaxDesiredPoseError) {
      const Eigen::Vector2d n = pose_error / pose_error_norm;
      x_des_ = x_act_ + n * kMaxDesiredPoseError;
      const double v_out = dx_des_.dot(n);
      if (v_out > 0.0) {
        dx_des_ -= v_out * n;
      }
      admittance_.setState(Eigen::Vector3d(x_des_(0), x_des_(1), 0.0),
                           Eigen::Vector3d(dx_des_(0), dx_des_(1), 0.0));
      pose_clamped_ = true;
    }

    qd_ = crane_x7::Planar2LinkKinematics::ik(x_des_(0), x_des_(1), q_meas_(1),
                                              kL1, kL2, elbow_sign_);
    qd_dot_ = J.transpose() * JJT.ldlt().solve(dx_des_);

    dummy_model_.setState(q_meas_, dq_meas_);
    Eigen::Vector2d tau_out = energy_ctrl_.compute(
        q_meas_, dq_meas_, qd_, qd_dot_, dummy_model_, t_rel, dt);
    tau_out(0) = std::clamp(tau_out(0), -max_tau_j1_, max_tau_j1_);
    tau_out(1) = std::clamp(tau_out(1), -max_tau_j4_, max_tau_j4_);
    tau_cmd_ = tau_out;

    std_msgs::msg::Float64MultiArray cmd_msg;
    cmd_msg.data = {tau_cmd_(0), tau_cmd_(1)};
    effort_pub_->publish(cmd_msg);

    const double final_pose_err = (x_des_ - x_act_).norm();
    recordTelemetry(t_rel, tau_out, f_ext_2d, f_norm, raw_force_norm,
                    hold_speed_norm, final_pose_err);
    printPeriodicStatus(t_rel, f_ext_2d, tau_out);
  }

  void updateHoldState(double t_rel, double f_norm, double hold_speed_norm) {
    const bool hold_candidate = (f_norm < kHoldEnterForceThreshold) &&
                                (hold_speed_norm < kHoldEnterVelocityThreshold);
    if (!hold_active_) {
      if (hold_candidate) {
        if (!hold_entry_active_) {
          hold_entry_active_ = true;
          hold_entry_start_time_ = t_rel;
        }
        if (t_rel - hold_entry_start_time_ >= kHoldDwellTimeSec) {
          hold_active_ = true;
          hold_just_entered_ = true;
          hold_entry_active_ = false;
          hold_anchor_ = x_des_;
        }
      } else {
        hold_entry_active_ = false;
        hold_entry_start_time_ = t_rel;
      }
      return;
    }

    const bool release_candidate =
        (f_norm > kHoldExitForceThreshold) ||
        (hold_speed_norm > kHoldExitVelocityThreshold);
    if (release_candidate) {
      if (!hold_release_active_) {
        hold_release_active_ = true;
        hold_release_start_time_ = t_rel;
      }
      if (t_rel - hold_release_start_time_ >= kHoldReleaseMinTimeSec) {
        hold_active_ = false;
        hold_just_entered_ = false;
        hold_release_active_ = false;
        hold_anchor_.setZero();
      }
    } else {
      hold_release_active_ = false;
      hold_release_start_time_ = t_rel;
    }
  }

  void recordTelemetry(double t_rel, const Eigen::Vector2d &tau_out,
                       const Eigen::Vector2d &f_ext_2d, double f_norm,
                       double f_norm_raw, double hold_speed_norm,
                       double pose_err_norm) {
    if (static_cast<int>(telemetry_buffer_.size()) >= kMaxTelemetrySamples) {
      return;
    }
    const auto &p = energy_ctrl_.powerFlow();
    const auto &p_bar = energy_ctrl_.powerFlowUpperBound();
    const auto &K = energy_ctrl_.adaptiveKComp();
    const auto &kappa = energy_ctrl_.adaptiveKappa();
    const auto &psi = energy_ctrl_.valveGain();

    telemetry_buffer_.push_back({
        t_rel,
        q_meas_(0), q_meas_(1), qd_(0), qd_(1),
        dq_meas_(0), dq_meas_(1), qd_dot_(0), qd_dot_(1),
        tau_out(0), tau_out(1), tau_meas_(0), tau_meas_(1),
        x_act_(0), x_act_(1), x_des_(0), x_des_(1),
        x_lstm_smooth_(0), x_lstm_smooth_(1),
        f_ext_2d(0), f_ext_2d(1), f_norm, f_norm_raw,
        static_cast<double>(hold_active_), hold_speed_norm,
        static_cast<double>(pose_clamped_), pose_err_norm,
        energy_ctrl_.tankEnergy(),
        p.size() >= 2 ? p(0) : 0.0, p.size() >= 2 ? p(1) : 0.0,
        p_bar.size() >= 2 ? p_bar(0) : 0.0, p_bar.size() >= 2 ? p_bar(1) : 0.0,
        K.size() >= 2 ? K(0) : 0.0, K.size() >= 2 ? K(1) : 0.0,
        kappa.size() >= 2 ? kappa(0) : 0.0, kappa.size() >= 2 ? kappa(1) : 0.0,
        psi.size() >= 2 ? psi(0) : 1.0, psi.size() >= 2 ? psi(1) : 1.0,
    });
  }

  void printPeriodicStatus(double t_rel, const Eigen::Vector2d &f_ext_2d,
                           const Eigen::Vector2d &tau_out) {
    const auto cur_time = std::chrono::steady_clock::now();
    if (std::chrono::duration_cast<std::chrono::milliseconds>(
            cur_time - last_print_time_)
            .count() < 500) {
      return;
    }
    last_print_time_ = cur_time;
    const double pos_err_mm = (x_des_ - x_act_).norm() * 1000.0;
    const double q_err_deg = (qd_ - q_meas_).norm() * (180.0 / M_PI);
    RCLCPP_INFO(get_logger(),
                "t=%5.1fs | EE=(%5.2f,%5.2f)m | F=[%4.1f,%4.1f]N | "
                "Err=%3.0fmm (%4.1f deg) | Tau=[%5.2f,%5.2f]Nm | E2=%.2fJ",
                t_rel, x_act_(0), x_act_(1), f_ext_2d(0), f_ext_2d(1),
                pos_err_mm, q_err_deg, tau_out(0), tau_out(1),
                energy_ctrl_.tankEnergy());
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
             << "x_lstm,y_lstm,fx_ext,fy_ext,f_norm,f_norm_raw,"
             << "hold_active,hold_speed,pose_clamped,pose_err_norm,"
             << "E2,p1,p2,p_bar1,p_bar2,K1,K2,kappa1,kappa2,psi1,psi2\n";
    for (const auto &r : telemetry_buffer_) {
      csv_file << std::fixed << std::setprecision(5) << r.time << "," << r.q1
               << "," << r.q2 << "," << r.qd1 << "," << r.qd2 << "," << r.dq1
               << "," << r.dq2 << "," << r.qd_dot1 << "," << r.qd_dot2 << ","
               << r.tau1 << "," << r.tau2 << "," << r.tau_act1 << ","
               << r.tau_act2 << "," << r.x_act << "," << r.y_act << ","
               << r.x_des << "," << r.y_des << "," << r.x_lstm << ","
               << r.y_lstm << "," << r.fx_ext << "," << r.fy_ext << ","
               << r.f_norm << "," << r.f_norm_raw << "," << r.hold_active << ","
               << r.hold_speed << "," << r.pose_clamped << ","
               << r.pose_err_norm << "," << r.E2 << "," << r.p1 << "," << r.p2
               << "," << r.p_bar1 << "," << r.p_bar2 << "," << r.K1 << ","
               << r.K2 << "," << r.kappa1 << "," << r.kappa2 << "," << r.psi1
               << "," << r.psi2 << "\n";
    }
    std::cout << "[INFO] Saved " << telemetry_buffer_.size()
              << " records to: " << log_path_ << "\n";
  }

  crane_x7::LSTMApproximator lstm_;
  crane_x7::AdmittanceGenerator admittance_;
  crane_x7::AdaptiveEnergyController energy_ctrl_;
  crane_x7::RobotModel dummy_model_;

  bool initialized_{false};
  bool lstm_loaded_{false};
  bool hold_active_{false};
  bool hold_just_entered_{false};
  bool hold_entry_active_{false};
  bool hold_release_active_{false};
  bool pose_clamped_{false};
  double hold_entry_start_time_{0.0};
  double hold_release_start_time_{0.0};
  int elbow_sign_{1};

  rclcpp::Time start_time_;
  rclcpp::Time last_time_;
  std::chrono::steady_clock::time_point last_print_time_{
      std::chrono::steady_clock::now()};

  Eigen::Vector2d q_meas_{Eigen::Vector2d::Zero()};
  Eigen::Vector2d dq_meas_{Eigen::Vector2d::Zero()};
  Eigen::Vector2d current_meas_{Eigen::Vector2d::Zero()};
  Eigen::Vector2d tau_meas_{Eigen::Vector2d::Zero()};
  Eigen::Vector2d tau_filtered_{Eigen::Vector2d::Zero()};

  Eigen::Vector2d x_act_{Eigen::Vector2d::Zero()};
  Eigen::Vector2d dx_act_{Eigen::Vector2d::Zero()};
  Eigen::Vector2d hold_anchor_{Eigen::Vector2d::Zero()};
  double hold_speed_filtered_{0.0};

  Eigen::Vector2d x_des_{Eigen::Vector2d::Zero()};
  Eigen::Vector2d dx_des_{Eigen::Vector2d::Zero()};
  Eigen::Vector2d qd_{Eigen::Vector2d::Zero()};
  Eigen::Vector2d qd_dot_{Eigen::Vector2d::Zero()};

  Eigen::Vector2d q_est_{Eigen::Vector2d::Zero()};
  Eigen::Vector2d dq_est_{Eigen::Vector2d::Zero()};

  Eigen::Vector2d x_lstm_{Eigen::Vector2d::Zero()};
  Eigen::Vector2d vx_lstm_{Eigen::Vector2d::Zero()};
  Eigen::Vector2d x_lstm_smooth_{Eigen::Vector2d::Zero()};
  Eigen::Vector2d vx_lstm_smooth_{Eigen::Vector2d::Zero()};
  Eigen::Vector2d tau_cmd_{Eigen::Vector2d::Zero()};

  double max_tau_j1_{3.5};
  double max_tau_j4_{2.5};

  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joint_state_sub_;
  rclcpp::Subscription<geometry_msgs::msg::WrenchStamped>::SharedPtr wrench_sub_;
  std::mutex wrench_mutex_;
  Eigen::Vector3d f_sensor_raw_{Eigen::Vector3d::Zero()};
  Eigen::Vector3d f_sensor_bias_{Eigen::Vector3d::Zero()};
  Eigen::Vector3d tare_accum_{Eigen::Vector3d::Zero()};
  bool has_sensor_data_{false};
  bool sensor_tared_{false};
  int tare_sample_count_{0};

  rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr effort_pub_;
  rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr pos_lock_pub_;
  rclcpp::TimerBase::SharedPtr timer_;

  std::string log_path_;
  std::vector<TelemetryRecord> telemetry_buffer_;
};

int main(int argc, char **argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<EnergyBasedControllerNode>());
  rclcpp::shutdown();
  return 0;
}

