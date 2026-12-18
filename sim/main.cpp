#include <Eigen/Dense>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <thread>

#include <mujoco/mujoco.h>

#include "crane_x7/adaptive_energy_controller.hpp"
#include "crane_x7/mujoco_interface.hpp"
#include "crane_x7/planar_2link.hpp"
#include "crane_x7/robot_model.hpp"
#include "sim_config.hpp"
#include "sim_viewer.hpp"

namespace {

int findEndEffectorBody(const mjModel *model) {
  int id = mj_name2id(model, mjOBJ_BODY, "crane_x7_gripper_base_link");
  if (id < 0) {
    id = mj_name2id(model, mjOBJ_BODY, "crane_x7_lower_arm_revolute_part_link");
  }
  return (id >= 0) ? id : (model->nbody - 1);
}

void resetPlant(crane_x7::MujocoInterface &sim_if,
                const Eigen::Vector2d &q_init) {
  sim_if.reset();
  Eigen::VectorXd q_full = Eigen::VectorXd::Zero(sim_if.nq());
  q_full.head<2>() = q_init;
  sim_if.setJointPositions(q_full);
  sim_if.setJointVelocities(Eigen::VectorXd::Zero(sim_if.nv()));
  sim_if.forwardUpdate();
}

double smoothPulseEnvelope(double t, double t_start, double t_end,
                           double ramp_sec) {
  if (t <= t_start || t >= t_end) return 0.0;
  if (t < t_start + ramp_sec) {
    const double u = (t - t_start) / ramp_sec;
    return 0.5 * (1.0 - std::cos(M_PI * u));
  }
  if (t > t_end - ramp_sec) {
    const double u = (t_end - t) / ramp_sec;
    return 0.5 * (1.0 - std::cos(M_PI * u));
  }
  return 1.0;
}

Eigen::Vector2d scriptedBatchForce(double t, bool enabled) {
  if (!enabled) return Eigen::Vector2d::Zero();
  const double env1 = smoothPulseEnvelope(t, 10.0, 10.8, 0.15);
  if (env1 > 0.0) return env1 * Eigen::Vector2d(4.0, -3.0);
  const double env2 = smoothPulseEnvelope(t, 20.0, 20.8, 0.15);
  if (env2 > 0.0) return env2 * Eigen::Vector2d(-4.0, 3.0);
  return Eigen::Vector2d::Zero();
}

} // namespace

int main(int argc, char *argv[]) {
  sim::SimConfig cfg;
  if (!sim::parseCli(argc, argv, cfg)) return 0;

  const std::string urdf_path = sim::resolvePath(
      cfg.urdf_path, {"config/crane_x7_adaptive_energy.urdf",
                      "../config/crane_x7_adaptive_energy.urdf"});
  const std::string xml_path = sim::resolvePath(
      cfg.xml_path, {"config/crane_x7_adaptive_energy.xml",
                     "../config/crane_x7_adaptive_energy.xml"});

  crane_x7::RobotModel robot;
  robot.loadModel(urdf_path.c_str());
  if (!robot.hasModel()) {
    std::cerr << "[ERROR] Failed to load URDF: " << urdf_path << "\n";
    return 1;
  }

  char errbuf[1024] = {};
  mjModel *mj_model = mj_loadXML(xml_path.c_str(), nullptr, errbuf, sizeof(errbuf));
  if (!mj_model) {
    std::cerr << "[ERROR] Failed to load MuJoCo XML: " << xml_path << "\n"
              << errbuf << "\n";
    return 1;
  }
  mjData *mj_data = mj_makeData(mj_model);
  crane_x7::MujocoInterface mj(mj_model, mj_data);
  const int ee_body_id = findEndEffectorBody(mj_model);

  sim::MujocoViewer viewer(mj_model, mj_data, cfg.batch_mode,
                           "CRANE-X7 Adaptive Energy-Based Controller");

  crane_x7::AdaptiveEnergyController controller(
      sim::makeDefaultGains(cfg.max_torque));
  resetPlant(mj, cfg.q_init);

  const Eigen::Vector2d x_init =
      crane_x7::Planar2LinkKinematics::fk(cfg.q_init(0), cfg.q_init(1));
  const sim::SegmentTrajectory2D traj(x_init, cfg.point_a, cfg.point_b,
                                      cfg.approach_time, cfg.segment_time,
                                      cfg.cycles);

  const auto csv_parent = std::filesystem::path(cfg.csv_path).parent_path();
  if (!csv_parent.empty()) std::filesystem::create_directories(csv_parent);
  std::ofstream csv(cfg.csv_path);
  csv << "time,q1,q2,qd1,qd2,qdot1,qdot2,qd_dot1,qd_dot2,"
      << "tau1,tau2,tau_act1,tau_act2,x_act,y_act,x_des,y_des,"
      << "fx_ext,fy_ext,E2,p1,p2,p_bar1,p_bar2,K1,K2,kappa1,kappa2,psi1,psi2\n";

  const int sim_per_ctrl =
      std::max(1, static_cast<int>(std::round(cfg.dt_control / cfg.dt_sim)));
  const double total_duration = traj.totalDuration();

  std::mt19937 rng(42);
  std::normal_distribution<double> pos_noise(0.0, 0.0005);
  std::normal_distribution<double> vel_noise(0.0, 0.02);
  std::normal_distribution<double> tau_noise(0.0, 0.01);

  Eigen::Vector2d q_est = cfg.q_init;
  Eigen::Vector2d dq_est = Eigen::Vector2d::Zero();
  Eigen::Vector2d dq_filtered = Eigen::Vector2d::Zero();
  Eigen::Vector2d tau_filtered = Eigen::Vector2d::Zero();
  Eigen::Vector2d x_des = x_init;
  Eigen::Vector2d dx_des = Eigen::Vector2d::Zero();
  std::deque<Eigen::Vector2d> cmd_delay;
  bool first_sample = true;

  double sum_err_sq = 0.0;
  double max_err = 0.0;
  double min_tank = controller.tankEnergy();
  double max_tank = controller.tankEnergy();
  int steps_logged = 0;

  auto runControlStep = [&](double t) {
    const auto state = mj.readRobotState();

    constexpr double kEncRes = 4096.0 / (2.0 * M_PI);
    constexpr double kVelRes = 0.229 * (2.0 * M_PI / 60.0);
    const Eigen::Vector2d q_meas(
        std::round(state.q(0) * kEncRes) / kEncRes + pos_noise(rng),
        std::round(state.q(1) * kEncRes) / kEncRes + pos_noise(rng));
    const Eigen::Vector2d dq_raw(
        std::round(state.qdot(0) / kVelRes) * kVelRes + vel_noise(rng),
        std::round(state.qdot(1) / kVelRes) * kVelRes + vel_noise(rng));

    if (first_sample) {
      q_est = q_meas;
      dq_est = dq_raw;
      dq_filtered = dq_raw;
      tau_filtered.setZero();
      first_sample = false;
    } else {
      constexpr double kAlphaAb = 0.55;
      constexpr double kBetaAb = 0.12;
      constexpr double kAlphaVel = 0.35;
      for (int i = 0; i < 2; ++i) {
        const double q_pred = q_est(i) + dq_est(i) * cfg.dt_control;
        const double res = q_meas(i) - q_pred;
        q_est(i) = q_pred + kAlphaAb * res;
        dq_est(i) += (kBetaAb / cfg.dt_control) * res;
      }
      const Eigen::Vector2d fused = 0.70 * dq_est + 0.30 * dq_raw;
      dq_filtered = (1.0 - kAlphaVel) * dq_filtered + kAlphaVel * fused;
    }

    const Eigen::Vector2d x_act =
        crane_x7::Planar2LinkKinematics::fk(state.q(0), state.q(1));

    traj.evaluate(t, x_des, dx_des);
    const Eigen::Vector2d qd =
        crane_x7::Planar2LinkKinematics::ik(x_des(0), x_des(1), state.q(1),
                                            crane_x7::Planar2LinkKinematics::kDefaultL1,
                                            crane_x7::Planar2LinkKinematics::kDefaultL2,
                                            -1);
    const Eigen::Matrix2d J_des =
        crane_x7::Planar2LinkKinematics::jacobian(qd(0), qd(1));
    const Eigen::Matrix2d JJT_des =
        J_des * J_des.transpose() + 1e-4 * Eigen::Matrix2d::Identity();
    const Eigen::Vector2d qd_dot = J_des.transpose() * JJT_des.ldlt().solve(dx_des);

    robot.setState(q_est, dq_filtered);
    Eigen::VectorXd tau_raw =
        controller.compute(q_est, dq_filtered, qd, qd_dot, robot, t, cfg.dt_control);
    tau_raw(0) = std::clamp(tau_raw(0), -cfg.max_torque(0), cfg.max_torque(0));
    tau_raw(1) = std::clamp(tau_raw(1), -cfg.max_torque(1), cfg.max_torque(1));

    constexpr double kTorqueCmdAlpha = 0.45;
    tau_filtered = (1.0 - kTorqueCmdAlpha) * tau_filtered +
                   kTorqueCmdAlpha * tau_raw.head<2>();
    const Eigen::Vector2d tau_cmd = tau_filtered;

    cmd_delay.push_back(tau_cmd);
    Eigen::Vector2d delayed_tau = tau_cmd;
    if (cmd_delay.size() > 1) {
      delayed_tau = cmd_delay.front();
      cmd_delay.pop_front();
    }

    const double fric_j1 = 0.12 * std::tanh(state.qdot(0) / 0.03) +
                           0.05 * state.qdot(0) + 0.015 * std::sin(24.0 * state.q(0));
    const double fric_j4 = 0.08 * std::tanh(state.qdot(1) / 0.03) +
                           0.04 * state.qdot(1) + 0.01 * std::sin(24.0 * state.q(1));

    Eigen::VectorXd ctrl = Eigen::VectorXd::Zero(mj.nu());
    ctrl(0) = delayed_tau(0) - fric_j1 + tau_noise(rng);
    ctrl(1) = delayed_tau(1) - fric_j4 + tau_noise(rng);
    if (mj.nu() >= 3) {
      ctrl(2) = -20.0 * state.q(2) - 2.0 * state.qdot(2);
    }
    mj.writeControl(ctrl);

    const Eigen::Vector2d f_ext =
        viewer.isHeadless() ? scriptedBatchForce(t, cfg.inject_batch_pulse)
                            : viewer.externalForce(cfg.dt_control);
    mju_zero(mj_data->xfrc_applied, 6 * mj_model->nbody);
    if (ee_body_id >= 0 && ee_body_id < mj_model->nbody) {
      mj_data->xfrc_applied[6 * ee_body_id + 0] = f_ext(0);
      mj_data->xfrc_applied[6 * ee_body_id + 1] = f_ext(1);
    }

    const Eigen::Vector2d tau_act(mj_data->qfrc_actuator[0],
                                  mj_data->qfrc_actuator[1]);
    const auto &p = controller.powerFlow();
    const auto &p_bar = controller.powerFlowUpperBound();
    const auto &K = controller.adaptiveKComp();
    const auto &kappa = controller.adaptiveKappa();
    const auto &psi = controller.valveGain();
    const double E2 = controller.tankEnergy();
    const double err = (x_des - x_act).norm();

    sum_err_sq += err * err;
    max_err = std::max(max_err, err);
    min_tank = std::min(min_tank, E2);
    max_tank = std::max(max_tank, E2);
    ++steps_logged;

    if (csv.is_open()) {
      csv << std::fixed << std::setprecision(5)
          << t << "," << state.q(0) << "," << state.q(1) << "," << qd(0) << "," << qd(1)
          << "," << dq_filtered(0) << "," << dq_filtered(1) << "," << qd_dot(0)
          << "," << qd_dot(1) << "," << tau_cmd(0) << "," << tau_cmd(1) << ","
          << tau_act(0) << "," << tau_act(1) << "," << x_act(0) << ","
          << x_act(1) << "," << x_des(0) << "," << x_des(1) << "," << f_ext(0)
          << "," << f_ext(1) << "," << E2 << "," << p(0) << "," << p(1) << ","
          << p_bar(0) << "," << p_bar(1) << "," << K(0) << "," << K(1) << ","
          << kappa(0) << "," << kappa(1) << "," << psi(0) << "," << psi(1) << "\n";
    }

    mj.stepN(sim_per_ctrl);
  };

  if (viewer.isHeadless()) {
    const int total_steps =
        static_cast<int>(std::round(total_duration / cfg.dt_control));
    for (int step = 0; step < total_steps; ++step) {
      runControlStep(mj.getTime());
    }
  } else {
    double last_wall = glfwGetTime();
    double accumulator = 0.0;
    while (!viewer.shouldClose()) {
      const double now = glfwGetTime();
      const double wall_dt = std::min(now - last_wall, 0.1);
      last_wall = now;

      if (viewer.consumeResetRequest()) {
        resetPlant(mj, cfg.q_init);
        controller.reset();
        viewer.clearForces();
        q_est = cfg.q_init;
        dq_est.setZero();
        dq_filtered.setZero();
        tau_filtered.setZero();
        cmd_delay.clear();
        first_sample = true;
        accumulator = 0.0;
      }

      if (!viewer.isPaused()) {
        accumulator += wall_dt * viewer.simSpeed();
        int steps = 0;
        while (accumulator >= cfg.dt_control && steps < 50) {
          accumulator -= cfg.dt_control;
          runControlStep(mj.getTime());
          ++steps;
        }
      }

      viewer.render(x_des);
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }

  csv.close();
  mj_deleteData(mj_data);
  mj_deleteModel(mj_model);

  if (steps_logged > 0) {
    const double rmse_mm = std::sqrt(sum_err_sq / steps_logged) * 1000.0;
    std::cout << "Adaptive Energy Simulation Summary\n"
              << "  Steps         : " << steps_logged << " (" << total_duration
              << " s)\n"
              << "  Tracking RMSE : " << std::fixed << std::setprecision(2)
              << rmse_mm << " mm (Max: " << max_err * 1000.0 << " mm)\n"
              << "  Tank Energy   : [" << std::setprecision(3) << min_tank
              << ", " << max_tank << "] J\n"
              << "  Saved CSV     : " << cfg.csv_path << "\n";
  }
  return 0;
}

