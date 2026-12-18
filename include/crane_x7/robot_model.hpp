#pragma once

#include <string>
#include <vector>

#include <Eigen/Dense>
#include <pinocchio/algorithm/crba.hpp>
#include <pinocchio/multibody/data.hpp>
#include <pinocchio/multibody/model.hpp>
#include <pinocchio/parsers/urdf.hpp>

namespace crane_x7 {

struct RobotParams {
  double m1 = 0.641;
  double m2 = 0.457;
  double m3 = 0.690;

  double L1 = 0.10;
  double L2 = 0.19;
  double L3 = 0.21;

  double lc1 = 0.05;
  double lc2 = 0.09;
  double lc3 = 0.11;

  double I1z = 5.0e-4;
  double I2z = 8.0e-4;
  double I3z = 1.0e-3;

  double g = 9.81;
};

struct RobotState {
  Eigen::VectorXd q = Eigen::VectorXd();
  Eigen::VectorXd qdot = Eigen::VectorXd();
  Eigen::VectorXd qddot = Eigen::VectorXd();
};

class RobotModel {
public:
  using Vector2d = Eigen::Vector2d;
  using Vector3d = Eigen::Vector3d;
  using VectorXd = Eigen::VectorXd;
  using MatrixXd = Eigen::MatrixXd;
  using Matrix2x3d = Eigen::Matrix<double, 2, 3>;
  using Matrix1x3d = Eigen::Matrix<double, 1, 3>;
  using Matrix3d = Eigen::Matrix3d;
  using Matrix4d = Eigen::Matrix4d;

  RobotModel(const RobotParams &params = RobotParams());
  ~RobotModel();

  void loadModel(const char *modelPath);
  void updateState();
  void updateKinematics();

  void setState(const VectorXd &q, const VectorXd &qdot = VectorXd(),
                const VectorXd &qddot = VectorXd());
  void setJointCommand(int jointIndex, double value);
  double getJointPosition(int jointIndex) const;
  double getJointVelocity(int jointIndex) const;
  int dof() const;
  bool hasModel() const;

  Vector3d linkPosition(int joint_id) const;
  MatrixXd linkJacobianPosition(int joint_id) const;
  std::vector<Vector3d> allLinkPositions() const;
  std::vector<MatrixXd> allLinkJacobians() const;

  void setParams(const RobotParams &params);
  const RobotParams &params() const;
  const RobotState &state() const;
  void setGravity(const Vector3d &g);

  Vector3d forwardKinematicsPosition() const;
  Matrix4d forwardKinematicsPose() const;
  MatrixXd jacobianPosition() const;
  MatrixXd jacobianAngular() const;
  MatrixXd jacobianFull() const;
  MatrixXd massMatrix() const;
  MatrixXd coriolisMatrix() const;
  VectorXd gravityVector() const;
  VectorXd coriolisVector() const;
  VectorXd inverseDynamics() const;

private:
  RobotParams params_;
  RobotState state_;
  bool has_pinocchio_model_ = false;
  pinocchio::Model model_;
  mutable pinocchio::Data data_;
  pinocchio::FrameIndex ee_frame_id_ = 0;
};

} // namespace crane_x7
