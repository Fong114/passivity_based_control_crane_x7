#pragma once

#include <array>
#include <vector>
#include <Eigen/Dense>

namespace crane_x7 {

struct MujocoRobotState {
  Eigen::VectorXd q;
  Eigen::VectorXd qdot;
  double time = 0.0;
};

struct MujocoBodyPose {
  int body_id = 0;
  std::array<double, 3> position = {0.0, 0.0, 0.0};
  std::array<double, 9> rotation = {};
};

class MujocoInterface {
public:
  using VectorXd = Eigen::VectorXd;
  using Vector3d = Eigen::Vector3d;

  MujocoInterface(void *mj_model, void *mj_data);
  ~MujocoInterface() = default;

  MujocoInterface(const MujocoInterface &) = delete;
  MujocoInterface &operator=(const MujocoInterface &) = delete;

  MujocoRobotState readRobotState() const;
  VectorXd readJointPositions() const;
  VectorXd readJointVelocities() const;
  std::vector<Vector3d> readBodyPositions() const;
  Vector3d readBodyPosition(int body_id) const;
  MujocoBodyPose readBodyPose(int body_id) const;

  void writeControl(const VectorXd &tau) const;
  void writeControlClamped(const VectorXd &tau, double tau_max) const;
  void setActuatorControl(int actuator_id, double value) const;
  void zeroControl() const;

  void step();
  void stepN(int n_steps);
  void forwardUpdate();
  void reset();

  void setJointPositions(const VectorXd &q) const;
  void setJointVelocities(const VectorXd &qdot) const;

  int nq() const;
  int nv() const;
  int nu() const;
  int nBody() const;
  int nGeom() const;
  double timeStep() const;
  double getTime() const;

  void *rawModel() const { return model_; }
  void *rawData() const { return data_; }

private:
  void *model_;
  void *data_;
};

} // namespace crane_x7
