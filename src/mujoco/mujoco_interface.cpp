#include "crane_x7/mujoco_interface.hpp"

#include <algorithm>
#include <stdexcept>

#include <mujoco/mujoco.h>

namespace crane_x7 {

namespace {

inline const mjModel *toModel(const void *p) {
  return static_cast<const mjModel *>(p);
}
inline mjModel *toModel(void *p) { return static_cast<mjModel *>(p); }
inline const mjData *toData(const void *p) {
  return static_cast<const mjData *>(p);
}
inline mjData *toData(void *p) { return static_cast<mjData *>(p); }

} // namespace

MujocoInterface::MujocoInterface(void *mj_model, void *mj_data)
    : model_(mj_model), data_(mj_data) {
  if (!model_ || !data_) {
    throw std::invalid_argument(
        "MujocoInterface: model and data pointers must not be null");
  }
}

MujocoRobotState MujocoInterface::readRobotState() const {
  const mjModel *m = toModel(model_);
  const mjData *d = toData(data_);

  MujocoRobotState state;
  state.q = Eigen::VectorXd::Zero(m->nq);
  state.qdot = Eigen::VectorXd::Zero(m->nv);
  state.time = d->time;

  for (int i = 0; i < m->nq; ++i) state.q(i) = d->qpos[i];
  for (int i = 0; i < m->nv; ++i) state.qdot(i) = d->qvel[i];
  return state;
}

MujocoInterface::VectorXd MujocoInterface::readJointPositions() const {
  const mjModel *m = toModel(model_);
  const mjData *d = toData(data_);
  VectorXd q(m->nq);
  for (int i = 0; i < m->nq; ++i) q(i) = d->qpos[i];
  return q;
}

MujocoInterface::VectorXd MujocoInterface::readJointVelocities() const {
  const mjModel *m = toModel(model_);
  const mjData *d = toData(data_);
  VectorXd qdot(m->nv);
  for (int i = 0; i < m->nv; ++i) qdot(i) = d->qvel[i];
  return qdot;
}

std::vector<MujocoInterface::Vector3d>
MujocoInterface::readBodyPositions() const {
  const mjModel *m = toModel(model_);
  const mjData *d = toData(data_);

  std::vector<Vector3d> positions;
  positions.reserve(static_cast<std::size_t>(m->nbody));
  for (int b = 0; b < m->nbody; ++b) {
    const double *p = d->xpos + 3 * b;
    positions.emplace_back(p[0], p[1], p[2]);
  }
  return positions;
}

MujocoInterface::Vector3d MujocoInterface::readBodyPosition(int body_id) const {
  const mjModel *m = toModel(model_);
  const mjData *d = toData(data_);
  if (body_id < 0 || body_id >= m->nbody) {
    throw std::out_of_range("MujocoInterface::readBodyPosition: out of range");
  }
  const double *p = d->xpos + 3 * body_id;
  return {p[0], p[1], p[2]};
}

MujocoBodyPose MujocoInterface::readBodyPose(int body_id) const {
  const mjModel *m = toModel(model_);
  const mjData *d = toData(data_);
  if (body_id < 0 || body_id >= m->nbody) {
    throw std::out_of_range("MujocoInterface::readBodyPose: out of range");
  }

  MujocoBodyPose pose;
  pose.body_id = body_id;
  const double *pos = d->xpos + 3 * body_id;
  pose.position = {pos[0], pos[1], pos[2]};
  const double *mat = d->xmat + 9 * body_id;
  std::copy(mat, mat + 9, pose.rotation.begin());
  return pose;
}

void MujocoInterface::writeControl(const VectorXd &tau) const {
  const mjModel *m = toModel(model_);
  mjData *d = toData(data_);
  const int n = std::min(static_cast<int>(tau.size()), m->nu);
  for (int i = 0; i < n; ++i) d->ctrl[i] = tau(i);
}

void MujocoInterface::writeControlClamped(const VectorXd &tau,
                                          double tau_max) const {
  const mjModel *m = toModel(model_);
  mjData *d = toData(data_);
  const int n = std::min(static_cast<int>(tau.size()), m->nu);
  for (int i = 0; i < n; ++i) {
    d->ctrl[i] = std::clamp(tau(i), -tau_max, tau_max);
  }
}

void MujocoInterface::setActuatorControl(int actuator_id, double value) const {
  const mjModel *m = toModel(model_);
  mjData *d = toData(data_);
  if (actuator_id < 0 || actuator_id >= m->nu) {
    throw std::out_of_range("MujocoInterface::setActuatorControl: out of range");
  }
  d->ctrl[actuator_id] = value;
}

void MujocoInterface::zeroControl() const {
  const mjModel *m = toModel(model_);
  mjData *d = toData(data_);
  std::fill(d->ctrl, d->ctrl + m->nu, 0.0);
}

void MujocoInterface::step() { mj_step(toModel(model_), toData(data_)); }

void MujocoInterface::stepN(int n_steps) {
  mjModel *m = toModel(model_);
  mjData *d = toData(data_);
  for (int i = 0; i < n_steps; ++i) mj_step(m, d);
}

void MujocoInterface::forwardUpdate() {
  mj_forward(toModel(model_), toData(data_));
}

void MujocoInterface::reset() {
  mjModel *m = toModel(model_);
  mjData *d = toData(data_);
  if (m && d) {
    if (m->nkey > 0) {
      mj_resetDataKeyframe(m, d, 0);
    } else {
      mj_resetData(m, d);
    }
  }
}

void MujocoInterface::setJointPositions(const VectorXd &q) const {
  const mjModel *m = toModel(model_);
  mjData *d = toData(data_);
  const int n = std::min(static_cast<int>(q.size()), m->nq);
  for (int i = 0; i < n; ++i) d->qpos[i] = q(i);
}

void MujocoInterface::setJointVelocities(const VectorXd &qdot) const {
  const mjModel *m = toModel(model_);
  mjData *d = toData(data_);
  const int n = std::min(static_cast<int>(qdot.size()), m->nv);
  for (int i = 0; i < n; ++i) d->qvel[i] = qdot(i);
}

int MujocoInterface::nq() const { return toModel(model_)->nq; }
int MujocoInterface::nv() const { return toModel(model_)->nv; }
int MujocoInterface::nu() const { return toModel(model_)->nu; }
int MujocoInterface::nBody() const { return toModel(model_)->nbody; }
int MujocoInterface::nGeom() const { return toModel(model_)->ngeom; }
double MujocoInterface::timeStep() const { return toModel(model_)->opt.timestep; }
double MujocoInterface::getTime() const { return toData(data_)->time; }

} // namespace crane_x7
