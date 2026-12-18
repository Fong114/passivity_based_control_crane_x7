#include "crane_x7/robot_model.hpp"

#include <cmath>
#include <string>

#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Warray-bounds"
#endif
#include <pinocchio/algorithm/center-of-mass.hpp>
#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/jacobian.hpp>
#include <pinocchio/algorithm/kinematics.hpp>
#include <pinocchio/algorithm/rnea.hpp>
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

namespace crane_x7 {

RobotModel::RobotModel(const RobotParams& params)
    : params_(params) {
    state_ = RobotState();
}

RobotModel::~RobotModel() = default;

void RobotModel::loadModel(const char* modelPath) {
    if (modelPath == nullptr || std::string(modelPath).empty()) {
        has_pinocchio_model_ = false;
        return;
    }

    try {
        pinocchio::Model temp_model;
        pinocchio::urdf::buildModel(modelPath, temp_model);
        model_ = temp_model;
        data_ = pinocchio::Data(model_);
        has_pinocchio_model_ = true;

        if (model_.existFrame("crane_x7_end_effector_link")) {
            ee_frame_id_ = model_.getFrameId("crane_x7_end_effector_link");
        } else if (model_.existFrame("crane_x7_gripper_base_link")) {
            ee_frame_id_ = model_.getFrameId("crane_x7_gripper_base_link");
        } else if (model_.existFrame("crane_x7_wrist_link")) {
            ee_frame_id_ = model_.getFrameId("crane_x7_wrist_link");
        } else {
            ee_frame_id_ = static_cast<pinocchio::FrameIndex>(model_.nframes - 1);
        }

        state_.q = Eigen::VectorXd::Zero(model_.nq);
        state_.qdot = Eigen::VectorXd::Zero(model_.nv);
        state_.qddot = Eigen::VectorXd::Zero(model_.nv);
    } catch (...) {
        has_pinocchio_model_ = false;
    }
}

void RobotModel::updateState() {}

void RobotModel::setState(const VectorXd& q,
                          const VectorXd& qdot,
                          const VectorXd& qddot) {
    state_.q = q;

    const int size = static_cast<int>(state_.q.size());
    if (size == 0) {
        state_.qdot.resize(0);
        state_.qddot.resize(0);
        return;
    }

    state_.qdot = (qdot.size() == size) ? qdot : Eigen::VectorXd::Zero(size);
    state_.qddot = (qddot.size() == size) ? qddot : Eigen::VectorXd::Zero(size);
}

void RobotModel::setJointCommand(int jointIndex, double value) {
    if (jointIndex < 0 || jointIndex >= static_cast<int>(state_.q.size())) {
        return;
    }
    state_.q(jointIndex) = value;
}

double RobotModel::getJointPosition(int jointIndex) const {
    if (jointIndex < 0 || jointIndex >= static_cast<int>(state_.q.size())) {
        return 0.0;
    }
    return state_.q(jointIndex);
}

double RobotModel::getJointVelocity(int jointIndex) const {
    if (jointIndex < 0 || jointIndex >= static_cast<int>(state_.qdot.size())) {
        return 0.0;
    }
    return state_.qdot(jointIndex);
}

int RobotModel::dof() const {
    if (has_pinocchio_model_) {
        return model_.nq;
    }
    return static_cast<int>(state_.q.size());
}

bool RobotModel::hasModel() const {
    return has_pinocchio_model_;
}

void RobotModel::setParams(const RobotParams& params) {
    params_ = params;
}

const RobotParams& RobotModel::params() const {
    return params_;
}

const RobotState& RobotModel::state() const {
    return state_;
}

void RobotModel::setGravity(const Vector3d& g) {
    if (has_pinocchio_model_) {
        model_.gravity.linear() = g;
    }
}

RobotModel::Vector3d RobotModel::forwardKinematicsPosition() const {
    if (has_pinocchio_model_) {
        if (state_.q.size() != model_.nq) {
            return Vector3d::Zero();
        }

        pinocchio::forwardKinematics(model_, data_, state_.q);
        pinocchio::updateFramePlacements(model_, data_);

        if (ee_frame_id_ < static_cast<pinocchio::FrameIndex>(model_.nframes)) {
            return data_.oMf[ee_frame_id_].translation();
        }
        const int joint_id = model_.njoints - 1;
        const auto p = data_.oMi[joint_id].translation();
        return p;
    }

    if (state_.q.size() < 3) {
        return Vector3d::Zero();
    }

    const double q2 = state_.q(0);
    const double q4 = state_.q(1);
    const double q6 = state_.q(2);

    Vector3d p;
    p << params_.L1 * std::cos(q2) + params_.L2 * std::cos(q2 + q4) + params_.L3 * std::cos(q2 + q4 + q6),
         params_.L1 * std::sin(q2) + params_.L2 * std::sin(q2 + q4) + params_.L3 * std::sin(q2 + q4 + q6),
         0.0;
    return p;
}

RobotModel::Matrix4d RobotModel::forwardKinematicsPose() const {
    if (has_pinocchio_model_) {
        if (state_.q.size() != model_.nq) {
            return Matrix4d::Identity();
        }

        pinocchio::forwardKinematics(model_, data_, state_.q);
        pinocchio::updateFramePlacements(model_, data_);

        Matrix4d T = Matrix4d::Identity();
        if (ee_frame_id_ < static_cast<pinocchio::FrameIndex>(model_.nframes)) {
            T.block<3,3>(0,0) = data_.oMf[ee_frame_id_].rotation();
            T.block<3,1>(0,3) = data_.oMf[ee_frame_id_].translation();
        } else {
            const int joint_id = model_.njoints - 1;
            const auto& pose = data_.oMi[joint_id];
            T.block<3,3>(0,0) = pose.rotation();
            T.block<3,1>(0,3) = pose.translation();
        }
        return T;
    }

    if (state_.q.size() < 3) {
        return Matrix4d::Identity();
    }

    const double q2 = state_.q(0);
    const double q4 = state_.q(1);
    const double q6 = state_.q(2);

    const double pitch = q2 + q4 + q6;
    Matrix3d R;
    R << std::cos(pitch),  0, std::sin(pitch),
         0,                1, 0,
         -std::sin(pitch), 0, std::cos(pitch);

    Vector3d p;
    p << params_.L1 * std::cos(q2) + params_.L2 * std::cos(q2 + q4) + params_.L3 * std::cos(q2 + q4 + q6),
         params_.L1 * std::sin(q2) + params_.L2 * std::sin(q2 + q4) + params_.L3 * std::sin(q2 + q4 + q6),
         0.0;
         
    Matrix4d T = Matrix4d::Identity();
    T.block<3,3>(0,0) = R;
    T.block<3,1>(0,3) = p;
    return T;
}

RobotModel::MatrixXd RobotModel::jacobianPosition() const {
    if (has_pinocchio_model_) {
        if (state_.q.size() != model_.nq) {
            return MatrixXd::Zero(3, 0);
        }

        pinocchio::computeJointJacobians(model_, data_, state_.q);
        pinocchio::updateFramePlacements(model_, data_);

        MatrixXd J6 = MatrixXd::Zero(6, model_.nv);
        if (ee_frame_id_ < static_cast<pinocchio::FrameIndex>(model_.nframes)) {
            pinocchio::getFrameJacobian(model_, data_, ee_frame_id_, pinocchio::LOCAL_WORLD_ALIGNED, J6);
        } else {
            const int joint_id = model_.njoints - 1;
            J6 = pinocchio::getJointJacobian(model_, data_, joint_id, pinocchio::LOCAL_WORLD_ALIGNED);
        }
        return J6.topRows(3);
    }

    if (state_.q.size() == 2) {
        const double q1 = state_.q(0);
        const double q2 = state_.q(1);
        const double s1 = std::sin(q1);
        const double s12 = std::sin(q1 + q2);
        const double c1 = std::cos(q1);
        const double c12 = std::cos(q1 + q2);

        MatrixXd J = MatrixXd::Zero(3, 2);
        J(0, 0) = -params_.L1 * s1 - params_.L2 * s12;
        J(0, 1) = -params_.L2 * s12;
        J(1, 0) = params_.L1 * c1 + params_.L2 * c12;
        J(1, 1) = params_.L2 * c12;
        return J;
    }

    if (state_.q.size() < 3) {
        return MatrixXd::Zero(3, 0);
    }

    const double q2 = state_.q(0);
    const double q4 = state_.q(1);
    const double q6 = state_.q(2);

    const double s1 = std::sin(q2);
    const double s12 = std::sin(q2 + q4);
    const double s123 = std::sin(q2 + q4 + q6);
    const double c1 = std::cos(q2);
    const double c12 = std::cos(q2 + q4);
    const double c123 = std::cos(q2 + q4 + q6);

    MatrixXd J = MatrixXd::Zero(3, 3);
    J << -params_.L1 * s1 - params_.L2 * s12 - params_.L3 * s123,
         -params_.L2 * s12 - params_.L3 * s123,
         -params_.L3 * s123,
         params_.L1 * c1 + params_.L2 * c12 + params_.L3 * c123,
         params_.L2 * c12 + params_.L3 * c123,
         params_.L3 * c123,
         0.0, 0.0, 0.0;
    return J;
}

RobotModel::MatrixXd RobotModel::jacobianAngular() const {
    if (has_pinocchio_model_) {
        if (state_.q.size() != model_.nq) {
            return MatrixXd::Zero(3, 0);
        }

        pinocchio::computeJointJacobians(model_, data_, state_.q);
        pinocchio::updateFramePlacements(model_, data_);

        MatrixXd J6 = MatrixXd::Zero(6, model_.nv);
        if (ee_frame_id_ < static_cast<pinocchio::FrameIndex>(model_.nframes)) {
            pinocchio::getFrameJacobian(model_, data_, ee_frame_id_, pinocchio::LOCAL_WORLD_ALIGNED, J6);
        } else {
            const int joint_id = model_.njoints - 1;
            J6 = pinocchio::getJointJacobian(model_, data_, joint_id, pinocchio::LOCAL_WORLD_ALIGNED);
        }
        return J6.bottomRows(3);
    }

    if (state_.q.size() < 3) {
        return MatrixXd::Zero(3, 0);
    }

    MatrixXd Jw = MatrixXd::Zero(3, 3);
    Jw << 0.0, 0.0, 0.0,
          1.0, 1.0, 1.0, // Rotation around Y axis
          0.0, 0.0, 0.0;
    return Jw;
}

RobotModel::MatrixXd RobotModel::jacobianFull() const {
    if (has_pinocchio_model_) {
        if (state_.q.size() != model_.nq) {
            return MatrixXd::Zero(6, 0);
        }

        pinocchio::computeJointJacobians(model_, data_, state_.q);
        pinocchio::updateFramePlacements(model_, data_);

        MatrixXd J6 = MatrixXd::Zero(6, model_.nv);
        if (ee_frame_id_ < static_cast<pinocchio::FrameIndex>(model_.nframes)) {
            pinocchio::getFrameJacobian(model_, data_, ee_frame_id_, pinocchio::LOCAL_WORLD_ALIGNED, J6);
        } else {
            const int joint_id = model_.njoints - 1;
            J6 = pinocchio::getJointJacobian(model_, data_, joint_id, pinocchio::LOCAL_WORLD_ALIGNED);
        }
        return J6;
    }

    if (state_.q.size() < 3) {
        return MatrixXd::Zero(6, 0);
    }

    MatrixXd J = MatrixXd::Zero(6, 3);
    J.topRows(3) = jacobianPosition();
    J.bottomRows(3) = jacobianAngular();
    return J;
}

RobotModel::MatrixXd RobotModel::massMatrix() const {
    if (has_pinocchio_model_) {
        if (state_.q.size() != model_.nq) {
            return MatrixXd::Zero(0, 0);
        }

        pinocchio::crba(model_, data_, state_.q);
        data_.M.triangularView<Eigen::StrictlyLower>() =
            data_.M.transpose().triangularView<Eigen::StrictlyLower>();
        return data_.M;
    }

    if (state_.q.size() == 2) {
        const double q2 = state_.q(1);
        const double m1 = params_.m1;
        const double m2 = params_.m2;
        const double l1 = params_.L1;
        const double l2 = params_.L2;
        const double coupling = m2 * l1 * l2 * std::cos(q2);

        MatrixXd M(2, 2);
        M(0, 0) = (m1 + m2) * l1 * l1 + m2 * l2 * l2 +
                  params_.I1z + params_.I2z + 2.0 * coupling;
        M(0, 1) = m2 * l2 * l2 + params_.I2z + coupling;
        M(1, 0) = M(0, 1);
        M(1, 1) = m2 * l2 * l2 + params_.I2z;
        return M;
    }

    if (state_.q.size() == 3) {
        const double q2 = state_.q(1);
        const double q3 = state_.q(2);
        const double m1 = params_.m1;
        const double m2 = params_.m2;
        const double m3 = (params_.m3 > 0.0) ? params_.m3 : 0.350;
        const double l1 = params_.L1;
        const double l2 = params_.L2;
        const double l3 = (params_.L3 > 0.0) ? params_.L3 : 0.121;
        const double lc1 = (params_.lc1 > 0.0) ? params_.lc1 : (l1 * 0.5);
        const double lc2 = (params_.lc2 > 0.0) ? params_.lc2 : (l2 * 0.5);
        const double lc3 = (params_.lc3 > 0.0) ? params_.lc3 : (l3 * 0.5);

        const double I1z = params_.I1z;
        const double I2z = params_.I2z;
        const double I3z = (params_.I3z > 0.0) ? params_.I3z : 5.0e-4;

        const double a1 = m1 * lc1 * lc1 + I1z + (m2 + m3) * l1 * l1;
        const double a2 = m2 * lc2 * lc2 + I2z + m3 * l2 * l2;
        const double a3 = m3 * lc3 * lc3 + I3z;
        const double b12 = (m2 * lc2 + m3 * l2) * l1;
        const double b13 = m3 * l1 * lc3;
        const double b23 = m3 * l2 * lc3;

        const double c2 = std::cos(q2);
        const double c3 = std::cos(q3);
        const double c23 = std::cos(q2 + q3);

        MatrixXd M = MatrixXd::Zero(3, 3);
        M(2, 2) = a3;
        M(1, 2) = a3 + b23 * c3;
        M(2, 1) = M(1, 2);
        M(0, 2) = M(1, 2) + b13 * c23;
        M(2, 0) = M(0, 2);
        M(1, 1) = a2 + a3 + 2.0 * b23 * c3;
        M(0, 1) = a2 + a3 + b12 * c2 + b13 * c23 + 2.0 * b23 * c3;
        M(1, 0) = M(0, 1);
        M(0, 0) = a1 + a2 + a3 + 2.0 * b12 * c2 + 2.0 * b13 * c23 + 2.0 * b23 * c3;
        return M;
    }

    const int n = static_cast<int>(state_.q.size());
    return MatrixXd::Identity(n, n);
}

RobotModel::VectorXd RobotModel::gravityVector() const {
    if (has_pinocchio_model_) {
        if (state_.q.size() != model_.nq) {
            return VectorXd::Zero(0);
        }

        pinocchio::computeGeneralizedGravity(model_, data_, state_.q);
        return data_.g;
    }

    return VectorXd::Zero(static_cast<int>(state_.q.size()));
}

RobotModel::MatrixXd RobotModel::coriolisMatrix() const {
    if (has_pinocchio_model_) {
        if (state_.q.size() != model_.nq || state_.qdot.size() != model_.nv) {
            return MatrixXd::Zero(0, 0);
        }

        pinocchio::computeCoriolisMatrix(model_, data_, state_.q, state_.qdot);
        return data_.C;
    }

    if (state_.q.size() == 2 && state_.qdot.size() == 2) {
        const double coupling =
            params_.m2 * params_.L1 * params_.L2 * std::sin(state_.q(1));
        const double dq1 = state_.qdot(0);
        const double dq2 = state_.qdot(1);

        MatrixXd C = MatrixXd::Zero(2, 2);
        C(0, 0) = -coupling * dq2;
        C(0, 1) = -coupling * (dq1 + dq2);
        C(1, 0) = coupling * dq1;
        return C;
    }

    if (state_.q.size() == 3 && state_.qdot.size() == 3) {
        const double q2 = state_.q(1);
        const double q3 = state_.q(2);
        const double m2 = params_.m2;
        const double m3 = (params_.m3 > 0.0) ? params_.m3 : 0.350;
        const double l1 = params_.L1;
        const double l2 = params_.L2;
        const double lc2 = (params_.lc2 > 0.0) ? params_.lc2 : (l2 * 0.5);
        const double lc3 = (params_.lc3 > 0.0) ? params_.lc3 : ((params_.L3 > 0.0 ? params_.L3 : 0.121) * 0.5);

        const double b12 = (m2 * lc2 + m3 * l2) * l1;
        const double b13 = m3 * l1 * lc3;
        const double b23 = m3 * l2 * lc3;

        const double s2 = std::sin(q2);
        const double s3 = std::sin(q3);
        const double s23 = std::sin(q2 + q3);

        const double dq1 = state_.qdot(0);
        const double dq2 = state_.qdot(1);
        const double dq3 = state_.qdot(2);

        MatrixXd C = MatrixXd::Zero(3, 3);
        const double h1 = -b12 * s2 - b13 * s23;
        const double h3 = -b23 * s3;

        C(0, 0) = h1 * dq2 + (-b13 * s23) * dq3;
        C(0, 1) = h1 * (dq1 + dq2) + (-b13 * s23) * dq3;
        C(0, 2) = (-b13 * s23) * (dq1 + dq2 + dq3);

        C(1, 0) = -h1 * dq1 + h3 * dq3;
        C(1, 1) = h3 * dq3;
        C(1, 2) = h3 * (dq1 + dq2 + dq3);

        C(2, 0) = b13 * s23 * dq1 - h3 * (dq1 + dq2);
        C(2, 1) = -h3 * (dq1 + dq2);
        C(2, 2) = 0.0;
        return C;
    }

    const int n = static_cast<int>(state_.q.size());
    return MatrixXd::Zero(n, n);
}

RobotModel::VectorXd RobotModel::coriolisVector() const {
    if (has_pinocchio_model_) {
        if (state_.q.size() != model_.nq || state_.qdot.size() != model_.nv) {
            return VectorXd::Zero(0);
        }

        pinocchio::computeCoriolisMatrix(model_, data_, state_.q, state_.qdot);
        return data_.C * state_.qdot;
    }

    return VectorXd::Zero(static_cast<int>(state_.q.size()));
}

RobotModel::VectorXd RobotModel::inverseDynamics() const {
    if (has_pinocchio_model_) {
        if (state_.q.size() != model_.nq ||
            state_.qdot.size() != model_.nv ||
            state_.qddot.size() != model_.nv) {
            return VectorXd::Zero(0);
        }

        pinocchio::rnea(model_, data_, state_.q, state_.qdot, state_.qddot);
        return data_.tau;
    }

    const int n = static_cast<int>(state_.q.size());
    if (n == 0) {
        return VectorXd::Zero(0);
    }

    return massMatrix() * state_.qddot + coriolisVector() + gravityVector();
}

void RobotModel::updateKinematics() {
    if (!has_pinocchio_model_) return;
    if (state_.q.size() != model_.nq) return;
    if (state_.qdot.size() != model_.nv) return;

    pinocchio::forwardKinematics(model_, data_, state_.q, state_.qdot);
    pinocchio::updateFramePlacements(model_, data_);
    pinocchio::computeJointJacobians(model_, data_, state_.q);
}

RobotModel::Vector3d RobotModel::linkPosition(int joint_id) const {
    if (!has_pinocchio_model_) return Vector3d::Zero();
    if (joint_id < 0 || joint_id >= model_.njoints) return Vector3d::Zero();
    return data_.oMi[joint_id].translation();
}

RobotModel::MatrixXd RobotModel::linkJacobianPosition(int joint_id) const {
    if (!has_pinocchio_model_) return MatrixXd::Zero(3, 0);
    if (joint_id < 0 || joint_id >= model_.njoints) return MatrixXd::Zero(3, 0);

    auto J6 = pinocchio::getJointJacobian(
        model_, data_,
        static_cast<pinocchio::JointIndex>(joint_id),
        pinocchio::LOCAL_WORLD_ALIGNED);
    return J6.topRows(3);
}

std::vector<RobotModel::Vector3d> RobotModel::allLinkPositions() const {
    std::vector<Vector3d> positions;
    if (!has_pinocchio_model_) return positions;
    positions.reserve(static_cast<std::size_t>(model_.njoints + 1));
    for (int j = 0; j < model_.njoints; ++j) {
        positions.push_back(data_.oMi[j].translation());
    }
    if (ee_frame_id_ < static_cast<pinocchio::FrameIndex>(model_.nframes)) {
        positions.push_back(data_.oMf[ee_frame_id_].translation());
    }
    return positions;
}

std::vector<RobotModel::MatrixXd> RobotModel::allLinkJacobians() const {
    std::vector<MatrixXd> jacobians;
    if (!has_pinocchio_model_) return jacobians;
    jacobians.reserve(static_cast<std::size_t>(model_.njoints + 1));
    for (int j = 0; j < model_.njoints; ++j) {
        auto J6 = pinocchio::getJointJacobian(
            model_, data_,
            static_cast<pinocchio::JointIndex>(j),
            pinocchio::LOCAL_WORLD_ALIGNED);
        jacobians.push_back(J6.topRows(3));
    }
    if (ee_frame_id_ < static_cast<pinocchio::FrameIndex>(model_.nframes)) {
        MatrixXd J6 = MatrixXd::Zero(6, model_.nv);
        pinocchio::getFrameJacobian(model_, data_, ee_frame_id_, pinocchio::LOCAL_WORLD_ALIGNED, J6);
        jacobians.push_back(J6.topRows(3));
    }
    return jacobians;
}

}  // namespace crane_x7
