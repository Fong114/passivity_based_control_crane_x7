#pragma once

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>

namespace crane_x7 {

struct Planar2LinkKinematics {
  static constexpr double kDefaultL1{0.250};
  static constexpr double kDefaultL2{0.371};

  static Eigen::Vector2d fk(double q1, double q2, double l1 = kDefaultL1,
                          double l2 = kDefaultL2) {
    const double x = l1 * std::cos(q1) + l2 * std::cos(q1 + q2);
    const double y = l1 * std::sin(q1) + l2 * std::sin(q1 + q2);
    return Eigen::Vector2d(x, y);
  }

  static Eigen::Matrix2d jacobian(double q1, double q2, double l1 = kDefaultL1,
                                 double l2 = kDefaultL2) {
    const double s1 = std::sin(q1);
    const double c1 = std::cos(q1);
    const double s12 = std::sin(q1 + q2);
    const double c12 = std::cos(q1 + q2);

    Eigen::Matrix2d J;
    J << -l1 * s1 - l2 * s12, -l2 * s12, l1 * c1 + l2 * c12, l2 * c12;
    return J;
  }

  static Eigen::Vector2d ik(double x, double y, double current_q2,
                           double l1 = kDefaultL1, double l2 = kDefaultL2,
                           int elbow_sign = 1) {
    const double r2 = x * x + y * y;
    const double cos_q2 = std::clamp(
        (r2 - l1 * l1 - l2 * l2) / (2.0 * l1 * l2), -1.0, 1.0);

    double sin_q2 = std::sqrt(std::max(0.0, 1.0 - cos_q2 * cos_q2));
    const int branch = (elbow_sign != 0) ? elbow_sign : ((current_q2 < 0.0) ? -1 : 1);
    if (branch < 0) {
      sin_q2 = -sin_q2;
    }

    const double q2 = std::atan2(sin_q2, cos_q2);
    const double k1 = l1 + l2 * std::cos(q2);
    const double k2 = l2 * std::sin(q2);
    double q1 = std::atan2(y, x) - std::atan2(k2, k1);

    while (q1 > M_PI) {
      q1 -= 2.0 * M_PI;
    }
    while (q1 < -M_PI) {
      q1 += 2.0 * M_PI;
    }

    return Eigen::Vector2d(q1, q2);
  }
};

}  // namespace crane_x7
