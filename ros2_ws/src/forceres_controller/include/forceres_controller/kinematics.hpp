// Panda forward kinematics and the pinhole camera, in the robot base frame.
// Port of src/forceres/sensors/kinematics.py.
#pragma once

#include <Eigen/Dense>

namespace forceres {

using Vector6d = Eigen::Matrix<double, 6, 1>;
using Vector7d = Eigen::Matrix<double, 7, 1>;
using Matrix6d = Eigen::Matrix<double, 6, 6>;
using Matrix36d = Eigen::Matrix<double, 3, 6>;

struct HandPose {
  Eigen::Vector3d grip;      // point between the fingertips
  Eigen::Matrix3d rotation;  // force sensor frame -> base; the grip has the same orientation
};

HandPose forward_kinematics(const Vector7d & joints);

// x right, y down, z forward. `rotation` and `translation` map base to camera coordinates.
struct PinholeCamera {
  double fx, fy, cx, cy;
  Eigen::Matrix3d rotation;
  Eigen::Vector3d translation;

  Eigen::Vector3d project(const Eigen::Vector3d & point) const;     // -> (u, v, depth)
  Eigen::Vector3d back_project(const Eigen::Vector3d & uvz) const;  // (u, v, depth) -> point
  Matrix36d jacobian(const Eigen::Vector3d & point) const;          // for position and velocity
};

}  // namespace forceres
