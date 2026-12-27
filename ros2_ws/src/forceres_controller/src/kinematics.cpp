#include "forceres_controller/kinematics.hpp"

#include <array>
#include <cmath>

namespace forceres {
namespace {

struct Link {
  Eigen::Vector3d offset;
  Eigen::Matrix3d rotation;
};

Eigen::Matrix3d rot_z(double angle) {
  const double c = std::cos(angle), s = std::sin(angle);
  Eigen::Matrix3d r;
  r << c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0;
  return r;
}

// Quarter turns about x between the links; every joint turns about its local z axis.
Link link(double x, double y, double z, int quarter_turns) {
  Eigen::Matrix3d r;
  const double s = quarter_turns;
  r << 1.0, 0.0, 0.0, 0.0, s == 0.0 ? 1.0 : 0.0, -s, 0.0, s, s == 0.0 ? 1.0 : 0.0;
  return {Eigen::Vector3d(x, y, z), r};
}

const std::array<Link, 7> kLinks = {
    link(0.0, 0.0, 0.333, 0),      link(0.0, 0.0, 0.0, -1),  link(0.0, -0.316, 0.0, 1),
    link(0.0825, 0.0, 0.0, 1),     link(-0.0825, 0.384, 0.0, -1), link(0.0, 0.0, 0.0, 1),
    link(0.088, 0.0, 0.0, 1),
};
constexpr double kFlangeToSensor = 0.1065;
constexpr double kSensorToGrip = 0.097;
const double kSensorYaw = -2.0 * std::atan2(0.383, 0.924) - 0.5 * M_PI;  // as in robosuite

}  // namespace

HandPose forward_kinematics(const Vector7d & joints) {
  Eigen::Vector3d position = Eigen::Vector3d::Zero();
  Eigen::Matrix3d rotation = Eigen::Matrix3d::Identity();
  for (int i = 0; i < 7; ++i) {
    position += rotation * kLinks[i].offset;
    rotation = rotation * kLinks[i].rotation * rot_z(joints[i]);
  }
  rotation = rotation * rot_z(kSensorYaw);
  return {position + (kFlangeToSensor + kSensorToGrip) * rotation.col(2), rotation};
}

Eigen::Vector3d PinholeCamera::project(const Eigen::Vector3d & point) const {
  const Eigen::Vector3d p = rotation * point + translation;
  return {fx * p.x() / p.z() + cx, fy * p.y() / p.z() + cy, p.z()};
}

Eigen::Vector3d PinholeCamera::back_project(const Eigen::Vector3d & uvz) const {
  const double z = uvz.z();
  const Eigen::Vector3d ray((uvz.x() - cx) / fx * z, (uvz.y() - cy) / fy * z, z);
  return rotation.transpose() * (ray - translation);
}

Matrix36d PinholeCamera::jacobian(const Eigen::Vector3d & point) const {
  const Eigen::Vector3d p = rotation * point + translation;
  Eigen::Matrix3d d;
  d << fx / p.z(), 0.0, -fx * p.x() / (p.z() * p.z()),
       0.0, fy / p.z(), -fy * p.y() / (p.z() * p.z()),
       0.0, 0.0, 1.0;
  Matrix36d h = Matrix36d::Zero();
  h.leftCols<3>() = d * rotation;
  return h;
}

}  // namespace forceres
