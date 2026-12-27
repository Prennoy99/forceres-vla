#include "forceres_controller/object_ekf.hpp"

namespace forceres {
namespace {

constexpr double kChi2_99_3dof = 11.344866730144373;
constexpr int kLockout = 5;         // rejected images in a row before starting again (D-012)
constexpr std::size_t kHistory = 8;  // steps kept; must exceed the camera delay

Eigen::Matrix3d variance(const Eigen::Vector3d & std) {
  return std.array().square().matrix().asDiagonal();
}

// Piecewise-constant random acceleration, independent per axis.
Matrix6d process_noise(const Eigen::Vector3d & accel_std) {
  const Eigen::Matrix3d var = variance(accel_std);
  constexpr double dt2 = kDt * kDt;
  Matrix6d q;
  q << dt2 * dt2 / 4.0 * var, dt2 * kDt / 2.0 * var, dt2 * kDt / 2.0 * var, dt2 * var;
  return q;
}

// Gated Kalman update in Joseph form. Returns the squared Mahalanobis distance.
double update(Vector6d & x, Matrix6d & p, const Eigen::Vector3d & innovation, const Matrix36d & h,
              const Eigen::Matrix3d & r) {
  const Eigen::Matrix3d s_inv = (h * p * h.transpose() + r).inverse();
  const double distance = innovation.dot(s_inv * innovation);
  if (distance <= kChi2_99_3dof) {
    const Eigen::Matrix<double, 6, 3> k = p * h.transpose() * s_inv;
    x += k * innovation;
    const Matrix6d a = Matrix6d::Identity() - k * h;
    p = (a * p * a.transpose() + k * r * k.transpose()).eval();
  }
  return distance;
}

}  // namespace

ObjectEkf::ObjectEkf(const TrackerConfig & c, const PinholeCamera & camera)
: camera_(camera), p0_(Matrix6d::Zero()), q_(process_noise(c.accel_std)),
  q_contact_(process_noise(c.accel_std_contact)), r_camera_(variance(c.camera_std)),
  r_touch_(variance(c.touch_std)) {
  x0_ << c.initial_position, Eigen::Vector3d::Zero();
  p0_.topLeftCorner<3, 3>() = variance(c.initial_position_std);
  p0_.bottomRightCorner<3, 3>() = variance(c.initial_velocity_std);
  reset();
}

void ObjectEkf::reset() {
  history_.clear();
  rejected_in_a_row_ = resets_ = 0;
  nis_.reset();
}

void ObjectEkf::step(bool contact, const std::optional<Eigen::Vector3d> & touch,
                     const std::optional<Eigen::Vector3d> & uvz, int age) {
  nis_.reset();
  Step next{x0_, p0_, contact, touch};
  advance(history_.empty() ? nullptr : &history_.back(), next);
  history_.push_back(next);
  if (history_.size() > kHistory) {
    history_.pop_front();
  }
  if (!uvz || age < 0 || age >= static_cast<int>(history_.size())) {
    return;
  }
  const std::size_t start = history_.size() - 1 - static_cast<std::size_t>(age);
  camera_update(history_[start], *uvz);
  for (std::size_t i = start + 1; i < history_.size(); ++i) {
    advance(&history_[i - 1], history_[i]);
  }
}

void ObjectEkf::advance(const Step * previous, Step & step) const {
  if (previous == nullptr) {
    step.x = x0_;
    step.p = p0_;
  } else {
    Matrix6d f = Matrix6d::Identity();
    f.topRightCorner<3, 3>().diagonal().setConstant(kDt);
    step.x = f * previous->x;
    step.p = f * previous->p * f.transpose() + (step.contact ? q_contact_ : q_);
  }
  if (step.touch) {
    Matrix36d h = Matrix36d::Zero();
    h.rightCols<3>().setIdentity();
    update(step.x, step.p, *step.touch - step.x.tail<3>(), h, r_touch_);
  }
}

void ObjectEkf::camera_update(Step & step, const Eigen::Vector3d & uvz) {
  const Eigen::Vector3d position = step.x.head<3>();
  nis_ = update(step.x, step.p, uvz - camera_.project(position), camera_.jacobian(position),
                r_camera_);
  if (*nis_ <= kChi2_99_3dof) {
    rejected_in_a_row_ = 0;
    return;
  }
  if (++rejected_in_a_row_ >= kLockout) {
    step.x << camera_.back_project(uvz), Eigen::Vector3d::Zero();
    step.p = p0_;
    rejected_in_a_row_ = 0;
    ++resets_;
  }
}

}  // namespace forceres
