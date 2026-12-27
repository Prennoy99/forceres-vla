#include "forceres_controller/force_torque.hpp"

#include <algorithm>
#include <cmath>

namespace forceres {
namespace {
constexpr double kGravity = 9.81;
constexpr double kRateHz = 20.0;
}  // namespace

ForceTorquePipeline::ForceTorquePipeline(const ForceTorqueConfig & config)
: config_(config), alpha_(1.0 - std::exp(-2.0 * M_PI * config.cutoff_hz / kRateHz)) {
  reset();
}

void ForceTorquePipeline::reset() {
  bias_.setZero();
  filtered_.setZero();
  bias_samples_ = contact_steps_ = 0;
  contact_ = false;
}

WrenchEstimate ForceTorquePipeline::step(
  const Vector6d & wrench, bool fresh, const Eigen::Matrix3d & sensor_rotation,
  const Eigen::Matrix3d & hand_rotation) {
  // In free space the sensor reads the force that holds the gripper up.
  Vector6d unloaded;
  const Eigen::Vector3d weight = config_.mass * kGravity * sensor_rotation.row(2).transpose();
  unloaded << wrench.head<3>() - weight, wrench.tail<3>() - config_.com.cross(weight);
  if (bias_samples_ == 0 && unloaded.head<3>().norm() < config_.contact_on_n) {
    bias_ = unloaded;  // the episode starts in free space
  }
  const Vector6d load = unloaded - bias_;

  // Contact is decided on the unfiltered load: it is large, so noise matters less than lag.
  contact_ = load.head<3>().norm() > (contact_ ? config_.contact_off_n : config_.contact_on_n);
  contact_steps_ = contact_ ? contact_steps_ + 1 : 0;
  if (fresh && !contact_) {
    ++bias_samples_;
    const double rate = std::max(config_.bias_rate, 1.0 / bias_samples_);  // plain mean at first
    bias_ += rate * (unloaded - bias_);
  }

  filtered_ += alpha_ * (load - filtered_);
  Vector6d out;
  out << -hand_rotation * filtered_.head<3>(), -hand_rotation * filtered_.tail<3>();
  return {out, contact_, contact_steps_};
}

}  // namespace forceres
