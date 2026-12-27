// Gravity compensation, bias tracking, filtering and contact detection.
// Port of src/forceres/fusion/ft_pipeline.py.
#pragma once

#include "forceres_controller/kinematics.hpp"

namespace forceres {

struct ForceTorqueConfig {
  double cutoff_hz, contact_on_n, contact_off_n, bias_rate;
  double mass;          // gripper, from the calibration
  Eigen::Vector3d com;  // centre of mass in the sensor frame
};

struct WrenchEstimate {
  Vector6d wrench;  // filtered, environment on gripper, base axes
  bool contact;
  int contact_steps;
};

class ForceTorquePipeline {
public:
  explicit ForceTorquePipeline(const ForceTorqueConfig & config);
  void reset();
  // `sensor_rotation` is the hand orientation when the wrench was measured.
  WrenchEstimate step(const Vector6d & wrench, bool fresh, const Eigen::Matrix3d & sensor_rotation,
                      const Eigen::Matrix3d & hand_rotation);

private:
  ForceTorqueConfig config_;
  double alpha_;  // first-order low-pass
  Vector6d bias_, filtered_;
  int bias_samples_, contact_steps_;
  bool contact_;
};

}  // namespace forceres
