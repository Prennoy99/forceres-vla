// Sensor readings in, state estimate and policy observation out.
// Port of src/forceres/fusion/layer.py and the "fused" condition (E4) of policies/observation.py.
#pragma once

#include <array>
#include <deque>
#include <optional>
#include <string>

#include "forceres_controller/force_torque.hpp"
#include "forceres_controller/object_ekf.hpp"

namespace forceres {

constexpr int kObservationSize = 53;
constexpr int kActionSize = 7;
constexpr int kCorrectionSize = 6;
using Observation = std::array<float, kObservationSize>;

// Everything that arrives in one control step. Stamps are in control steps since the start.
struct SensorFrame {
  int step;
  Vector6d wrench;  // last received value, sensor frame
  int wrench_stamp;
  bool wrench_fresh;  // false if this step's sample was lost
  Vector7d joints, joint_velocities;
  Eigen::Vector2d gripper;
  std::optional<Eigen::Vector3d> camera;  // (u, v, depth) if a measurement arrives now
  int camera_stamp;
};

struct FusedState {
  Vector6d wrench;
  bool contact;
  int contact_steps;
  Eigen::Vector3d position, velocity;
  Vector6d variance;
  HandPose hand;
};

struct FusionConfig {
  ForceTorqueConfig force_torque;
  TrackerConfig tracker;
  PinholeCamera camera;
};

// Reads the same files as the Python code: configs/fusion.yaml, configs/ft_calibration.yaml, and
// the camera file written by forceres-export-deploy. Throws if a setting is not supported here.
FusionConfig load_fusion_config(const std::string & task, const std::string & fusion_yaml,
                                const std::string & calibration_yaml,
                                const std::string & camera_yaml);

class FusionLayer {
public:
  explicit FusionLayer(const FusionConfig & config);
  void reset();
  FusedState step(const SensorFrame & frame);
  const ObjectEkf & tracker() const { return tracker_; }

private:
  std::optional<Eigen::Vector3d> touch(bool contact, const Eigen::Vector3d & grip) const;

  TrackerConfig config_;
  ForceTorquePipeline force_torque_;
  ObjectEkf tracker_;
  std::deque<Eigen::Matrix3d> rotations_;
  std::deque<Eigen::Vector3d> grips_;
};

Observation build_observation(const SensorFrame & frame, const FusedState & state,
                              const std::array<float, kActionSize> & vla_action, int episode_step,
                              int chunk_phase);

}  // namespace forceres
