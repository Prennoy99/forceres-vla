#include "forceres_controller/fusion_layer.hpp"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace forceres {
namespace {

constexpr int kMaxContactSteps = 20;  // the contact duration input saturates after 1 s
constexpr double kMaxEpisodeSteps = 300.0;
constexpr double kReplanSteps = 10.0;
constexpr std::size_t kRotationHistory = 8;

Eigen::Vector3d vector3(const YAML::Node & node) {
  const auto v = node.as<std::array<double, 3>>();
  return {v[0], v[1], v[2]};
}

void require(bool ok, const std::string & what) {
  if (!ok) {
    throw std::runtime_error("unsupported fusion setting: " + what);
  }
}

}  // namespace

FusionConfig load_fusion_config(const std::string & task, const std::string & fusion_yaml,
                                const std::string & calibration_yaml,
                                const std::string & camera_yaml) {
  const YAML::Node fusion = YAML::LoadFile(fusion_yaml);
  const YAML::Node calibration = YAML::LoadFile(calibration_yaml);
  const YAML::Node cam = YAML::LoadFile(camera_yaml);
  const YAML::Node ft = fusion["force_torque"], t = fusion["tasks"][task];
  require(t.IsDefined(), "no task " + task);
  require(ft["filter"].as<std::string>() == "first_order", "filter");
  const YAML::Node touch = t["contact_update"];
  require(touch.IsDefined() && touch["kind"].as<std::string>() == "velocity" && !touch["offset"],
          "contact_update");

  FusionConfig c;
  c.force_torque = {ft["cutoff_hz"].as<double>(), ft["contact_on_n"].as<double>(),
                    ft["contact_off_n"].as<double>(), ft["bias_rate"].as<double>(),
                    calibration["mass"].as<double>(), vector3(calibration["com"])};
  c.tracker.initial_position = vector3(t["initial_position"]);
  c.tracker.initial_position_std = vector3(t["initial_position_std"]);
  c.tracker.initial_velocity_std = vector3(t["initial_velocity_std"]);
  c.tracker.accel_std = vector3(t["accel_std"]);
  c.tracker.accel_std_contact = vector3(t["accel_std_contact"] ? t["accel_std_contact"]
                                                               : t["accel_std"]);
  c.tracker.camera_std = vector3(fusion["camera_std"]);
  c.tracker.touch_std = vector3(touch["std"]);
  c.tracker.touch_window = touch["window"].as<int>();
  c.tracker.touch_max_distance = touch["max_distance"].as<double>();
  c.camera.fx = cam["fx"].as<double>();
  c.camera.fy = cam["fy"].as<double>();
  c.camera.cx = cam["cx"].as<double>();
  c.camera.cy = cam["cy"].as<double>();
  for (int i = 0; i < 3; ++i) {
    c.camera.rotation.row(i) = vector3(cam["rotation"][i]).transpose();
  }
  c.camera.translation = vector3(cam["translation"]);
  return c;
}

FusionLayer::FusionLayer(const FusionConfig & config)
: config_(config.tracker), force_torque_(config.force_torque),
  tracker_(config.tracker, config.camera) {}

void FusionLayer::reset() {
  force_torque_.reset();
  tracker_.reset();
  rotations_.clear();
  grips_.clear();
}

FusedState FusionLayer::step(const SensorFrame & frame) {
  const HandPose hand = forward_kinematics(frame.joints);
  rotations_.push_back(hand.rotation);
  if (rotations_.size() > kRotationHistory) {
    rotations_.pop_front();
  }
  grips_.push_back(hand.grip);
  if (grips_.size() > static_cast<std::size_t>(config_.touch_window) + 1) {
    grips_.pop_front();
  }
  const int last = static_cast<int>(rotations_.size()) - 1;
  const int age = std::clamp(frame.step - frame.wrench_stamp, 0, last);
  const WrenchEstimate w = force_torque_.step(
    frame.wrench, frame.wrench_fresh, rotations_[static_cast<std::size_t>(last - age)],
    hand.rotation);
  tracker_.step(w.contact, touch(w.contact, hand.grip), frame.camera,
                frame.step - frame.camera_stamp);
  const Vector6d & x = tracker_.state();
  return {w.wrench,      w.contact, w.contact_steps, x.head<3>(), x.tail<3>(),
          tracker_.covariance().diagonal(), hand};
}

// What the hand implies about the object's velocity while it touches something close to it.
std::optional<Eigen::Vector3d> FusionLayer::touch(bool contact,
                                                  const Eigen::Vector3d & grip) const {
  if (!contact || !tracker_.started() ||
      (grip - tracker_.state().head<3>()).norm() >= config_.touch_max_distance) {
    return std::nullopt;
  }
  return (grips_.back() - grips_.front()) / (static_cast<double>(grips_.size() - 1) * kDt);
}

Observation build_observation(const SensorFrame & frame, const FusedState & s,
                              const std::array<float, kActionSize> & vla_action, int episode_step,
                              int chunk_phase) {
  Eigen::Matrix<double, kObservationSize, 1> o;
  Eigen::Matrix<double, kActionSize, 1> action;
  for (int i = 0; i < kActionSize; ++i) {
    action[i] = vla_action[static_cast<std::size_t>(i)];
  }
  const double duration =
    static_cast<double>(std::min(s.contact_steps, kMaxContactSteps)) / kMaxContactSteps;
  o << s.hand.grip, s.hand.rotation.col(0), s.hand.rotation.col(1),
       frame.gripper[0] - frame.gripper[1], frame.joints, frame.joint_velocities,
       s.wrench, s.contact ? 1.0 : 0.0, duration,
       s.position - s.hand.grip, s.velocity, s.variance.cwiseSqrt(),
       action, episode_step / kMaxEpisodeSteps, chunk_phase / kReplanSteps;
  Observation out;
  for (int i = 0; i < kObservationSize; ++i) {
    out[static_cast<std::size_t>(i)] = static_cast<float>(o[i]);
  }
  return out;
}

}  // namespace forceres
