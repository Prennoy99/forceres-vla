// Object-state EKF: position and velocity of one tracked point in the base frame.
// Port of src/forceres/fusion/ekf.py. Late camera measurements are applied at the time they were
// taken: the filter goes back in a short history, updates, and replays the steps since.
#pragma once

#include <deque>
#include <optional>

#include "forceres_controller/kinematics.hpp"

namespace forceres {

constexpr double kDt = 0.05;  // s, one control step

struct TrackerConfig {
  Eigen::Vector3d initial_position, initial_position_std, initial_velocity_std;
  Eigen::Vector3d accel_std, accel_std_contact;
  Eigen::Vector3d camera_std;
  Eigen::Vector3d touch_std;  // contact update: the object moves with the hand
  int touch_window;           // steps over which the hand speed is measured
  double touch_max_distance;
};

class ObjectEkf {
public:
  ObjectEkf(const TrackerConfig & config, const PinholeCamera & camera);
  void reset();
  // Advance one control step. `touch` is the object velocity implied by the hand.
  // `age` is how many steps ago the image was taken.
  void step(bool contact, const std::optional<Eigen::Vector3d> & touch,
            const std::optional<Eigen::Vector3d> & uvz, int age);

  bool started() const { return !history_.empty(); }
  const Vector6d & state() const { return history_.back().x; }
  const Matrix6d & covariance() const { return history_.back().p; }
  std::optional<double> nis() const { return nis_; }  // of this step's camera measurement
  int resets() const { return resets_; }

private:
  struct Step {
    Vector6d x;
    Matrix6d p;
    bool contact;
    std::optional<Eigen::Vector3d> touch;
  };
  void advance(const Step * previous, Step & step) const;
  void camera_update(Step & step, const Eigen::Vector3d & uvz);

  PinholeCamera camera_;
  Vector6d x0_;
  Matrix6d p0_, q_, q_contact_;
  Eigen::Matrix3d r_camera_, r_touch_;
  std::deque<Step> history_;
  int rejected_in_a_row_, resets_;
  std::optional<double> nis_;
};

}  // namespace forceres
