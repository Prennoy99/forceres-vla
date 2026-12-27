// ROS 2 node: sensor topics and the VLA's action in, correction out.
//
// Lockstep: one correction per /vla_action. A control step is complete when all four inputs have
// arrived; the sender waits for the answer before it sends the next step.
// Stamps say when something was measured. The start of an episode is the stamp of its first
// /vla_action. A force reading counts as new if its stamp is newer than the last one. If the
// first reading of an episode was lost, the held value is stamped two steps before the start.
#include <chrono>
#include <cmath>
#include <optional>
#include <string>
#include <unordered_map>

#include <forceres_msgs/msg/object_observation.hpp>
#include <forceres_msgs/msg/object_state_estimate.hpp>
#include <forceres_msgs/msg/residual_action.hpp>
#include <forceres_msgs/msg/vla_action.hpp>
#include <geometry_msgs/msg/wrench_stamped.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/joint_state.hpp>

#include "forceres_controller/residual_policy.hpp"

namespace forceres {

using sensor_msgs::msg::JointState;
using geometry_msgs::msg::WrenchStamped;
using forceres_msgs::msg::ObjectObservation;
using forceres_msgs::msg::ObjectStateEstimate;
using forceres_msgs::msg::ResidualAction;
using forceres_msgs::msg::VlaAction;
using Clock = std::chrono::steady_clock;

class ResidualController : public rclcpp::Node {
public:
  ResidualController()
  : Node("residual_controller"),
    layer_(load_fusion_config(
      declare_parameter<std::string>("task"), declare_parameter<std::string>("fusion_file"),
      declare_parameter<std::string>("calibration_file"),
      declare_parameter<std::string>("camera_file"))),
    policy_(declare_parameter<std::string>("policy_file")) {
    policy_(Observation{});  // the first call is slow, so make it before the first step
    const auto qos = rclcpp::QoS(10).reliable();
    joints_sub_ = listen<JointState>("joint_states", qos, joints_);
    wrench_sub_ = listen<WrenchStamped>("ft_sensor/raw", qos, wrench_);
    object_sub_ = listen<ObjectObservation>("object_observation", qos, object_);
    action_sub_ = listen<VlaAction>("vla_action", qos, action_);
    residual_pub_ = create_publisher<ResidualAction>("residual_action", qos);
    state_pub_ = create_publisher<ObjectStateEstimate>("object_state_estimate", qos);
    RCLCPP_INFO(get_logger(), "ready");
  }

private:
  template <typename Message>
  typename rclcpp::Subscription<Message>::SharedPtr listen(
    const std::string & topic, const rclcpp::QoS & qos,
    typename Message::ConstSharedPtr & slot) {
    return create_subscription<Message>(
      topic, qos, [this, &slot](typename Message::ConstSharedPtr message) {
        slot = std::move(message);
        step_if_complete();
      });
  }

  void step_if_complete() {
    if (!joints_ || !wrench_ || !object_ || !action_ ||
        rclcpp::Time(joints_->header.stamp) != rclcpp::Time(action_->header.stamp)) {
      return;
    }
    const auto began = Clock::now();
    const auto joints = std::move(joints_);
    const auto wrench = std::move(wrench_);
    const auto object = std::move(object_);
    const auto action = std::move(action_);
    joints_.reset();
    wrench_.reset();
    object_.reset();
    action_.reset();

    const int step = static_cast<int>(action->episode_step);
    if (step == 0) {
      layer_.reset();
      episode_start_ = rclcpp::Time(action->header.stamp);
      last_wrench_stamp_ = -2;
    } else if (step != next_step_) {
      RCLCPP_ERROR(get_logger(), "expected step %d, got %d: no correction", next_step_, step);
      return;
    }
    const std::optional<SensorFrame> frame = to_frame(*joints, *wrench, *object, step);
    if (!frame) {
      return;
    }
    next_step_ = step + 1;

    const FusedState state = layer_.step(*frame);
    const Observation observation = build_observation(
      *frame, state, action->action, step, static_cast<int>(action->chunk_phase));
    const auto fused = Clock::now();
    ResidualAction out;
    out.correction = policy_(observation);
    const auto done = Clock::now();
    out.header = action->header;
    out.episode_step = action->episode_step;
    out.compute_us = std::chrono::duration<double, std::micro>(done - began).count();
    out.inference_us = std::chrono::duration<double, std::micro>(done - fused).count();
    residual_pub_->publish(out);
    publish_state(state, action->header);
  }

  int step_of(const builtin_interfaces::msg::Time & stamp) const {
    return static_cast<int>(std::lround((rclcpp::Time(stamp) - episode_start_).seconds() / kDt));
  }

  std::optional<SensorFrame> to_frame(const JointState & joints, const WrenchStamped & wrench,
                                      const ObjectObservation & object, int step) {
    SensorFrame f;
    f.step = step;
    std::unordered_map<std::string, std::size_t> index;
    for (std::size_t i = 0; i < joints.name.size(); ++i) {
      index[joints.name[i]] = i;
    }
    if (joints.position.size() != joints.name.size() ||
        joints.velocity.size() != joints.name.size()) {
      RCLCPP_ERROR(get_logger(), "joint_states needs positions and velocities");
      return std::nullopt;
    }
    for (int i = 0; i < 9; ++i) {
      const std::string name = i < 7 ? "panda_joint" + std::to_string(i + 1)
                                     : "panda_finger_joint" + std::to_string(i - 6);
      const auto found = index.find(name);
      if (found == index.end()) {
        RCLCPP_ERROR(get_logger(), "joint_states has no %s", name.c_str());
        return std::nullopt;
      }
      if (i < 7) {
        f.joints[i] = joints.position[found->second];
        f.joint_velocities[i] = joints.velocity[found->second];
      } else {
        f.gripper[i - 7] = joints.position[found->second];
      }
    }
    const auto & force = wrench.wrench.force;
    const auto & torque = wrench.wrench.torque;
    f.wrench << force.x, force.y, force.z, torque.x, torque.y, torque.z;
    f.wrench_stamp = step_of(wrench.header.stamp);
    f.wrench_fresh = f.wrench_stamp > last_wrench_stamp_;
    last_wrench_stamp_ = f.wrench_stamp;
    if (object.valid) {
      f.camera = Eigen::Vector3d(object.u, object.v, object.depth);
    }
    f.camera_stamp = step_of(object.header.stamp);
    return f;
  }

  void publish_state(const FusedState & s, const std_msgs::msg::Header & header) {
    ObjectStateEstimate out;
    out.header = header;
    Eigen::Map<Eigen::Vector3d>(out.position.data()) = s.position;
    Eigen::Map<Eigen::Vector3d>(out.velocity.data()) = s.velocity;
    Eigen::Map<Vector6d>(out.variance.data()) = s.variance;
    Eigen::Map<Vector6d>(out.wrench.data()) = s.wrench;
    out.contact = s.contact;
    out.contact_steps = static_cast<uint32_t>(s.contact_steps);
    out.tracker_resets = static_cast<uint32_t>(layer_.tracker().resets());
    state_pub_->publish(out);
  }

  FusionLayer layer_;
  ResidualPolicy policy_;
  rclcpp::Time episode_start_;
  int next_step_ = 0, last_wrench_stamp_ = -2;
  // The newest message of each input, until its step is complete.
  JointState::ConstSharedPtr joints_;
  WrenchStamped::ConstSharedPtr wrench_;
  ObjectObservation::ConstSharedPtr object_;
  VlaAction::ConstSharedPtr action_;
  rclcpp::Subscription<JointState>::SharedPtr joints_sub_;
  rclcpp::Subscription<WrenchStamped>::SharedPtr wrench_sub_;
  rclcpp::Subscription<ObjectObservation>::SharedPtr object_sub_;
  rclcpp::Subscription<VlaAction>::SharedPtr action_sub_;
  rclcpp::Publisher<ResidualAction>::SharedPtr residual_pub_;
  rclcpp::Publisher<ObjectStateEstimate>::SharedPtr state_pub_;
};

}  // namespace forceres

int main(int argc, char ** argv) {
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<forceres::ResidualController>());
  rclcpp::shutdown();
  return 0;
}
