// Reads the logs written by src/forceres/fusion/reference.py.
#pragma once

#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "forceres_controller/fusion_layer.hpp"

class ReferenceLog {
public:
  explicit ReferenceLog(const std::string & path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
      throw std::runtime_error("cannot open " + path);
    }
    std::string header, field;
    std::getline(file, header);
    std::istringstream fields(header);
    while (fields >> field) {
      const auto colon = field.find(':');
      const int size = std::stoi(field.substr(colon + 1));
      columns_[field.substr(0, colon)] = {width_, size};
      width_ += size;
    }
    const std::string rest((std::istreambuf_iterator<char>(file)), {});
    data_.resize(rest.size() / sizeof(double));
    std::copy(rest.begin(), rest.end(), reinterpret_cast<char *>(data_.data()));
    if (width_ == 0 || data_.empty() || data_.size() % static_cast<std::size_t>(width_) != 0) {
      throw std::runtime_error("damaged reference log " + path);
    }
  }

  int rows() const { return static_cast<int>(data_.size()) / width_; }

  Eigen::VectorXd get(const std::string & name, int row) const {
    const auto [start, size] = columns_.at(name);
    return Eigen::Map<const Eigen::VectorXd>(data_.data() + row * width_ + start, size);
  }
  double scalar(const std::string & name, int row) const { return get(name, row)[0]; }

  forceres::SensorFrame frame(int row) const {
    forceres::SensorFrame f;
    f.step = static_cast<int>(scalar("step", row));
    f.wrench = get("wrench", row);
    f.wrench_stamp = static_cast<int>(scalar("wrench_stamp", row));
    f.wrench_fresh = scalar("wrench_fresh", row) != 0.0;
    f.joints = get("joints", row);
    f.joint_velocities = get("joint_velocities", row);
    f.gripper = get("gripper", row);
    if (scalar("camera_valid", row) != 0.0) {
      f.camera = Eigen::Vector3d(get("camera", row));
    }
    f.camera_stamp = static_cast<int>(scalar("camera_stamp", row));
    return f;
  }

  std::array<float, forceres::kActionSize> vla_action(int row) const {
    std::array<float, forceres::kActionSize> a{};
    const Eigen::VectorXd v = get("vla_action", row);
    for (int i = 0; i < forceres::kActionSize; ++i) {
      a[static_cast<std::size_t>(i)] = static_cast<float>(v[i]);
    }
    return a;
  }

private:
  std::map<std::string, std::pair<int, int>> columns_;
  int width_ = 0;
  std::vector<double> data_;
};
