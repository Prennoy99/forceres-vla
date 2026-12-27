// The C++ code against the Python code, stage by stage, on recorded episodes (D-010).
// Test data: forceres-export-deploy --fixtures. FORCERES_LOGS can name a folder with more logs.
#include <gtest/gtest.h>

#include <cstdlib>
#include <filesystem>
#include <iostream>

#include "forceres_controller/residual_policy.hpp"
#include "reference_log.hpp"

namespace fs = std::filesystem;
using namespace forceres;  // NOLINT

namespace {

constexpr double kFusionTolerance = 1e-6;
constexpr double kPolicyTolerance = 1e-4;

fs::path data_dir() {
  const char * more = std::getenv("FORCERES_LOGS");
  return more != nullptr ? fs::path(more) : fs::path(TEST_DATA);
}

std::vector<std::string> logs() {
  std::vector<std::string> out;
  for (const auto & entry : fs::directory_iterator(data_dir())) {
    if (entry.path().extension() == ".bin") {
      out.push_back(entry.path().stem().string());
    }
  }
  std::sort(out.begin(), out.end());
  return out;
}

FusionConfig config(const std::string & log) {
  const std::string task = log.substr(0, log.find('_'));
  return load_fusion_config(task, CONFIGS "/fusion.yaml", CONFIGS "/ft_calibration.yaml",
                            (data_dir() / (task + "_camera.yaml")).string());
}

double difference(const Eigen::VectorXd & a, const Eigen::VectorXd & b) {
  return (a - b).cwiseAbs().maxCoeff();
}

template <std::size_t N>
Eigen::VectorXd to_eigen(const std::array<float, N> & values) {
  return Eigen::Map<const Eigen::Matrix<float, N, 1>>(values.data()).template cast<double>();
}

class Parity : public ::testing::TestWithParam<std::string> {
protected:
  Parity() : log((data_dir() / (GetParam() + ".bin")).string()), cfg(config(GetParam())) {}
  ReferenceLog log;
  FusionConfig cfg;
};

TEST_P(Parity, ForceTorquePipeline) {
  ForceTorquePipeline pipeline(cfg.force_torque);
  std::vector<Eigen::Matrix3d> rotations;
  double worst = 0.0;
  for (int i = 0; i < log.rows(); ++i) {
    const SensorFrame f = log.frame(i);
    rotations.push_back(forward_kinematics(f.joints).rotation);
    const int measured = std::max({f.wrench_stamp, i - 7, 0});  // Python keeps 8 rotations
    const auto w = pipeline.step(f.wrench, f.wrench_fresh,
                                 rotations[static_cast<std::size_t>(measured)], rotations.back());
    worst = std::max(worst, difference(w.wrench, log.get("out_wrench", i)));
    ASSERT_EQ(w.contact, log.scalar("out_contact", i) != 0.0) << "step " << i;
    ASSERT_EQ(w.contact_steps, static_cast<int>(log.scalar("out_contact_steps", i)));
  }
  RecordProperty("largest_difference", std::to_string(worst));
  EXPECT_LT(worst, kFusionTolerance);
}

TEST_P(Parity, ObjectTracker) {
  FusionLayer layer(cfg);
  double worst = 0.0, worst_nis = 0.0;
  for (int i = 0; i < log.rows(); ++i) {
    const FusedState s = layer.step(log.frame(i));
    worst = std::max({worst, difference(s.position, log.get("out_position", i)),
                      difference(s.velocity, log.get("out_velocity", i)),
                      difference(s.variance, log.get("out_variance", i))});
    const double nis = layer.tracker().nis().value_or(-1.0);
    worst_nis = std::max(worst_nis, std::abs(nis - log.scalar("out_nis", i)));
    ASSERT_EQ(layer.tracker().resets(), static_cast<int>(log.scalar("out_resets", i)));
  }
  EXPECT_LT(worst, kFusionTolerance);
  EXPECT_LT(worst_nis, kFusionTolerance);
}

TEST_P(Parity, Policy) {
  ResidualPolicy policy((data_dir() / "policy.onnx").string());
  double worst = 0.0;
  for (int i = 0; i < log.rows(); ++i) {
    Observation o;
    const Eigen::VectorXd logged = log.get("out_observation", i);
    for (int j = 0; j < kObservationSize; ++j) {
      o[static_cast<std::size_t>(j)] = static_cast<float>(logged[j]);
    }
    worst = std::max(worst, difference(to_eigen(policy(o)), log.get("out_correction", i)));
  }
  EXPECT_LT(worst, kPolicyTolerance);
}

TEST_P(Parity, WholeChain) {
  FusionLayer layer(cfg);
  ResidualPolicy policy((data_dir() / "policy.onnx").string());
  double worst_observation = 0.0, worst = 0.0;
  for (int episode = 0; episode < 2; ++episode) {  // the second one checks reset()
    layer.reset();
    for (int i = 0; i < log.rows(); ++i) {
      const SensorFrame f = log.frame(i);
      const Observation o = build_observation(f, layer.step(f), log.vla_action(i), i, i % 10);
      worst_observation =
        std::max(worst_observation, difference(to_eigen(o), log.get("out_observation", i)));
      worst = std::max(worst, difference(to_eigen(policy(o)), log.get("out_correction", i)));
    }
  }
  EXPECT_LT(worst_observation, kPolicyTolerance);
  EXPECT_LT(worst, kPolicyTolerance);
  std::cout << GetParam() << ": observation " << worst_observation << ", correction " << worst
            << "\n";
}

INSTANTIATE_TEST_SUITE_P(Logs, Parity, ::testing::ValuesIn(logs()),
                         [](const auto & info) { return info.param; });

TEST(Coverage, TheLogsReachTheRareBranches) {
  int resets = 0, rejected = 0, lost = 0, contact = 0;
  bool first_lost = false;
  for (const auto & name : logs()) {
    const ReferenceLog log((data_dir() / (name + ".bin")).string());
    resets += static_cast<int>(log.scalar("out_resets", log.rows() - 1));
    first_lost = first_lost || log.scalar("wrench_fresh", 0) == 0.0;
    for (int i = 0; i < log.rows(); ++i) {
      rejected += log.scalar("out_nis", i) > 11.35;
      lost += log.scalar("wrench_fresh", i) == 0.0;
      contact += log.scalar("out_contact", i) != 0.0;
    }
  }
  if (std::getenv("FORCERES_LOGS") == nullptr) {
    EXPECT_GT(resets, 0);
    EXPECT_GT(rejected, 0);
    EXPECT_GT(lost, 0);
    EXPECT_GT(contact, 0);
    EXPECT_TRUE(first_lost);
  }
}

}  // namespace
