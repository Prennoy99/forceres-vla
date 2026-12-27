#include "forceres_controller/residual_policy.hpp"

#include <stdexcept>
#include <vector>

namespace forceres {
namespace {

Ort::SessionOptions one_thread() {
  Ort::SessionOptions options;
  options.SetIntraOpNumThreads(1);
  options.SetInterOpNumThreads(1);
  return options;
}

}  // namespace

ResidualPolicy::ResidualPolicy(const std::string & onnx_file)
: env_(ORT_LOGGING_LEVEL_WARNING, "residual_policy"),
  session_(env_, onnx_file.c_str(), one_thread()),
  memory_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {
  const auto shape = session_.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
  if (shape.size() != 2 || shape[1] != kObservationSize) {
    throw std::runtime_error("the policy does not expect a fused (E4) observation: " + onnx_file);
  }
}

std::array<float, kCorrectionSize> ResidualPolicy::operator()(const Observation & observation) {
  static constexpr const char * kInput[] = {"observation"};
  static constexpr const char * kOutput[] = {"correction"};
  constexpr std::array<int64_t, 2> in_shape = {1, kObservationSize};
  constexpr std::array<int64_t, 2> out_shape = {1, kCorrectionSize};
  Observation input = observation;  // the API wants a mutable buffer
  std::array<float, kCorrectionSize> correction{};
  const Ort::Value in = Ort::Value::CreateTensor<float>(
    memory_, input.data(), input.size(), in_shape.data(), in_shape.size());
  Ort::Value out = Ort::Value::CreateTensor<float>(
    memory_, correction.data(), correction.size(), out_shape.data(), out_shape.size());
  session_.Run(Ort::RunOptions{nullptr}, kInput, &in, 1, kOutput, &out, 1);
  return correction;
}

}  // namespace forceres
