// The trained residual policy, run by ONNX Runtime on one CPU thread.
#pragma once

#include <onnxruntime_cxx_api.h>

#include <array>
#include <string>

#include "forceres_controller/fusion_layer.hpp"

namespace forceres {

class ResidualPolicy {
public:
  explicit ResidualPolicy(const std::string & onnx_file);
  // Observation scaling is part of the graph (D-009). Output in [-1, 1].
  std::array<float, kCorrectionSize> operator()(const Observation & observation);

private:
  Ort::Env env_;
  Ort::Session session_;
  Ort::MemoryInfo memory_;
};

}  // namespace forceres
