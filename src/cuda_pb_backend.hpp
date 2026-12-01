#pragma once

#include "neural_backend.hpp"
#include "pb_loader.hpp"
#include <memory>
#include <string>

namespace axiom {

// Creates a native CUDA FP16 Tensor Core backend from a parsed PbNet.
// Returns nullptr if the network architecture is not supported or CUDA init fails.
std::unique_ptr<INeuralBackend> create_cuda_pb_backend(const std::string& weightsPath, const PbNet& net);

} // namespace axiom
