#pragma once

#include "lc0_encoder.hpp"
#include "position.hpp"
#include <array>
#include <memory>
#include <string>
#include <vector>

namespace axiom {

struct NNOutput {
    float value{0.0f}; // Expected score in [-1.0, +1.0] from stm's perspective
    std::array<float, LC0_POLICY_SIZE> policy{}; // Raw logits
};

class INeuralBackend {
public:
    virtual ~INeuralBackend() = default;
    virtual bool load_weights(const std::string& path) = 0;
    virtual std::string backend_name() const = 0;
    virtual int required_input_format() const { return 1; }
    virtual void evaluate_batch(const std::vector<Lc0InputTensor>& inputs,
                                const std::vector<const Position*>& positions,
                                std::vector<NNOutput>& outputs) = 0;
};

// Built-in heuristic fallback backend (used when no ONNX/PB weights are loaded)
class HeuristicNeuralBackend final : public INeuralBackend {
public:
    bool load_weights(const std::string& path) override;
    std::string backend_name() const override { return "HeuristicFallback"; }
    void evaluate_batch(const std::vector<Lc0InputTensor>& inputs,
                        const std::vector<const Position*>& positions,
                        std::vector<NNOutput>& outputs) override;
};

std::unique_ptr<INeuralBackend> create_neural_backend(const std::string& weightsPath,
                                                      const std::string& backendPref = "cuda",
                                                      int inputFormatOverride = 0);

} // namespace axiom
