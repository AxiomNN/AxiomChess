#pragma once

#include "lc0_encoder.hpp"
#include "movegen.hpp"
#include "neural_backend.hpp"
#include "position.hpp"
#include "types.hpp"
#include <array>
#include <atomic>
#include <cstdint>
#include <vector>

namespace axiom::RootTactics {

struct Config {
    bool enabled{true};
    int candidates{32};
    int depth{12};
    int maxMs{2000};
    int nodesPerCandidate{15000};
    int proofThreads{4};
    float attackPrior{0.10f};   // beta_A in the root prior correction
    float proofWeight{0.20f};   // beta_AB in the root prior correction
    float proofFloor{4.0f};     // logit floor below best prior for proven sacrifices
    int proofPseudoVisits{20};  // MCTS virtual visits for proven root moves
    float proofQBonus{1.00f};   // persistent parent-perspective Q bonus
    bool useNnEval{true};       // NN value at proof leaves when backend is present
    INeuralBackend* backend{nullptr};
    std::atomic<uint64_t>* nnEvalCounter{nullptr};
    bool debug{false};
};

// [B? no, root only] For each legal root move, estimate attack-potential in [-1,1].
void compute_attack(const Position& pos,
                    const MoveList& legal,
                    std::vector<float>& out);

// Select root moves for bounded alpha-beta proof search.
std::vector<int> select_candidates(const Position& pos,
                                   const MoveList& legal,
                                   const std::array<float, LC0_POLICY_SIZE>& policy,
                                   const std::vector<float>& attack,
                                   const Config& cfg);

// Fills proofCp[legal index] with alpha-beta score in centipawns.
void run_proof(const Position& pos,
               const MoveList& legal,
               const std::vector<int>& candidates,
               const Config& cfg,
               std::vector<float>& proofCp,
               uint64_t& nodes,
               const std::atomic<bool>* stop);

} // namespace axiom::RootTactics
