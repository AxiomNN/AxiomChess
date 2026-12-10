#pragma once

#include "neural_backend.hpp"
#include "root_tactics.hpp"
#include "nn_cache.hpp"
#include "position.hpp"
#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <vector>

namespace axiom {

struct AtcConfig {
    int maxReplies{8};         // K: max forced opponent replies per candidate move
    float alphaPolicy{0.30f};  // alpha_p: strength of signed ATC policy evidence
    float betaCp{50.0f};       // beta: centipawn threshold for positive tactic evidence
    float tauSigCp{100.0f};    // tau_s: sigmoid temperature in centipawns
    float clipLogit{2.00f};    // L: max |logit delta| applied to NN prior
    float heatScaleCp{300.0f}; // centipawn denominator for tactical heat gate rho(s)
    float kappaMax{0.20f};     // kappa_max: max gated value blend (0..0.35, 0 = Policy-Only)
    float tauOrCp{150.0f};     // tau_o: temperature for response confidence c(s)
};

enum class SelectionPolicy {
    ClassicHybrid,
    Lc0Pure
};

struct MctsConfig {
    float cpuct{1.75f};
    int maxTacticalPly{6};
    int threads{1};
    int batchSize{16};
    bool useTacticalFilter{true};
    bool useTacticalPolicyBoost{false};
    AtcConfig atc{};
    uint64_t nodeLimit{0};
    int timeLimitMs{0};
    bool hasTimeLimit{false};
    bool enableEarlyStop{false};
    bool useSyzygy{true};
    // Bumped by Searcher whenever weights/mode/ATC params change.
    uint64_t cacheGeneration{0};
    // Weight of the quiescence certificate in hybrid_mcts value fusion.
    float hybridQWeight{0.35f};
    RootTactics::Config rootProof{};
    bool rootProofAuto{false};
    std::atomic<uint64_t>* nnEvalCounter{nullptr};

    // All production search modes share the Lc0Pure selection policy:
    // FPU, logarithmic cpuct(N), LCB and collision-tolerant pipelining.
    // ClassicHybrid remains only as a diagnostic fallback for A/B experiments
    // and for direct MctsConfig users.
    SelectionPolicy selectionPolicy{SelectionPolicy::Lc0Pure};
    float cpuctBase{38739.0f};
    float cpuctFactor{3.894f};
    float fpuValue{0.33f};
    float policySoftmaxTemp{1.359f};
    float lcbStdevs{4.0f};
    float lcbMinVisitProportion{0.5f};
};

struct MctsNode {
    Move move{Move::none()};
    float prior{0.0f};
    uint32_t visits{0};
    uint32_t virtualLoss{0};
    double totalValue{0.0}; // From this node's side-to-move perspective
    double totalValueSq{0.0}; // Sum of squared backed-up values (for LCB)
    bool expanded{false};
    bool isTerminal{false};
    bool inFlight{false};
    float terminalValue{0.0f};
    float proofQBonus{0.0f}; // persistent root-prior Q bonus (parent perspective)
    std::vector<std::unique_ptr<MctsNode>> children;

    double q() const {
        return visits > 0 ? (totalValue / static_cast<double>(visits)) : 0.0;
    }
};

inline bool uses_lc0_policy(const MctsConfig& cfg) {
    return cfg.selectionPolicy == SelectionPolicy::Lc0Pure;
}

inline bool is_proven_win(const MctsNode& c) {
    return c.proofQBonus >= 0.5f;
}

inline bool is_proven_loss(const MctsNode& c) {
    return c.proofQBonus <= -0.5f;
}

inline double root_adjusted_score(const MctsNode& c) {
    return (c.visits > 0 ? -c.q() : 0.0)
         + static_cast<double>(c.proofQBonus);
}

inline void add_backup(MctsNode& n, double childValue) {
    n.visits += 1;
    n.totalValue += childValue;
    n.totalValueSq += childValue * childValue;
}

// Auto mode enables the root proofer only under real attacking tension.
// Quiet preparatory moves can still qualify via a strong attack potential.
inline bool should_auto_enable_root_proof(float maxAttack, int negSee) {
    return maxAttack >= 0.30f &&
           (negSee >= 1 || maxAttack >= 0.45f);
}

struct MctsSearchStats {
    uint64_t simulations{0};
    uint64_t tacticalNodes{0};
    uint64_t proofNodes{0};
    uint64_t nnEvaluations{0};
};

class MctsEngine {
public:
    explicit MctsEngine(std::shared_ptr<INeuralBackend> backend, NNCache* cache = nullptr);

    using InfoCallback = std::function<void(uint64_t nodes,
                                            int scoreCp,
                                            const std::vector<Move>& pv,
                                            int64_t elapsedMs,
                                            const MctsSearchStats& stats)>;

    Move search(Position& rootPos,
                const std::vector<Position>& gameHistory,
                const MctsConfig& cfg,
                std::atomic<bool>& stopFlag,
                uint64_t& outNodes,
                int& outScoreCp,
                std::vector<Move>& outPv,
                const InfoCallback& onInfo = nullptr,
                std::unique_ptr<MctsNode>* inOutRoot = nullptr,
                MctsSearchStats* outStats = nullptr);

private:
    MctsNode* select_child(MctsNode* node, const MctsConfig& cfg) const;
    float expand_root(MctsNode* root,
                      Position& rootPos,
                      const std::vector<Position>& gameHistory,
                      bool useTacticalFilter,
                      bool useTacticalPolicyBoost,
                      const AtcConfig& atcCfg,
                      float policyTemp,
                      uint64_t context,
                      const std::vector<float>& rootAttack,
                      std::vector<float>& rootProofCp,
                      const RootTactics::Config& rootProofCfg,
                      std::atomic<bool>* stopFlag,
                      uint64_t& proofNodes,
                      uint64_t& tacticalNodes,
                      bool enableExtRootTactics = true);

    std::shared_ptr<INeuralBackend> backend_;
    NNCache* cache_{nullptr};
    mutable std::mutex treeMutex_;
};

} // namespace axiom
