#pragma once

#include "mcts.hpp"
#include "neural_backend.hpp"
#include "nn_cache.hpp"
#include "position.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace axiom {

enum class SearchMode {
    HYBRID_MCTS,
    MCTS,
    MCTS_EXTENDED
};

enum class RootProofMode {
    Auto,
    On,
    Off
};

MctsConfig make_mcts_config(SearchMode mode);

struct SearchLimits {
    int time[COLOR_NB]{0, 0};
    int inc[COLOR_NB]{0, 0};
    int movestogo{0};
    int movetime{0};
    int depth{0};
    uint64_t nodes{0};
    bool infinite{false};
};

class Searcher {
public:
    Searcher();
    ~Searcher();

    void set_weights_file(const std::string& path);
    void set_backend(const std::string& backend);
    void set_input_format(int fmt);
    void set_search_mode(SearchMode mode);
    void set_atc_config(const AtcConfig& cfg);
    void set_hybrid_q_weight(float w);
    void set_root_proof_config(const RootTactics::Config& cfg);
    void set_root_proof_mode(RootProofMode mode);
    void set_tree_reuse(bool enabled) { treeReuse_ = enabled; }
    void set_move_overhead(int ms) { moveOverheadMs_ = std::clamp(ms, 0, 1000); }
    void set_threads(int threads) { threads_ = std::max(1, threads); }
    void set_hash_size(int mb);
    void clear_cache();

    void start_thinking(const Position& pos,
                        const std::vector<StateInfo>& history,
                        const std::vector<Position>& posHistory,
                        const SearchLimits& limits);
    void debug_eval(const Position& pos, const std::vector<Position>& posHistory);
    void stop();
    void wait_finished();

private:
    void search_worker(Position pos, std::vector<StateInfo> history, std::vector<Position> posHistory, SearchLimits limits);

    std::thread worker_;
    std::atomic<bool> stopFlag_{false};
    std::atomic<bool> searching_{false};

    std::shared_ptr<INeuralBackend> backend_;
    NNCache nnCache_{16};
    std::unique_ptr<MctsNode> cachedTree_;
    Position cachedRootPos_;
    StateInfo cachedRootState_{};
    bool hasCachedRoot_{false};
    SearchMode mode_{SearchMode::HYBRID_MCTS};
    AtcConfig atcCfg_{};
    float hybridQWeight_{0.35f};
    RootTactics::Config rootProofCfg_{};
    RootProofMode rootProofMode_{RootProofMode::Auto};
    std::string weightsPath_;
    std::string backendPref_{"cuda"};
    int inputFormatOverride_{0}; // 0 = auto
    int threads_{4};
    int moveOverheadMs_{50};
    bool treeReuse_{true};
    uint64_t cacheGeneration_{0};

    std::chrono::steady_clock::time_point startTime_;
    int allocatedMs_{0};
    uint64_t nodes_{0};
    uint64_t nodeLimit_{0};
    bool hasTimeLimit_{false};
};

} // namespace axiom
