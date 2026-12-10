#include "search.hpp"
#include "mcts.hpp"
#include "movegen.hpp"
#include "syzygy.hpp"
#include "tactical.hpp"
#include <algorithm>
#include <cstring>
#include <filesystem>
#include <iostream>

namespace axiom {

namespace {
constexpr int INF_SCORE = 30000;
constexpr int MATE_SCORE = 29000;

constexpr int MgValue[PIECE_TYPE_NB] = { 0,  82, 337, 365, 477, 1025, 0 };
constexpr int EgValue[PIECE_TYPE_NB] = { 0,  94, 281, 297, 512,  936, 0 };
constexpr int PhaseWeight[PIECE_TYPE_NB] = { 0, 0, 1, 1, 2, 4, 0 };

constexpr int MgPawnPSQT[64] = {
      0,   0,   0,   0,   0,   0,   0,   0,
    -35,  -1, -20, -23, -15,  24,  38, -22,
    -26,  -4,  -4, -10,   3,   3,  33, -12,
    -27,  -2,  -5,  12,  17,   6,  10, -25,
    -14,  13,   6,  21,  23,  12,  17, -23,
     -6,   7,  26,  31,  65,  56,  25, -20,
     98, 134,  61,  95,  68, 126,  34, -11,
      0,   0,   0,   0,   0,   0,   0,   0
};

constexpr int EgPawnPSQT[64] = {
      0,   0,   0,   0,   0,   0,   0,   0,
     13,   8,   8,  10,  13,   0,   2,  -7,
      4,   7,  -6,   1,   0,  -5,  -1,  -8,
     13,   9,  -3,  -7,  -7,  -8,   3,  -1,
     32,  24,  13,   5,  -2,   4,  17,  17,
     94, 100,  85,  67,  56,  53,  82,  84,
    178, 173, 158, 134, 147, 132, 165, 187,
      0,   0,   0,   0,   0,   0,   0,   0
};

constexpr int MgKnightPSQT[64] = {
   -105, -21, -58, -33, -17, -28, -19, -23,
    -29, -53, -12,  -3,  -1,  18, -14, -19,
    -23,  -9,  12,  10,  19,  17,  25, -16,
    -13,   4,  16,  13,  28,  19,  21,  -8,
     -9,  17,  19,  53,  37,  69,  18,  22,
    -47,  60,  37,  65,  84, 129,  73,  44,
    -73, -41,  72,  36,  23,  62,   7, -17,
   -167, -89, -34, -49,  61, -97, -15,-107
};

constexpr int EgKnightPSQT[64] = {
    -29, -51, -23, -15, -22, -18, -50, -64,
    -42, -20, -10,  -5,  -2, -20, -23, -44,
    -23,  -3,  -1,  15,  10,  -3, -20, -22,
    -18,  -6,  16,  25,  16,  17,   4, -18,
    -17,   3,  22,  22,  22,  11,   8, -18,
    -24, -20,  10,   9,  -1,  -9, -19, -41,
    -25,  -8, -25,  -2,  -9, -25, -24, -52,
    -58, -38, -13, -28, -31, -27, -63, -99
};

constexpr int MgBishopPSQT[64] = {
    -33,  -3, -14, -21, -13, -12, -39, -21,
      4,  15,  16,   0,   7,  21,  33,   1,
      0,  15,  15,  15,  14,  27,  18,  10,
     -6,  13,  13,  26,  34,  12,  10,   4,
     -4,   5,  19,  50,  37,  37,   7,  -2,
    -16,  37,  43,  40,  35,  50,  37,  -2,
    -26,  16, -18, -13,  30,  59,  18, -47,
    -29,   4, -82, -37, -25, -42,   7,  -8
};

constexpr int EgBishopPSQT[64] = {
    -23,  -9, -23,  -5,  -9, -16,  -5, -17,
    -14, -18,  -7,  -1,   4,  -9, -15, -27,
    -12,  -3,   8,  10,  13,   3,  -7, -15,
     -6,   3,  13,  19,   7,  10,  -3,  -9,
     -3,   9,  12,   9,  14,  10,   3,  -2,
      2,  -8,   0,  -1,  -2,   6,   0,   4,
     -8,  -4,   7, -12,  -3, -13,  -4, -14,
    -14, -21, -11,  -8,  -7,  -9, -17, -24
};

constexpr int MgRookPSQT[64] = {
    -19, -13,   1,  17,  16,   7, -37, -26,
    -44, -16, -20,  -9,  -1,  11,  -6, -71,
    -45, -25, -16, -17,   3,   0,  -5, -33,
    -36, -26, -12,  -1,   9,  -7,   6, -23,
    -24, -11,   7,  26,  24,  35,  -8, -20,
     -5,  19,  26,  36,  17,  45,  61,  16,
     27,  32,  58,  62,  80,  67,  26,  44,
     32,  42,  32,  51,  63,   9,  31,  43
};

constexpr int EgRookPSQT[64] = {
     -9,   2,   3,  -1,  -5, -13,   4, -20,
     -6,  -6,   0,   2,  -9,  -9, -11,  -3,
     -4,   0,  -5,  -1,  -7, -12,  -8, -16,
      3,   5,   8,   4,  -5,  -6,  -8, -11,
      4,   3,  13,   1,   2,   1,  -1,   2,
      7,   7,   7,   5,   4,  -3,  -5,  -3,
     11,  13,  13,  11,  -3,   3,   8,   3,
     13,  10,  18,  15,  12,  12,   8,   5
};

constexpr int MgQueenPSQT[64] = {
     -1, -18,  -9,  10, -15, -25, -31, -50,
    -35,  -8,  11,   2,   8,  15,  -3,   1,
    -14,   2, -11,  -2,  -5,   2,  14,   5,
     -9, -26,  -9, -10,  -2,  -4,   3,  -3,
    -27, -27, -16, -16,  -1,  17,  -2,   1,
    -13, -17,   7,   8,  29,  56,  47,  57,
    -24, -39,  -5,   1, -16,  57,  28,  54,
    -28,   0,  29,  12,  59,  44,  43,  45
};

constexpr int EgQueenPSQT[64] = {
    -33, -28, -22, -43,  -5, -32, -20, -41,
    -22, -23, -30, -16, -16, -23, -36, -32,
    -16, -27,  15,   6,   9,  17,  10,   5,
    -18,  28,  19,  47,  31,  34,  39,  23,
      3,  22,  24,  45,  57,  40,  57,  36,
    -20,   6,   9,  49,  47,  35,  19,   9,
    -17,  20,  32,  41,  58,  25,  30,   0,
     -9,  22,  22,  27,  27,  19,  10,  20
};

constexpr int MgKingPSQT[64] = {
    -15,  36,  12, -54,   8, -28,  24,  14,
      1,   7,  -8, -64, -43, -16,   9,   8,
    -14, -14, -22, -46, -44, -30, -15, -27,
    -49,  -1, -27, -39, -46, -44, -33, -51,
    -17, -20, -12, -27, -30, -25, -14, -36,
     -9,  24,   2, -16, -20,   6,  22, -22,
     29,  -1, -20,  -7,  -8,  -4, -38, -29,
    -65,  23,  16, -15, -56, -34,   2,  13
};

constexpr int EgKingPSQT[64] = {
    -53, -34, -21, -11, -28, -14, -24, -43,
    -27, -11,   4,  13,  14,   4,  -5, -17,
    -19,  -3,  11,  21,  23,  16,  -7,  -9,
    -18,  -4,  21,  24,  27,  23,   9, -11,
     -8,  22,  24,  27,  26,  33,  26,   3,
     10,  17,  23,  15,  20,  45,  44,  13,
    -12,  17,  14,  17,  17,  38,  23,  11,
    -74, -35, -18, -18, -11,  15,   4, -17
};

constexpr int PassedBonus[8] = { 0, 8, 15, 25, 42, 70, 115, 0 };
} // namespace

MctsConfig make_mcts_config(SearchMode mode) {
    MctsConfig cfg;

    cfg.selectionPolicy = SelectionPolicy::Lc0Pure;
    cfg.cpuct = 1.745f;

    cfg.useTacticalFilter = (mode == SearchMode::HYBRID_MCTS);
    cfg.useTacticalPolicyBoost = (mode == SearchMode::MCTS_EXTENDED);
    cfg.policySoftmaxTemp = (mode == SearchMode::MCTS) ? 1.359f : 1.0f;

    return cfg;
}

Searcher::Searcher() {
    backend_ = create_neural_backend("", backendPref_, inputFormatOverride_);
}

Searcher::~Searcher() {
    stop();
}

void Searcher::set_weights_file(const std::string& path) {
    stop();
    weightsPath_ = path;
    backend_ = create_neural_backend(weightsPath_, backendPref_, inputFormatOverride_);
    ++cacheGeneration_;
    nnCache_.clear();
    cachedTree_.reset();
    hasCachedRoot_ = false;
}

void Searcher::set_search_mode(SearchMode mode) {
    if (mode_ != mode) {
        stop();
        mode_ = mode;
        ++cacheGeneration_;
        clear_cache();
    }
}

void Searcher::set_atc_config(const AtcConfig& cfg) {
    stop();
    atcCfg_ = cfg;
    ++cacheGeneration_;
    clear_cache();
}

void Searcher::set_hybrid_q_weight(float w) {
    stop();
    hybridQWeight_ = std::clamp(w, 0.0f, 0.35f);
    ++cacheGeneration_;
    clear_cache();
}

void Searcher::set_root_proof_config(const RootTactics::Config& cfg) {
    stop();
    rootProofCfg_ = cfg;
    ++cacheGeneration_;
    clear_cache();
}

void Searcher::set_root_proof_mode(RootProofMode mode) {
    stop();
    rootProofMode_ = mode;
    ++cacheGeneration_;
    clear_cache();
}

void Searcher::set_input_format(int fmt) {
    stop();
    inputFormatOverride_ = fmt;
    ++cacheGeneration_;
    backend_ = create_neural_backend(weightsPath_, backendPref_, inputFormatOverride_);
    nnCache_.clear();
    cachedTree_.reset();
    hasCachedRoot_ = false;
}

void Searcher::set_backend(const std::string& backend) {
    stop();
    backendPref_ = backend;
    backend_ = create_neural_backend(weightsPath_, backendPref_, inputFormatOverride_);
    ++cacheGeneration_;
    nnCache_.clear();
    cachedTree_.reset();
    hasCachedRoot_ = false;
}

void Searcher::set_hash_size(int mb) {
    stop();
    size_t clampMb = static_cast<size_t>(std::max(1, mb));
    nnCache_.resize(clampMb);
    ++cacheGeneration_;
    cachedTree_.reset();
    hasCachedRoot_ = false;
}

void Searcher::clear_cache() {
    stop();
    nnCache_.clear();
    cachedTree_.reset();
    hasCachedRoot_ = false;
}

void Searcher::debug_eval(const Position& pos, const std::vector<Position>& posHistory) {
    stop();
    std::vector<const Position*> histPtrs;
    histPtrs.reserve(posHistory.size());
    for (const auto& p : posHistory) histPtrs.push_back(&p);

    std::vector<Lc0InputTensor> inputs(1);
    std::vector<const Position*> ptrs(1, &pos);
    std::vector<NNOutput> outputs;
    const int inFmt = backend_->required_input_format();
    const EncoderTransform tr = Lc0Encoder::choose_transform(pos, inFmt);
    Lc0Encoder::encode_position(pos, histPtrs, inputs[0], inFmt);
    backend_->evaluate_batch(inputs, ptrs, outputs);

    MoveList legal;
    generate_moves(pos, legal, LEGAL);
    Color us = pos.side_to_move();

    std::vector<std::tuple<float, float, Move>> moves;
    moves.reserve(legal.size);
    float maxL = -1e9f;
    for (Move m : legal) {
        int idx = Lc0Encoder::move_to_policy_index(m, us, tr);
        float l = (idx >= 0) ? outputs[0].policy[idx] : -10.0f;
        if (l > maxL) maxL = l;
        moves.emplace_back(l, l, m);
    }
    float sumExp = 0.0f;
    for (auto& p : moves) {
        std::get<0>(p) = std::exp(std::get<1>(p) - maxL);
        sumExp += std::get<0>(p);
    }
    for (auto& p : moves) {
        std::get<0>(p) /= sumExp;
    }
    std::sort(moves.begin(), moves.end(), [](const auto& a, const auto& b) {
        return std::get<0>(a) > std::get<0>(b);
    });

    std::cout << "Backend: " << backend_->backend_name()
              << " | Value: " << outputs[0].value << "\nTop moves:";
    for (size_t i = 0; i < std::min<size_t>(5, moves.size()); ++i) {
        std::cout << " " << std::get<2>(moves[i]).to_uci()
                  << "(" << int(std::get<0>(moves[i]) * 100) << "%, z=" << std::get<1>(moves[i]) << ")";
    }
    std::cout << std::endl;
}

void Searcher::stop() {
    stopFlag_.store(true, std::memory_order_relaxed);
    wait_finished();
}

void Searcher::wait_finished() {
    if (worker_.joinable()) {
        worker_.join();
    }
}

void Searcher::start_thinking(const Position& pos,
                              const std::vector<StateInfo>& history,
                              const std::vector<Position>& posHistory,
                              const SearchLimits& limits) {
    stop();
    stopFlag_.store(false, std::memory_order_relaxed);
    searching_.store(true, std::memory_order_relaxed);
    worker_ = std::thread(&Searcher::search_worker, this, pos, history, posHistory, limits);
}

void Searcher::search_worker(Position pos, std::vector<StateInfo> history, std::vector<Position> posHistory, SearchLimits limits) {
    // Re-link history StateInfo pointers inside the copied Position
    if (!history.empty()) {
        for (size_t i = 1; i < history.size(); ++i) {
            history[i].previous = &history[i - 1];
        }
        history[0].previous = nullptr;
        pos.relink_state(&history.back());
    }

    startTime_ = std::chrono::steady_clock::now();
    nodes_ = 0;
    nodeLimit_ = limits.nodes;
    hasTimeLimit_ = false;
    allocatedMs_ = 0;

    Color us = pos.side_to_move();
    bool emergencyLowTime = false;
    if (!limits.infinite) {
        if (limits.movetime > 0) {
            hasTimeLimit_ = true;
            int overhead = std::min(moveOverheadMs_, limits.movetime / 2);
            allocatedMs_ = std::max(1, limits.movetime - overhead);
        } else if (limits.time[us] > 0) {
            hasTimeLimit_ = true;
            const int remMs = limits.time[us];
            const int reserveMs = moveOverheadMs_ + std::clamp(remMs / 15, 25, 150);
            const int safeTime = remMs - reserveMs;
            if (safeTime <= 15) {
                emergencyLowTime = true;
                allocatedMs_ = 1;
            } else {
                int mtg = 30;
                if (limits.movestogo > 0) {
                    mtg = limits.movestogo;
                } else if (safeTime < 1500 && limits.inc[us] == 0) {
                    mtg = 50;
                } else if (safeTime < 5000) {
                    mtg = 40;
                }
                int base = safeTime / mtg + (limits.inc[us] * 3) / 4;
                int maxAllowed = (mtg > 2) ? std::max(5, safeTime / 3) : std::max(5, safeTime - 10);
                allocatedMs_ = std::clamp(base, 5, std::min(maxAllowed, safeTime));
            }
        }
    }

    MoveList rootMoves;
    generate_moves(pos, rootMoves, LEGAL);
    Move bestMove = (rootMoves.size > 0) ? rootMoves.moves[0] : Move::none();

    if (rootMoves.size == 0) {
        std::cout << "bestmove " << bestMove.to_uci() << std::endl;
        searching_.store(false, std::memory_order_relaxed);
        return;
    }

    // Instant reply when there is only 1 legal move (mandatory recapture / forced evasion)
    if (rootMoves.size == 1 && !limits.infinite) {
        cachedTree_.reset();
        hasCachedRoot_ = false;
        std::cout << "info depth 1 score cp 0 nodes 1 nps 1000 time 1 pv " << bestMove.to_uci() << std::endl;
        std::cout << "bestmove " << bestMove.to_uci() << std::endl;
        searching_.store(false, std::memory_order_relaxed);
        return;
    }

    // Syzygy DTZ root probe (if tablebases are loaded and position fits <= TB_LARGEST).
    // On any miss or failure, probe_root() returns false and falls back safely to MCTS.
    if (!limits.infinite && Syzygy::is_available()) {
        Move tbMove = Move::none();
        int tbCp = 0;
        if (Syzygy::probe_root(pos, tbMove, tbCp) && pos.is_legal(tbMove)) {
            cachedTree_.reset();
            hasCachedRoot_ = false;
            std::cout << "info depth 1 score cp " << tbCp
                      << " nodes 1 nps 1000 time 1 tbhits 1 pv " << tbMove.to_uci() << std::endl;
            std::cout << "bestmove " << tbMove.to_uci() << std::endl;
            searching_.store(false, std::memory_order_relaxed);
            return;
        }
    }

    MctsEngine mcts(backend_, &nnCache_);
        MctsConfig cfg = make_mcts_config(mode_);
        cfg.threads = (hasTimeLimit_ && allocatedMs_ < 80) ? 1 : threads_;
        cfg.batchSize = 16;
        if (hasTimeLimit_ && allocatedMs_ < 30) cfg.batchSize = 2;
        else if (hasTimeLimit_ && allocatedMs_ < 80) cfg.batchSize = 4;
        else if (hasTimeLimit_ && allocatedMs_ < 200) cfg.batchSize = 8;
        else cfg.batchSize = 16;
        cfg.atc = atcCfg_;
        cfg.cacheGeneration = cacheGeneration_;
        cfg.rootProof = rootProofCfg_;
        cfg.rootProof.backend = backend_.get();
        // The root sacrificial proofer targets hybrid_mcts. Pure modes keep
        // their existing NN-only behavior for clean A/B comparisons.
        if (mode_ != SearchMode::HYBRID_MCTS || rootProofMode_ == RootProofMode::Off) {
            cfg.rootProof.enabled = false;
            cfg.rootProofAuto = false;
        } else {
            cfg.rootProofAuto = (rootProofMode_ == RootProofMode::Auto);
            cfg.rootProof.enabled = true;
            if (cfg.rootProofAuto) {
                cfg.rootProof.candidates = std::min(cfg.rootProof.candidates, 16);
                cfg.rootProof.depth = std::min(cfg.rootProof.depth, 8);
                if (hasTimeLimit_) {
                    cfg.rootProof.maxMs = std::min(cfg.rootProof.maxMs,
                                                   std::max(10, allocatedMs_ / 20));
                    if (allocatedMs_ < 100) {
                        cfg.rootProof.enabled = false;
                        cfg.rootProofAuto = false;
                    }
                }
            } else if (hasTimeLimit_) {
                cfg.rootProof.maxMs = std::min(cfg.rootProof.maxMs,
                                               std::max(10, allocatedMs_ / 10));
                if (allocatedMs_ < 100) cfg.rootProof.enabled = false;
            }
        }
        cfg.hybridQWeight = (mode_ == SearchMode::HYBRID_MCTS) ? hybridQWeight_ : 0.0f;
        cfg.nodeLimit = limits.nodes;
        if (emergencyLowTime && cfg.nodeLimit == 0) {
            cfg.nodeLimit = 1;
        } else if (limits.depth > 0 && cfg.nodeLimit == 0 && !hasTimeLimit_ && !limits.infinite) {
            cfg.nodeLimit = static_cast<uint64_t>(limits.depth) * 100ULL;
        } else if (cfg.nodeLimit == 0 && !hasTimeLimit_ && !limits.infinite) {
            cfg.nodeLimit = 400;
        }
        cfg.hasTimeLimit = hasTimeLimit_;
        cfg.timeLimitMs = allocatedMs_;
        cfg.enableEarlyStop = (hasTimeLimit_ && limits.nodes == 0 && limits.movetime == 0 && !limits.infinite);

        auto printInfo = [](uint64_t n,
                            int cp,
                            const std::vector<Move>& pvLine,
                            int64_t elapsedMs,
                            const axiom::MctsSearchStats& st) {
            uint64_t nps = (n * 1000ULL) / static_cast<uint64_t>(std::max<int64_t>(1, elapsedMs));
            std::cout << "info depth " << std::max<size_t>(1, pvLine.size())
                      << " score cp " << cp
                      << " nodes " << n
                      << " nps " << nps
                      << " time " << elapsedMs
                      << " pv";
            for (Move m : pvLine) {
                std::cout << ' ' << m.to_uci();
            }
            std::cout << std::endl;

            std::cout << "info string stats"
                      << " sim=" << st.simulations
                      << " qnodes=" << st.tacticalNodes
                      << " proof=" << st.proofNodes
                      << " nn=" << st.nnEvaluations
                      << std::endl;
        };

        // Tree Reuse: check if target position matches cached root (0, 1, or 2 plies deep).
        // Skip tree reuse when RootProof is active so each root gets fresh tactical
        // proof priors without inheriting stale shallow-leaf Q biases.
        std::unique_ptr<MctsNode> reusedRoot;
        if (!cfg.rootProof.enabled && treeReuse_ && hasCachedRoot_ && cachedTree_ && cachedTree_->expanded &&
            !cachedTree_->isTerminal && !cachedTree_->children.empty()) {
            Key targetKey = pos.key();
            if (cachedRootPos_.key() == targetKey) {
                reusedRoot = std::move(cachedTree_);
            } else {
                Position p1 = cachedRootPos_;
                StateInfo st1;
                for (auto& c1 : cachedTree_->children) {
                    if (!c1->expanded) continue;
                    p1.do_move(c1->move, st1);
                    if (p1.key() == targetKey && !c1->isTerminal && !c1->children.empty() &&
                        c1->visits >= 256) {
                        reusedRoot = std::move(c1);
                        break;
                    }
                    Position p2 = p1;
                    StateInfo st2;
                    for (auto& c2 : c1->children) {
                        if (!c2->expanded || c2->isTerminal || c2->children.empty()) continue;
                        p2.do_move(c2->move, st2);
                        if (p2.key() == targetKey && c2->visits >= 256) {
                            reusedRoot = std::move(c2);
                            break;
                        }
                        p2.undo_move(c2->move);
                    }
                    p1.undo_move(c1->move);
                    if (reusedRoot) break;
                }
            }
        }
        cachedTree_.reset();
        hasCachedRoot_ = false;

        uint64_t mctsNodes = 0;
        int scoreCp = 0;
        std::vector<Move> pv;
        axiom::MctsSearchStats mctsStats;
        bestMove = mcts.search(pos, posHistory, cfg, stopFlag_, mctsNodes, scoreCp, pv,
                               printInfo, &reusedRoot, &mctsStats);
        if (!pos.is_legal(bestMove)) {
            std::cout << "info string WARNING invalid move from search (" << bestMove.to_uci()
                      << "), falling back to legal root move" << std::endl;
            bestMove = rootMoves.moves[0];
        }

        if (reusedRoot && reusedRoot->expanded && !reusedRoot->children.empty()) {
            cachedRootPos_ = pos;
            cachedRootState_ = *pos.state_ptr();
            cachedRootState_.previous = nullptr;
            cachedRootPos_.relink_state(&cachedRootState_);
            cachedTree_ = std::move(reusedRoot);
            hasCachedRoot_ = true;
        }

        auto elapsed = std::max<int64_t>(1, std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - startTime_).count());
        printInfo(mctsNodes, scoreCp, pv, elapsed, mctsStats);

    std::cout << "bestmove " << bestMove.to_uci() << std::endl;
    searching_.store(false, std::memory_order_relaxed);
}

} // namespace axiom
