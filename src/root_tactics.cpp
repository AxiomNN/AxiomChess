#include "root_tactics.hpp"
#include "lc0_encoder.hpp"
#include "movegen.hpp"
#include "tactical.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <exception>
#include <future>
#include <iostream>
#include <limits>
#include <thread>
#include <vector>

namespace axiom::RootTactics {

namespace {

constexpr int INF = 30000;
using Clock = std::chrono::steady_clock;

int passed_pawn_score(const Position& pos, Color c) {
    const Color them = ~c;
    const Bitboard theirPawns = pos.pieces(them, PAWN);
    int score = 0;

    Bitboard bb = pos.pieces(c, PAWN);
    while (bb) {
        const Square s = pop_lsb(bb);
        const File f = file_of(s);
        const Rank r = rank_of(s);

        Bitboard lateral = 0;
        if (f > FILE_A) lateral |= file_bb(File(f - 1));
        lateral |= file_bb(f);
        if (f < FILE_H) lateral |= file_bb(File(f + 1));

        Bitboard ahead = 0;
        if (c == WHITE) {
            for (int rr = static_cast<int>(r) + 1; rr <= RANK_8; ++rr) ahead |= rank_bb(Rank(rr));
        } else {
            for (int rr = static_cast<int>(r) - 1; rr >= RANK_1; --rr) ahead |= rank_bb(Rank(rr));
        }

        if ((theirPawns & lateral & ahead) == 0) {
            const int advance = static_cast<int>(relative_rank(c, r));
            score += advance * advance * 4;
        }
    }
    return score;
}

int king_attack_score(const Position& pos, Color us, Color them) {
    const Square ksq = pos.king_square(them);
    Bitboard zone = attacks_bb<KING>(ksq) | square_bb(ksq);
    int score = 0;

    while (zone) {
        const Square s = pop_lsb(zone);
        const Bitboard attackers = pos.attackers_to(s) & pos.pieces(us);
        const int n = popcount(attackers);
        if (n == 0) continue;
        score += std::min(n, 3) * 22;
        if (n > 1) score += (n - 1) * 18;
    }

    const File kf = file_of(ksq);
    if ((pos.pieces(PAWN) & file_bb(kf)) == 0) score += 35;
    return score;
}

int proof_static_eval(const Position& pos) {
    const Color us = pos.side_to_move();
    const Color them = ~us;
    int score = tactical_static_eval(pos);
    score += king_attack_score(pos, us, them) - king_attack_score(pos, them, us);
    score += passed_pawn_score(pos, us) - passed_pawn_score(pos, them);
    return score;
}

int move_order_score(const Position& pos, Move m) {
    int score = 0;
    if (pos.is_capture(m)) score += 1000 + mvv_lva_score(pos, m);
    if (m.type_of() == PROMOTION) score += 800 + TacticalPieceValue[m.promotion_type()];
    if (pos.gives_check(m)) score += 600;
    return score;
}

int value_to_cp(float v) {
    const float c = std::clamp(v, -0.999f, 0.999f);
    return static_cast<int>(400.0f * std::atanh(c));
}

// Batched, history-aware NN evaluator for proof leaves.
class BatchedNnEvaluator {
public:
    explicit BatchedNnEvaluator(INeuralBackend* backend,
                                size_t maxBatch = 64,
                                std::atomic<uint64_t>* nnEvalCounter = nullptr)
        : backend_(backend), maxBatch_(maxBatch), nnEvalCounter_(nnEvalCounter) {
        worker_ = std::thread([this]() { loop(); });
    }

    ~BatchedNnEvaluator() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
        }
        cv_.notify_all();
        if (worker_.joinable()) worker_.join();
    }

    int evaluate_cp(const Position& pos, const std::vector<Position>& history) {
        if (!backend_) return proof_static_eval(pos);

        auto job = std::make_unique<Job>();
        std::vector<const Position*> histPtrs;
        const size_t begin = history.size() > 7 ? history.size() - 7 : 0;
        for (size_t i = begin; i < history.size(); ++i) histPtrs.push_back(&history[i]);
        Lc0Encoder::encode_position(pos, histPtrs, job->input,
                                    backend_->required_input_format());

        auto fut = job->promise.get_future();
        {
            std::lock_guard<std::mutex> lock(mutex_);
            jobs_.push_back(std::move(job));
        }
        cv_.notify_one();

        try {
            return fut.get();
        } catch (...) {
            return proof_static_eval(pos);
        }
    }

private:
    struct Job {
        Lc0InputTensor input;
        std::promise<int> promise;
    };

    void loop() {
        while (true) {
            std::vector<std::unique_ptr<Job>> local;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                cv_.wait(lock, [&]() { return !jobs_.empty() || stop_; });
                if (jobs_.empty() && stop_) break;

                size_t count = 0;
                while (!jobs_.empty() && count < maxBatch_) {
                    local.push_back(std::move(jobs_.front()));
                    jobs_.pop_front();
                    ++count;
                }
            }

            std::vector<Lc0InputTensor> inputs;
            inputs.reserve(local.size());
            std::vector<const Position*> dummyPtrs(local.size(), nullptr);
            for (auto& j : local) inputs.push_back(j->input);

            std::vector<NNOutput> outputs;
            std::exception_ptr err;
            try {
                backend_->evaluate_batch(inputs, dummyPtrs, outputs);
                if (outputs.size() < inputs.size()) outputs.resize(inputs.size());
                if (nnEvalCounter_) nnEvalCounter_->fetch_add(outputs.size(), std::memory_order_relaxed);
            } catch (...) {
                err = std::current_exception();
            }

            for (size_t i = 0; i < local.size(); ++i) {
                if (err) {
                    local[i]->promise.set_exception(err);
                } else {
                    local[i]->promise.set_value(value_to_cp(outputs[i].value));
                }
            }
        }
    }

    INeuralBackend* backend_{nullptr};
    size_t maxBatch_{64};
    std::atomic<uint64_t>* nnEvalCounter_{nullptr};
    std::mutex mutex_;
    std::condition_variable cv_;
    std::deque<std::unique_ptr<Job>> jobs_;
    std::thread worker_;
    bool stop_{false};
};

int alphabeta(Position& pos,
              int depth,
              int alpha,
              int beta,
              int ply,
              uint64_t& nodes,
              uint64_t nodeCap,
              Clock::time_point deadline,
              const std::atomic<bool>* stop,
              const Config& cfg,
              BatchedNnEvaluator* nnEval,
              std::vector<Position>& history,
              bool& aborted) {
    ++nodes;
    if ((stop && stop->load(std::memory_order_relaxed)) ||
        nodes >= nodeCap || Clock::now() >= deadline) {
        aborted = true;
        return proof_static_eval(pos);
    }

    if (pos.rule50_count() >= 100) return 0;

    MoveList moves;
    generate_moves(pos, moves, LEGAL);
    if (moves.size == 0) {
        return pos.checkers() ? -29000 + ply : 0;
    }

    if (depth <= 0) {
        // Resolve immediate exchanges with a full window; then use the NN value
        // of the actual proof line plus the exchange delta.
        int q = tactical_quiescence(pos, -INF, INF, 0, nodes);
        if (std::abs(q) >= 28000) return q;
        const int tacticalDelta = q - tactical_static_eval(pos);
        if (cfg.useNnEval && nnEval) return nnEval->evaluate_cp(pos, history) + tacticalDelta;
        return q + proof_static_eval(pos) - tactical_static_eval(pos);
    }

    std::sort(moves.begin(), moves.end(), [&](Move a, Move b) {
        return move_order_score(pos, a) > move_order_score(pos, b);
    });

    int best = -INF;
    for (Move m : moves) {
        if (nodes >= nodeCap || Clock::now() >= deadline ||
            (stop && stop->load(std::memory_order_relaxed))) {
            aborted = true;
            break;
        }

        const bool chk = pos.gives_check(m);
        const bool promo = m.type_of() == PROMOTION;
        const bool passedPush = type_of(pos.piece_on(m.from_sq())) == PAWN &&
                                relative_rank(pos.side_to_move(), m.to_sq()) >= RANK_6;

        int ext = 0;
        if ((chk || promo || passedPush) && ply < depth + 5) ext = 1;

        history.push_back(pos);
        StateInfo st;
        pos.do_move(m, st);
        int score = -alphabeta(pos, depth - 1 + ext, -beta, -alpha,
                               ply + 1, nodes, nodeCap, deadline, stop, cfg, nnEval, history, aborted);
        pos.undo_move(m);
        history.pop_back();

        if (aborted) break;
        if (score > best) best = score;
        if (score > alpha) alpha = score;
        if (alpha >= beta) break;
    }
    return best;
}

} // namespace

void compute_attack(const Position& pos,
                    const MoveList& legal,
                    std::vector<float>& out) {
    out.assign(static_cast<size_t>(legal.size), 0.0f);
    const Color us = pos.side_to_move();
    const Color them = ~us;
    const int baseAttack = king_attack_score(pos, us, them) - king_attack_score(pos, them, us);
    const int basePassed = passed_pawn_score(pos, us) - passed_pawn_score(pos, them);

    for (int i = 0; i < legal.size; ++i) {
        Position after = pos;
        StateInfo st;
        after.do_move(legal.moves[i], st);

        const int attack = king_attack_score(after, us, them) -
                           king_attack_score(after, them, us);
        const int passed = passed_pawn_score(after, us) - passed_pawn_score(after, them);
        int delta = (attack - baseAttack) + (passed - basePassed);

        const Move m = legal.moves[i];
        if (type_of(pos.piece_on(m.from_sq())) != PAWN) {
            Bitboard tmp = pos.pieces(us, PAWN);
            while (tmp) {
                const Square ps = pop_lsb(tmp);
                if (relative_rank(us, ps) < RANK_5) continue;
                const int df = std::abs(int(file_of(ps)) - int(file_of(m.to_sq())));
                const int dr = std::abs(int(rank_of(ps)) - int(rank_of(m.to_sq())));
                if (df <= 1 && dr <= 1) {
                    // Piece next to an advanced pawn: prepares a pawn break or
                    // reinforces the mating net (Bg5, Qh4, ...).
                    delta += 220;
                    break;
                }
            }
        }

        out[static_cast<size_t>(i)] = std::tanh(static_cast<float>(delta) / 300.0f);
    }
}

std::vector<int> select_candidates(const Position& pos,
                                   const MoveList& legal,
                                   const std::array<float, LC0_POLICY_SIZE>& policy,
                                   const std::vector<float>& attack,
                                   const Config& cfg) {
    const int n = legal.size;
    if (n <= 0 || cfg.candidates <= 0) return {};

    struct Cand { int idx; float score; int see; float prior; };
    std::vector<Cand> cands;
    cands.reserve(static_cast<size_t>(n));

    float minLogit = 1e9f;
    float maxLogit = -1e9f;
    std::vector<float> logits(static_cast<size_t>(n), -10.0f);
    const int inFmt = cfg.backend ? cfg.backend->required_input_format() : 1;
    const EncoderTransform tr = Lc0Encoder::choose_transform(pos, inFmt);
    for (int i = 0; i < n; ++i) {
        const int pi = Lc0Encoder::move_to_policy_index(legal.moves[i], pos.side_to_move(), tr);
        if (pi >= 0) logits[static_cast<size_t>(i)] = policy[static_cast<size_t>(pi)];
        minLogit = std::min(minLogit, logits[static_cast<size_t>(i)]);
        maxLogit = std::max(maxLogit, logits[static_cast<size_t>(i)]);
    }
    const float span = std::max(1e-6f, maxLogit - minLogit);

    std::vector<int> sacrificeIdx;
    std::vector<int> queenIdx;
    std::vector<int> forcedMotifIdx;
    const Square enemyKing = pos.king_square(~pos.side_to_move());

    for (int i = 0; i < n; ++i) {
        const float a = (i < static_cast<int>(attack.size())) ? attack[static_cast<size_t>(i)] : 0.0f;
        const float prior = (logits[static_cast<size_t>(i)] - minLogit) / span;
        const Move m = legal.moves[i];
        const int see = see_value(pos, m);
        const bool negSee = see < 0;
        const bool forcing = pos.gives_check(m) || pos.is_capture(m) || m.type_of() == PROMOTION;

        float sc = 0.45f * std::max(0.0f, a) + 0.35f * prior;
        if (forcing) sc += 0.10f;
        if (negSee) {
            sc += 0.25f + 0.20f * std::max(0.0f, a);
            sacrificeIdx.push_back(i);
        }

        const PieceType moved = type_of(pos.piece_on(m.from_sq()));
        const bool queenMove = moved == QUEEN;
        const bool kingAligned = queenMove && line_bb(m.to_sq(), enemyKing) != 0;
        bool pawnSupport = false;
        if (moved != PAWN) {
            Bitboard tmp = pos.pieces(pos.side_to_move(), PAWN);
            while (tmp) {
                const Square ps = pop_lsb(tmp);
                if (relative_rank(pos.side_to_move(), ps) < RANK_5) continue;
                const int df = std::abs(int(file_of(ps)) - int(file_of(m.to_sq())));
                const int dr = std::abs(int(rank_of(ps)) - int(rank_of(m.to_sq())));
                if (df <= 1 && dr <= 1) { pawnSupport = true; break; }
            }
        }
        if (kingAligned) {
            sc += 0.20f;
            queenIdx.push_back(i);
        }
        if (pawnSupport) {
            sc += 0.30f;
            if (queenMove && std::find(queenIdx.begin(), queenIdx.end(), i) == queenIdx.end()) queenIdx.push_back(i);
            forcedMotifIdx.push_back(i);
        }
        cands.push_back({ i, sc, see, prior });
    }

    std::vector<Cand> byIdx = cands;
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        return a.score > b.score;
    });
    std::sort(sacrificeIdx.begin(), sacrificeIdx.end(), [&](int a, int b) {
        const float sa = byIdx[a].prior + std::min(1.0f, std::abs(static_cast<float>(byIdx[a].see)) / 500.0f)
                       + std::max(0.0f, attack[static_cast<size_t>(a)]);
        const float sb = byIdx[b].prior + std::min(1.0f, std::abs(static_cast<float>(byIdx[b].see)) / 500.0f)
                       + std::max(0.0f, attack[static_cast<size_t>(b)]);
        return sa > sb;
    });

    std::vector<int> out;
    out.reserve(static_cast<size_t>(std::min(cfg.candidates, n)));
    std::vector<uint8_t> used(static_cast<size_t>(n), 0);

    // Combined priority queue: sacrifices with material risk and quiet
    // king-file queen moves supporting an advanced pawn are both evidence of
    // hidden attacking ideas. Rank them by attack evidence, not move type.
    struct Priority { int idx; float score; };
    std::vector<Priority> priority;
    for (int idx : sacrificeIdx) {
        const float a = std::max(0.0f, attack[static_cast<size_t>(idx)]);
        const float s = std::min(1.0f, std::abs(static_cast<float>(byIdx[idx].see)) / 500.0f);
        priority.push_back({ idx, 0.20f + 0.40f * s + a + byIdx[idx].prior });
    }
    for (int idx : forcedMotifIdx) {
        const float a = std::max(0.0f, attack[static_cast<size_t>(idx)]);
        priority.push_back({ idx, 0.90f + a + byIdx[idx].prior });
    }
    std::sort(priority.begin(), priority.end(), [](const Priority& a, const Priority& b) {
        return a.score > b.score;
    });
    const int prioritySlots = std::min<int>(cfg.candidates / 2, static_cast<int>(priority.size()));
    for (int i = 0; i < prioritySlots; ++i) {
        const int idx = priority[static_cast<size_t>(i)].idx;
        if (used[static_cast<size_t>(idx)]) continue;
        used[static_cast<size_t>(idx)] = 1;
        out.push_back(idx);
    }

    for (int i = 0; i < static_cast<int>(sacrificeIdx.size()) && static_cast<int>(out.size()) < cfg.candidates; ++i) {
        const int idx = sacrificeIdx[static_cast<size_t>(i)];
        if (used[static_cast<size_t>(idx)]) continue;
        used[static_cast<size_t>(idx)] = 1;
        out.push_back(idx);
    }

    const int queenRoom = std::max(0, std::min(cfg.candidates, n) - static_cast<int>(out.size()));
    const int queenReserve = std::min(queenRoom, std::min<int>(cfg.candidates / 3, static_cast<int>(queenIdx.size())));
    for (int i = 0; i < queenReserve; ++i) {
        const int idx = queenIdx[static_cast<size_t>(i)];
        if (used[static_cast<size_t>(idx)]) continue;
        used[static_cast<size_t>(idx)] = 1;
        out.push_back(idx);
    }

    for (const Cand& c : cands) {
        if (static_cast<int>(out.size()) >= std::min(cfg.candidates, n)) break;
        if (used[static_cast<size_t>(c.idx)]) continue;
        used[static_cast<size_t>(c.idx)] = 1;
        out.push_back(c.idx);
    }

    return out;
}

void run_proof(const Position& pos,
               const MoveList& legal,
               const std::vector<int>& candidates,
               const Config& cfg,
               std::vector<float>& proofCp,
               uint64_t& nodes,
               const std::atomic<bool>* stop) {
    proofCp.assign(static_cast<size_t>(legal.size), std::numeric_limits<float>::quiet_NaN());
    if (candidates.empty() || !cfg.enabled) return;

    const Clock::time_point deadline = Clock::now() + std::chrono::milliseconds(std::max(1, cfg.maxMs));
    const uint64_t cap = static_cast<uint64_t>(std::max(1, cfg.nodesPerCandidate));

    std::vector<int> ordered = candidates;

    if (cfg.debug) {
        for (int idx : ordered) {
            std::cout << "info string proof-selected " << legal.moves[idx].to_uci() << '\n';
        }
    }

    std::atomic<int> next{0};
    std::atomic<uint64_t> totalNodes{0};
    auto worker = [&](BatchedNnEvaluator* nnEval) {
        while (true) {
            const int slot = next.fetch_add(1, std::memory_order_relaxed);
            if (slot >= static_cast<int>(ordered.size())) break;
            if (Clock::now() >= deadline) break;
            if (stop && stop->load(std::memory_order_relaxed)) break;

            const int idx = ordered[static_cast<size_t>(slot)];
            if (idx < 0 || idx >= legal.size) continue;

            uint64_t localNodes = 0;
            Position after = pos;
            std::vector<Position> hist;
            hist.push_back(pos);
            StateInfo st;
            after.do_move(legal.moves[idx], st);

            int bestScore = 0;
            bool hasCompleted = false;
            const int maxDepth = std::max(1, cfg.depth);
            for (int d = 1; d <= maxDepth; ++d) {
                if (d > 1 && (localNodes >= cap || Clock::now() >= deadline ||
                              (stop && stop->load(std::memory_order_relaxed)))) {
                    break;
                }
                bool aborted = false;
                const int sc = -alphabeta(after, d - 1, -INF, INF, 1,
                                          localNodes, cap, deadline, stop, cfg, nnEval, hist, aborted);
                if (!aborted) {
                    bestScore = sc;
                    hasCompleted = true;
                }
                if (aborted || std::abs(bestScore) >= 28000) {
                    break;
                }
            }
            if (hasCompleted) {
                proofCp[static_cast<size_t>(idx)] = static_cast<float>(bestScore);
            }
            totalNodes.fetch_add(localNodes, std::memory_order_relaxed);
        }
    };

    if (cfg.useNnEval && cfg.backend) {
        BatchedNnEvaluator evaluator(cfg.backend, 64, cfg.nnEvalCounter);
        const int threads = std::clamp(cfg.proofThreads, 1, 8);
        std::vector<std::thread> pool;
        pool.reserve(static_cast<size_t>(threads));
        for (int t = 0; t < threads; ++t) pool.emplace_back(worker, &evaluator);
        for (auto& th : pool) th.join();
    } else {
        worker(nullptr);
    }
    nodes += totalNodes.load(std::memory_order_relaxed);
}

} // namespace axiom::RootTactics
