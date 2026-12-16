#include "mcts.hpp"
#include "movegen.hpp"
#include "syzygy.hpp"
#include "tactical.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <exception>
#include <future>
#include <limits>
#include <iostream>
#include <thread>

namespace axiom {

namespace {

// splitmix64 finalizer: deterministic, cheap, avalanche-good.
uint64_t mix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

uint64_t fbits(float f) {
    return std::bit_cast<uint32_t>(f);
}

// Full identity of one NN evaluation. Zobrist board key alone is insufficient:
// LC0 input includes 8 history positions, repetition flags and rule50 plane.
uint64_t make_eval_context(uint64_t generation,
                           bool useTacticalFilter,
                           bool useTacticalPolicyBoost,
                           float policyTemp,
                           const AtcConfig& atc,
                           const Position& pos,
                           const std::vector<const Position*>& history,
                           int inputFormat,
                           EncoderTransform transform) {
    uint64_t h = mix64(generation);
    h = mix64(h ^ (useTacticalFilter ? 0x1ULL : 0ULL) ^ (useTacticalPolicyBoost ? 0x2ULL : 0ULL));
    h = mix64(h ^ fbits(policyTemp));
    h = mix64(h ^ static_cast<uint64_t>(pos.rule50_count()));
    h = mix64(h ^ static_cast<uint64_t>(inputFormat));
    h = mix64(h ^ static_cast<uint64_t>(transform.bits));

    uint8_t repMask = 0;
    const size_t n = std::min<size_t>(7, history.size());
    const size_t begin = history.size() - n;  // encoder also uses the LAST 7 positions
    for (size_t i = 0; i < n; ++i) {
        const Key k = history[begin + i]->key();
        h = mix64(h ^ k ^ (static_cast<uint64_t>(i) << 56));
        if (k == pos.key()) repMask |= static_cast<uint8_t>(1u << i);
    }
    h = mix64(h ^ repMask);

    // Include ATC parameters too; generation already flushes on change, but
    // this makes accidental reuse impossible even if a caller forgets.
    h = mix64(h ^ fbits(atc.alphaPolicy));
    h = mix64(h ^ fbits(atc.betaCp));
    h = mix64(h ^ fbits(atc.tauSigCp));
    h = mix64(h ^ fbits(atc.clipLogit));
    h = mix64(h ^ fbits(atc.heatScaleCp));
    h = mix64(h ^ fbits(atc.kappaMax));
    h = mix64(h ^ fbits(atc.tauOrCp));
    h = mix64(h ^ static_cast<uint64_t>(atc.maxReplies));
    return h;
}

// Preserve mate distance instead of saturating everything to +/-1 via tanh.
float cp_to_value(float cp) {
    const float a = std::abs(cp);
    if (a >= 28000.0f) {
        // Mate score is 29000 - ply. Convert ply distance into a value in
        // [0.5, 1.0] so shorter mates are strictly preferred in MCTS Q.
        const float plyFromMate = std::clamp(29000.0f - a, 0.0f, 1000.0f);
        const float v = 1.0f - plyFromMate / 1000.0f;
        return std::copysign(v, cp);
    }
    return std::tanh(cp / 400.0f);
}

bool is_repetition_draw(const Position& pos,
                        const std::vector<Position>& gameHistory,
                        const std::vector<Position>& pathPositions) {
    Key k = pos.key();
    int r50 = pos.rule50_count();
    if (r50 < 4) return false;

    // 2-fold repetition within the search path itself is treated as a draw
    int pathBack = std::min<int>(r50, static_cast<int>(pathPositions.size()));
    for (int i = 1; i <= pathBack; ++i) {
        if (pathPositions[pathPositions.size() - i].key() == k) {
            return true;
        }
    }

    // Any prior occurrence in game history within rule50 window is a 2-fold search repetition draw
    int rem = r50 - pathBack;
    int histBack = std::min<int>(rem, static_cast<int>(gameHistory.size()));
    for (int i = 1; i <= histBack; ++i) {
        if (gameHistory[gameHistory.size() - i].key() == k) {
            return true;
        }
    }
    return false;
}

int value_to_cp(double q) {
    double clamped = std::clamp(q, -0.9999, 0.9999);
    return static_cast<int>(400.0 * std::atanh(clamped));
}

namespace {

// Evaluates position after opponent reply r (from root mover's perspective),
// resolving SEE/recaptures and check evasions.
float eval_after_opponent_reply(Position& p1, Move r, float standPat) {
    bool rChk = p1.gives_check(r);
    bool rCap = p1.is_capture(r);
    if (rCap && r.type_of() != PROMOTION && !rChk) {
        return standPat - static_cast<float>(see_value(p1, r));
    }

    StateInfo st2;
    p1.do_move(r, st2);

    if (p1.checkers() != 0) {
        MoveList evasions;
        generate_moves(p1, evasions, LEGAL);
        if (evasions.size == 0) {
            p1.undo_move(r);
            return -29000.0f;
        }
        float baseAfterR = static_cast<float>(tactical_static_eval(p1));
        float bestEvasionCp = -1e9f;
        int quietTested = 0;
        for (int e = 0; e < evasions.size; ++e) {
            Move ev = evasions.moves[e];
            if (p1.is_capture(ev)) {
                float sc = baseAfterR + static_cast<float>(see_value(p1, ev));
                if (sc > bestEvasionCp) bestEvasionCp = sc;
            } else if (quietTested < 2) {
                ++quietTested;
                StateInfo st3;
                p1.do_move(ev, st3);
                float sc = -static_cast<float>(tactical_static_eval(p1));
                p1.undo_move(ev);
                if (sc > bestEvasionCp) bestEvasionCp = sc;
            }
        }
        p1.undo_move(r);
        return bestEvasionCp;
    }

    float cp = static_cast<float>(tactical_static_eval(p1));
    if (r.type_of() == PROMOTION) {
        // Resolve immediate recapture on the promoted square if any
        MoveList recaps;
        generate_moves(p1, recaps, CAPTURES);
        int bestRecap = 0;
        for (int c = 0; c < recaps.size; ++c) {
            Move cm = recaps.moves[c];
            if (cm.to_sq() == r.to_sq() && p1.is_legal(cm)) {
                bestRecap = std::max(bestRecap, see_value(p1, cm));
            }
        }
        cp += static_cast<float>(bestRecap);
    }

    p1.undo_move(r);
    return cp;
}

// Adversarial Tactic Calculus (ATC):
// Evaluates each candidate move m against the opponent's strongest forced/tactical
// replies (depth 1, top-K), computes signed log-odds tactical evidence gated by
// tactical heat rho(s), applies a bounded correction to policy logits before softmax,
// and optionally blends leaf value with a confidence-gated tactical certificate.
void apply_atc(const Position& pos,
               const MoveList& legal,
               std::vector<float>& logits,
               float& value,
               const AtcConfig& atcCfg) {
    if (legal.size <= 0) return;

    const int n = legal.size;
    const int baseEval = tactical_static_eval(pos);
    std::vector<float> qCert(n, static_cast<float>(baseEval));
    std::vector<float> relCp(n, 0.0f);
    std::vector<float> replyConf(n, 0.0f);
    std::vector<uint8_t> isMate(n, 0);
    std::vector<uint8_t> isStalemate(n, 0);

    float maxNnLogit = -1e9f;
    for (int i = 0; i < n; ++i) {
        if (logits[i] > maxNnLogit) maxNnLogit = logits[i];
    }

    for (int i = 0; i < n; ++i) {
        Move m = legal.moves[i];
        if (type_of(pos.piece_on(m.to_sq())) == KING) {
            isMate[i] = 1;
            qCert[i] = 29000.0f;
            relCp[i] = 29000.0f;
            replyConf[i] = 1.0f;
            continue;
        }

        const bool isForcing = pos.is_capture(m) || pos.gives_check(m) || m.type_of() == PROMOTION;
        if (!isForcing && logits[i] < maxNnLogit - 4.0f) {
            continue;
        }

        Position p1 = pos;
        StateInfo st1;
        p1.do_move(m, st1);

        MoveList oppAll;
        generate_moves(p1, oppAll, LEGAL);
        if (oppAll.size == 0) {
            if (p1.checkers() != 0) {
                isMate[i] = 1;
                qCert[i] = 29000.0f;
                relCp[i] = 29000.0f;
            } else {
                // Stalemate: 0 cp vs current baseEval
                isStalemate[i] = 1;
                qCert[i] = 0.0f;
                relCp[i] = -static_cast<float>(baseEval);
            }
            replyConf[i] = 1.0f;
            continue;
        }

        const float standPat = -static_cast<float>(tactical_static_eval(p1));
        if (oppAll.size == 1) {
            float cpAfterR = eval_after_opponent_reply(p1, oppAll.moves[0], standPat);
            qCert[i] = cpAfterR;
            relCp[i] = cpAfterR - static_cast<float>(baseEval);
            replyConf[i] = 1.0f;
            continue;
        }

        // Collect opponent's forcing/tactical replies. Captures/promotions are
        // SEE-resolvable and are ALL evaluated: this makes the certificate a
        // real min over the refutations that admit an exact exchange result.
        // Pure checks remain order-bounded by Atc_MaxReplies to cap CPU cost.
        struct ScoredReply {
            Move move;
            int score;
            bool seeResolvable;
        };
        std::vector<ScoredReply> tac;
        tac.reserve(static_cast<size_t>(oppAll.size));
        for (int j = 0; j < oppAll.size; ++j) {
            Move r = oppAll.moves[j];
            bool rChk = p1.gives_check(r);
            bool rCap = p1.is_capture(r) || r.type_of() == PROMOTION;
            if (rChk || rCap || is_tempo_gain(p1, r)) {
                int sc = 0;
                bool seResolve = rCap;
                if (rChk && rCap) sc = 100000 + mvv_lva_score(p1, r);
                else if (rCap)    sc = 50000 + mvv_lva_score(p1, r);
                else if (rChk)    sc = 30000;
                else              sc = 10000;
                tac.push_back({ r, sc, seResolve });
            }
        }

        if (tac.empty()) {
            qCert[i] = standPat;
            relCp[i] = standPat - static_cast<float>(baseEval);
            continue;
        }

        // Move ordering only: it changes evaluation order, not the set of
        // SEE-resolvable replies considered.
        std::sort(tac.begin(), tac.end(), [](const ScoredReply& a, const ScoredReply& b) {
            return a.score > b.score;
        });

        std::vector<float> replyEvals;
        replyEvals.reserve(tac.size() + 1);
        float worstCp = 1e9f;
        if (tac.size() < static_cast<size_t>(oppAll.size)) {
            // Opponent also has quiet moves: stand-pat is a legal refusal.
            replyEvals.push_back(standPat);
            worstCp = standPat;
        }

        const int maxChecks = std::max(1, atcCfg.maxReplies);
        int checksEvaluated = 0;
        for (const ScoredReply& reply : tac) {
            if (!reply.seeResolvable && checksEvaluated >= maxChecks) continue;
            if (!reply.seeResolvable) ++checksEvaluated;

            const float cpAfterR = eval_after_opponent_reply(p1, reply.move, standPat);
            replyEvals.push_back(cpAfterR);
            if (cpAfterR < worstCp) worstCp = cpAfterR;
        }

        qCert[i] = worstCp;
        relCp[i] = worstCp - static_cast<float>(baseEval);

        // Forced-reply confidence: 1 - H(pi_replies) / log(numReplyEvals)
        if (replyEvals.size() <= 1) {
            replyConf[i] = 1.0f;
        } else {
            float tauO = std::max(20.0f, atcCfg.tauOrCp);
            std::vector<float> wBuf(replyEvals.size());
            float sumW = 0.0f;
            for (size_t rIdx = 0; rIdx < replyEvals.size(); ++rIdx) {
                wBuf[rIdx] = std::exp(std::clamp((worstCp - replyEvals[rIdx]) / tauO, -30.0f, 0.0f));
                sumW += wBuf[rIdx];
            }
            float entropy = 0.0f;
            if (sumW > 0.0f) {
                for (float w : wBuf) {
                    float pi = w / sumW;
                    if (pi > 1e-7f) entropy -= pi * std::log(pi);
                }
            }
            float maxEnt = std::log(static_cast<float>(replyEvals.size()));
            replyConf[i] = (maxEnt > 0.0f) ? std::clamp(1.0f - entropy / maxEnt, 0.0f, 1.0f) : 1.0f;
        }
    }

    // Tactical heat gate rho(s) in [0, 1], ignoring low-prior NN outlier blunders
    float maxAbsRel = 0.0f;
    float qBestCp = -1e9f;
    int bestIdx = 0;
    bool anyMate = false;
    for (int i = 0; i < n; ++i) {
        if (isMate[i]) anyMate = true;
        if (qCert[i] > qBestCp) {
            qBestCp = qCert[i];
            bestIdx = i;
        }
        if (!isMate[i] && (relCp[i] > 0.0f || logits[i] >= maxNnLogit - 3.0f)) {
            maxAbsRel = std::max(maxAbsRel, std::abs(relCp[i]));
        }
    }
    float rho = (atcCfg.heatScaleCp > 0.0f)
        ? std::clamp(maxAbsRel / atcCfg.heatScaleCp, 0.0f, 1.0f)
        : 1.0f;

    for (int i = 0; i < n; ++i) {
        if (isMate[i]) {
            logits[i] += 8.00f;
            continue;
        }
        if (isStalemate[i] && baseEval > 100) {
            logits[i] -= 4.00f;
            continue;
        }
        if (rho <= 0.0f || atcCfg.alphaPolicy <= 0.0f || atcCfg.clipLogit <= 0.0f) {
            continue;
        }
        if (relCp[i] < 0.0f && replyConf[i] < 0.30f) {
            // Do not penalize positional sacrifices unless there is a clear tactical refutation
            continue;
        }
        float x = (relCp[i] - atcCfg.betaCp) / std::max(1.0f, atcCfg.tauSigCp);
        float pTac = 1.0f / (1.0f + std::exp(-std::clamp(x, -20.0f, 20.0f)));
        pTac = std::clamp(pTac, 1e-4f, 1.0f - 1e-4f);
        float logOdds = std::log(pTac / (1.0f - pTac));
        float delta = std::clamp(atcCfg.alphaPolicy * rho * logOdds, -atcCfg.clipLogit, atcCfg.clipLogit);
        logits[i] += delta;
    }

    if (anyMate) {
        value = std::max(value, 0.99f);
    } else if (atcCfg.kappaMax > 0.0f && rho > 0.0f) {
        float confidence = replyConf[bestIdx];
        float kappa = std::clamp(atcCfg.kappaMax * rho * confidence, 0.0f, 0.35f);
        float vCert = cp_to_value(qBestCp);
        value = (1.0f - kappa) * value + kappa * vCert;
    }
}

// Multi-ply tactical verification at root for MCTS_EXTENDED (captures, checks,
// promotions, tempo gains, and top NN policy moves) using tactical_quiescence.
void compute_extended_root_tactics(const Position& rootPos,
                                   const MoveList& legal,
                                   const std::array<float, LC0_POLICY_SIZE>& policy,
                                   const AtcConfig& atcCfg,
                                   std::vector<float>& outLogitDelta,
                                   std::vector<float>& outQBonus,
                                   uint64_t& tacticalNodes,
                                   std::atomic<bool>* stopFlag,
                                   int inputFormat = 1) {
    const int n = legal.size;
    outLogitDelta.assign(static_cast<size_t>(n), 0.0f);
    outQBonus.assign(static_cast<size_t>(n), 0.0f);
    if (n <= 1) return;

    constexpr uint64_t kMaxRootTacNodes = 2500;
    const uint64_t nodeBudgetEnd = tacticalNodes + kMaxRootTacNodes;

    Position pBase = rootPos;
    const int baseQ = tactical_quiescence(pBase, -30000, 30000, 0, tacticalNodes, nodeBudgetEnd);

    const Color us = rootPos.side_to_move();
    const EncoderTransform tr = Lc0Encoder::choose_transform(rootPos, inputFormat);
    std::vector<std::pair<float, int>> byPolicy;
    byPolicy.reserve(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        const int pi = Lc0Encoder::move_to_policy_index(legal.moves[i], us, tr);
        const float l = (pi >= 0) ? policy[static_cast<size_t>(pi)] : -10.0f;
        byPolicy.emplace_back(l, i);
    }
    std::sort(byPolicy.begin(), byPolicy.end(), [](const auto& a, const auto& b) {
        return a.first > b.first;
    });

    std::vector<uint8_t> isCand(static_cast<size_t>(n), 0);
    for (int k = 0; k < std::min(8, n); ++k) {
        isCand[static_cast<size_t>(byPolicy[static_cast<size_t>(k)].second)] = 1;
    }
    for (int i = 0; i < n; ++i) {
        Move m = legal.moves[i];
        if (rootPos.is_capture(m) || rootPos.gives_check(m) ||
            m.type_of() == PROMOTION || is_tempo_gain(rootPos, m)) {
            isCand[static_cast<size_t>(i)] = 1;
        }
    }

    const uint64_t remBudget = (tacticalNodes < nodeBudgetEnd) ? (nodeBudgetEnd - tacticalNodes) : 0;
    if (remBudget == 0) return;

    for (int k = 0; k < n; ++k) {
        const int i = byPolicy[static_cast<size_t>(k)].second;
        if (!isCand[static_cast<size_t>(i)]) continue;
        if (stopFlag && stopFlag->load(std::memory_order_relaxed)) break;
        if (tacticalNodes >= nodeBudgetEnd) break;

        Move m = legal.moves[i];
        Position p1 = rootPos;
        StateInfo st1;
        p1.do_move(m, st1);

        MoveList oppAll;
        generate_moves(p1, oppAll, LEGAL);
        int score = 0;
        if (oppAll.size == 0) {
            score = (p1.checkers() != 0) ? 29000 : 0;
        } else {
            score = -tactical_quiescence(p1, -30000, 30000, 1, tacticalNodes, nodeBudgetEnd);
        }

        const int rel = score - baseQ;
        const float maxLogit = std::max(0.0f, atcCfg.clipLogit);
        if (score >= 28000) {
            outLogitDelta[static_cast<size_t>(i)] = 8.0f;
            outQBonus[static_cast<size_t>(i)] = 0.85f;
        } else if (score <= -28000) {
            outLogitDelta[static_cast<size_t>(i)] = -6.0f;
            outQBonus[static_cast<size_t>(i)] = -0.75f;
        } else if (oppAll.size == 0 && baseQ > 100) {
            // Avoid stalemate when winning
            outLogitDelta[static_cast<size_t>(i)] = -4.0f;
            outQBonus[static_cast<size_t>(i)] = -0.50f;
        } else if (rel >= 150 && maxLogit > 0.0f) {
            outLogitDelta[static_cast<size_t>(i)] = std::clamp(static_cast<float>(rel) / 300.0f, 0.0f, maxLogit);
            outQBonus[static_cast<size_t>(i)] = std::clamp(static_cast<float>(rel) / 2000.0f, 0.0f, 0.15f);
        } else if (rel <= -150 && maxLogit > 0.0f) {
            outLogitDelta[static_cast<size_t>(i)] = -std::clamp(static_cast<float>(-rel) / 300.0f, 0.0f, maxLogit);
            outQBonus[static_cast<size_t>(i)] = -std::clamp(static_cast<float>(-rel) / 2000.0f, 0.0f, 0.15f);
        }
    }
}

} // namespace

float compute_priors_from_policy(const Position& pos,
                                 const MoveList& legal,
                                 const std::array<float, LC0_POLICY_SIZE>& policy,
                                 float value,
                                 bool useTacticalFilter,
                                 bool useTacticalPolicyBoost,
                                 const AtcConfig& atcCfg,
                                 float policyTemp,
                                 std::vector<float>& outPriors,
                                 const std::vector<float>* rootAttack = nullptr,
                                 const std::vector<float>* rootProofCp = nullptr,
                                 const RootTactics::Config* rootProofCfg = nullptr,
                                 const std::vector<float>* extLogitDelta = nullptr,
                                 int inputFormat = 1) {
    outPriors.resize(legal.size);
    Color us = pos.side_to_move();
    const EncoderTransform tr = Lc0Encoder::choose_transform(pos, inputFormat);

    for (int i = 0; i < legal.size; ++i) {
        Move m = legal.moves[i];
        int pIdx = Lc0Encoder::move_to_policy_index(m, us, tr);
        float l = (pIdx >= 0) ? policy[pIdx] : -10.0f;
        if (!useTacticalPolicyBoost && useTacticalFilter) {
            if (pos.gives_check(m)) l += 0.35f;
            if (pos.is_capture(m) || m.type_of() == PROMOTION) {
                const int sv = see_value(pos, m);
                l += std::clamp(static_cast<float>(sv) / 400.0f, -0.35f, 0.80f);
            }
        }
        outPriors[i] = l;
    }

    if (useTacticalPolicyBoost) {
        apply_atc(pos, legal, outPriors, value, atcCfg);
    }

    if (extLogitDelta && static_cast<int>(extLogitDelta->size()) == legal.size) {
        for (int i = 0; i < legal.size; ++i) {
            outPriors[i] += (*extLogitDelta)[static_cast<size_t>(i)];
        }
    }

    if (rootAttack && rootProofCfg) {
        float baseMax = -1e9f;
        for (int i = 0; i < legal.size; ++i) baseMax = std::max(baseMax, outPriors[i]);

        float refProofCp = 0.0f;
        if (rootProofCp) {
            std::vector<float> finiteVals;
            finiteVals.reserve(rootProofCp->size());
            for (float v : *rootProofCp) {
                if (std::isfinite(v)) finiteVals.push_back(v);
            }
            if (!finiteVals.empty()) {
                std::nth_element(finiteVals.begin(), finiteVals.begin() + finiteVals.size() / 2, finiteVals.end());
                refProofCp = finiteVals[finiteVals.size() / 2];
            }
        }

        for (int i = 0; i < legal.size; ++i) {
            float l = outPriors[i];
            float delta = 0.0f;
            if (i < static_cast<int>(rootAttack->size())) {
                delta += rootProofCfg->attackPrior *
                         std::max(0.0f, (*rootAttack)[static_cast<size_t>(i)]);
            }
            const bool hasProof = rootProofCp && i < static_cast<int>(rootProofCp->size()) &&
                                  std::isfinite((*rootProofCp)[static_cast<size_t>(i)]);
            if (hasProof) {
                const float relProof = (*rootProofCp)[static_cast<size_t>(i)] - refProofCp;
                delta += rootProofCfg->proofWeight *
                         std::tanh(relProof / 400.0f);
            }
            l += std::clamp(delta, -2.0f, 2.0f);

            if (hasProof && (*rootProofCp)[static_cast<size_t>(i)] > 250.0f &&
                rootProofCfg->proofFloor > 0.0f) {
                const float strength = std::tanh((*rootProofCp)[static_cast<size_t>(i)] / 1000.0f);
                const float floor = baseMax - rootProofCfg->proofFloor * strength;
                l = std::max(l, floor);
            }
            outPriors[i] = l;
        }
    }

    if (policyTemp > 0.0f && policyTemp != 1.0f) {
        const float invTemp = 1.0f / policyTemp;
        for (int i = 0; i < legal.size; ++i) {
            outPriors[i] *= invTemp;
        }
    }

    float maxLogit = -1e9f;
    for (int i = 0; i < legal.size; ++i) {
        if (outPriors[i] > maxLogit) maxLogit = outPriors[i];
    }

    float sumExp = 0.0f;
    for (int i = 0; i < legal.size; ++i) {
        outPriors[i] = std::exp(outPriors[i] - maxLogit);
        sumExp += outPriors[i];
    }

    for (int i = 0; i < legal.size; ++i) {
        outPriors[i] = (sumExp > 0.0f) ? (outPriors[i] / sumExp) : (1.0f / static_cast<float>(legal.size));
    }
    return value;
}

void apply_root_proof_child_bonus(MctsNode* child,
                                  int idx,
                                  const std::vector<float>* rootProofCp,
                                  const RootTactics::Config* rootProofCfg) {
    if (!rootProofCp || !rootProofCfg || idx < 0 ||
        idx >= static_cast<int>(rootProofCp->size())) {
        return;
    }
    const float pcp = (*rootProofCp)[static_cast<size_t>(idx)];
    if (!std::isfinite(pcp)) return;

    if (pcp >= 28000.0f) {
        const int pv = std::max(0, rootProofCfg->proofPseudoVisits);
        for (int k = 0; k < pv; ++k) {
            add_backup(*child, -1.0);
        }
        const float plyDist = std::clamp(29000.0f - pcp, 0.0f, 1000.0f);
        child->proofQBonus = std::max(1.0f, rootProofCfg->proofQBonus) - plyDist * 0.0001f;
    } else if (pcp <= -28000.0f) {
        const float plyDist = std::clamp(29000.0f + pcp, 0.0f, 1000.0f);
        child->proofQBonus = -std::max(1.0f, rootProofCfg->proofQBonus) + plyDist * 0.0001f;
    } else if (pcp > 250.0f && rootProofCfg->proofPseudoVisits > 0) {
        const int pv = std::min(rootProofCfg->proofPseudoVisits, 2);
        const double rootQ = std::tanh(pcp / 400.0);
        for (int k = 0; k < pv; ++k) {
            add_backup(*child, -rootQ);
        }
        // Keep non-mate bonus within Q scale so MCTS can still refute false positives.
        const float rawBonus = 0.0015f * rootProofCfg->proofQBonus * static_cast<float>(rootQ);
        child->proofQBonus = std::clamp(rawBonus, -0.15f, 0.15f);
    }
}

void install_children_from_priors(MctsNode* node,
                                  const Position& pos,
                                  const MoveList& legal,
                                  const std::vector<float>& priors,
                                  NNCache* cache,
                                  float value,
                                  uint64_t context,
                                  const std::vector<float>* rootProofCp = nullptr,
                                  const RootTactics::Config* rootProofCfg = nullptr,
                                  const std::vector<float>* extQBonus = nullptr) {
    node->children.reserve(legal.size);
    CachedEval ce;
    ce.key.board = pos.key();
    ce.key.context = context;
    ce.value = value;
    ce.numMoves = static_cast<uint8_t>(std::min(legal.size, 256));

    for (int i = 0; i < legal.size; ++i) {
        auto child = std::make_unique<MctsNode>();
        child->move = legal.moves[i];
        child->prior = priors[i];
        apply_root_proof_child_bonus(child.get(), i, rootProofCp, rootProofCfg);
        if (child->proofQBonus == 0.0f && extQBonus && i < static_cast<int>(extQBonus->size())) {
            child->proofQBonus = (*extQBonus)[static_cast<size_t>(i)];
        }
        node->children.push_back(std::move(child));
        if (i < 256) {
            ce.moves[i] = legal.moves[i].raw();
            ce.priors[i] = priors[i];
        }
    }

    if (cache) {
        cache->store(ce);
    }
    node->expanded = true;
}

float build_children_from_policy(MctsNode* node,
                                 const Position& pos,
                                 const MoveList& legal,
                                 const std::array<float, LC0_POLICY_SIZE>& policy,
                                 NNCache* cache,
                                 float value,
                                 bool useTacticalFilter,
                                 bool useTacticalPolicyBoost,
                                 const AtcConfig& atcCfg,
                                 float policyTemp,
                                 uint64_t context,
                                 const std::vector<float>* rootAttack = nullptr,
                                 const std::vector<float>* rootProofCp = nullptr,
                                 const RootTactics::Config* rootProofCfg = nullptr,
                                 const std::vector<float>* extLogitDelta = nullptr,
                                 const std::vector<float>* extQBonus = nullptr,
                                 int inputFormat = 1) {
    std::vector<float> priors;
    value = compute_priors_from_policy(pos, legal, policy, value,
                                       useTacticalFilter, useTacticalPolicyBoost, atcCfg, policyTemp, priors,
                                       rootAttack, rootProofCp, rootProofCfg, extLogitDelta, inputFormat);
    install_children_from_priors(node, pos, legal, priors, cache, value, context,
                                 rootProofCp, rootProofCfg, extQBonus);
    return value;
}

void build_children_from_cache(MctsNode* node,
                               const CachedEval& ce,
                               const std::vector<float>* rootProofCp = nullptr,
                               const RootTactics::Config* rootProofCfg = nullptr,
                               const std::vector<float>* extQBonus = nullptr) {
    node->children.reserve(ce.numMoves);
    for (uint8_t i = 0; i < ce.numMoves; ++i) {
        auto child = std::make_unique<MctsNode>();
        child->move = Move(ce.moves[i]);
        child->prior = ce.priors[i];
        apply_root_proof_child_bonus(child.get(), static_cast<int>(i), rootProofCp, rootProofCfg);
        if (child->proofQBonus == 0.0f && extQBonus && i < static_cast<int>(extQBonus->size())) {
            child->proofQBonus = (*extQBonus)[static_cast<size_t>(i)];
        }
        node->children.push_back(std::move(child));
    }
    node->expanded = true;
}

struct PendingLeaf {
    MctsNode* node{nullptr};
    std::vector<MctsNode*> path;
    std::deque<StateInfo> states;
    std::vector<Position> pathPositions;
    Position pos;
    MoveList legal;

    // Evaluation state
    bool resolved{false};
    bool isTerminal{false};
    bool fromCache{false};
    float value{0.0f};
    CachedEval cached{};
    std::vector<float> priors;

    // Hybrid NN batch indices
    bool quiet{true};

    // Single-pass Hybrid: policy and value share the same NN output.
    // Kept as two indices to make the invariant explicit and easy to assert.
    int policyBatchIdx{-1};
    int valueBatchIdx{-1};

    uint64_t evalContext{0};
    int qScore{0};
};

MctsNode* pick_best_root_child(const MctsNode* root, const MctsConfig& cfg) {
    if (!root || root->children.empty()) return nullptr;

    const bool anyProvenWin = std::any_of(
        root->children.begin(), root->children.end(),
        [](const auto& c) { return is_proven_win(*c); });

    // 1) Proven positive mate: only proven-win children compete.
    if (anyProvenWin) {
        MctsNode* best = nullptr;
        for (const auto& c : root->children) {
            if (!is_proven_win(*c)) continue;
            if (!best) {
                best = c.get();
                continue;
            }

            const bool bestVisited = best->visits > 0;
            const bool candVisited = c->visits > 0;

            if (bestVisited && !candVisited) continue;
            if (!bestVisited && candVisited) {
                best = c.get();
                continue;
            }

            if (root_adjusted_score(*c) > root_adjusted_score(*best)) {
                best = c.get();
            }
        }

        if (best) return best;
    }

    // 2) LC0-pure: LCB with advisory proof evidence included in the centre.
    if (uses_lc0_policy(cfg)) {
        uint32_t maxVisits = 0;
        for (const auto& c : root->children) {
            maxVisits = std::max(maxVisits, c->visits);
        }

        const uint32_t minVisits = std::max<uint32_t>(
            2,
            static_cast<uint32_t>(
                std::ceil(static_cast<double>(maxVisits) * cfg.lcbMinVisitProportion)));

        MctsNode* bestLcbNode = nullptr;
        double bestLcb = -std::numeric_limits<double>::infinity();

        for (const auto& c : root->children) {
            if (c->visits < minVisits) continue;
            if (is_proven_loss(*c)) continue;

            const double qParent = -c->q();
            const double meanSq = c->totalValueSq / static_cast<double>(c->visits);
            const double var = std::max(0.0, meanSq - qParent * qParent);

            const double lcb = root_adjusted_score(*c)
                - static_cast<double>(cfg.lcbStdevs)
                  * std::sqrt(var / static_cast<double>(c->visits));

            if (!bestLcbNode ||
                lcb > bestLcb ||
                (lcb == bestLcb &&
                 (c->visits > bestLcbNode->visits ||
                  (c->visits == bestLcbNode->visits &&
                   root_adjusted_score(*c) > root_adjusted_score(*bestLcbNode))))) {
                bestLcb = lcb;
                bestLcbNode = c.get();
            }
        }

        if (bestLcbNode) return bestLcbNode;
    }

    // 3) ClassicHybrid, or LCB fallback:
    //    visits remain primary; advisory proof evidence only breaks ties.
    MctsNode* best = nullptr;

    for (const auto& c : root->children) {
        if (!best) {
            best = c.get();
            continue;
        }

        const bool bestMated = is_proven_loss(*best);
        const bool candMated = is_proven_loss(*c);

        if (bestMated && !candMated && c->visits > 0) {
            best = c.get();
            continue;
        }
        if (!bestMated && candMated) {
            continue;
        }

        if (c->visits > best->visits ||
            (c->visits == best->visits &&
             root_adjusted_score(*c) > root_adjusted_score(*best))) {
            best = c.get();
        }
    }

    return best;
}

} // namespace

MctsEngine::MctsEngine(std::shared_ptr<INeuralBackend> backend, NNCache* cache)
    : backend_(std::move(backend)), cache_(cache) {}

MctsNode* MctsEngine::select_child(MctsNode* node, const MctsConfig& cfg) const {
    MctsNode* best = nullptr;
    double bestUct = -std::numeric_limits<double>::infinity();
    uint32_t totalParentVisits = node->visits + node->virtualLoss;
    double sqrtParent = std::sqrt(static_cast<double>(std::max<uint32_t>(1, totalParentVisits)));

    double effCpuct = static_cast<double>(cfg.cpuct);
    double fpu = 0.0;
    if (uses_lc0_policy(cfg)) {
        double nParent = static_cast<double>(std::max<uint32_t>(1, totalParentVisits));
        effCpuct += static_cast<double>(cfg.cpuctFactor) *
                    std::log((nParent + static_cast<double>(cfg.cpuctBase) + 1.0) / static_cast<double>(cfg.cpuctBase));
        double visitedPolicy = 0.0;
        for (const auto& childPtr : node->children) {
            if (childPtr->visits + childPtr->virtualLoss > 0) {
                visitedPolicy += static_cast<double>(childPtr->prior);
            }
        }
        double parentQ = (node->visits > 0) ? node->q() : 0.0;
        fpu = parentQ - static_cast<double>(cfg.fpuValue) * std::sqrt(visitedPolicy);
    }

    for (auto& childPtr : node->children) {
        MctsNode* c = childPtr.get();
        uint32_t effVisits = c->visits + c->virtualLoss;
        // Virtual loss penalizes in-flight branches to encourage parallel diversity
        double qParent = fpu;
        if (effVisits > 0) {
            double effTotal = c->totalValue + static_cast<double>(c->virtualLoss);
            qParent = -(effTotal / static_cast<double>(effVisits));
        }
        double u = effCpuct * static_cast<double>(c->prior) * sqrtParent
                 / (1.0 + static_cast<double>(effVisits));
        const double bonus = (std::abs(c->proofQBonus) >= 0.5f)
            ? static_cast<double>(c->proofQBonus)
            : static_cast<double>(c->proofQBonus) / (1.0 + 0.02 * static_cast<double>(effVisits));
        double score = qParent + bonus + u;
        if (score > bestUct) {
            bestUct = score;
            best = c;
        }
    }
    return best;
}

float MctsEngine::expand_root(MctsNode* root,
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
                                 bool enableExtRootTactics) {
    MoveList legal;
    generate_moves(rootPos, legal, LEGAL);
    if (legal.size == 0) {
        root->isTerminal = true;
        root->terminalValue = rootPos.checkers() ? -1.0f : 0.0f;
        root->expanded = true;
        return root->terminalValue;
    }

    std::vector<const Position*> histPtrs;
    histPtrs.reserve(gameHistory.size());
    for (const auto& hp : gameHistory) histPtrs.push_back(&hp);

    CachedEval ce;
    const bool cacheHit = cache_ && cache_->probe({ rootPos.key(), context }, ce);
    std::array<float, LC0_POLICY_SIZE> policy{};
    policy.fill(-10.0f);

    const int inFmt = backend_ ? backend_->required_input_format() : 1;
    const EncoderTransform rootTr = Lc0Encoder::choose_transform(rootPos, inFmt);
    if (cacheHit) {
        for (uint8_t i = 0; i < ce.numMoves; ++i) {
            const int pi = Lc0Encoder::move_to_policy_index(Move(ce.moves[i]), rootPos.side_to_move(), rootTr);
            if (pi >= 0) policy[static_cast<size_t>(pi)] = std::log(std::max(1e-6f, ce.priors[i]));
        }
    }

    const std::vector<float>* attackPtr = nullptr;
    const std::vector<float>* proofPtr = nullptr;
    if (rootProofCfg.enabled && !rootAttack.empty()) {
        attackPtr = &rootAttack;
        auto candidates = cacheHit
            ? RootTactics::select_candidates(rootPos, legal, policy, rootAttack, rootProofCfg)
            : std::vector<int>{};
        if (!cacheHit) {
            // Raw NN policy is not available until after evaluate_batch below.
            // Mark that proof must run later.
            attackPtr = &rootAttack;
        } else {
            RootTactics::run_proof(rootPos, legal, candidates, rootProofCfg,
                                   rootProofCp, proofNodes, stopFlag);
            if (!rootProofCp.empty()) proofPtr = &rootProofCp;
        }
        if (rootProofCfg.debug && cacheHit) {
            for (int i = 0; i < legal.size; ++i) {
                std::cout << "info string rootproof-cache " << legal.moves[i].to_uci()
                          << " proof=" << rootProofCp[static_cast<size_t>(i)] << '\n';
            }
        }
    }

    if (cacheHit) {
        std::vector<float> extLogitDelta, extQBonus;
        const std::vector<float>* extQPtr = nullptr;
        if (enableExtRootTactics && useTacticalPolicyBoost && !useTacticalFilter) {
            compute_extended_root_tactics(rootPos, legal, policy, atcCfg, extLogitDelta, extQBonus, tacticalNodes, stopFlag, inFmt);
            extQPtr = &extQBonus;
        }
        build_children_from_cache(root, ce, proofPtr, &rootProofCfg, extQPtr);
        return ce.value;
    }

    std::vector<Lc0InputTensor> inputs(1);
    std::vector<const Position*> posPtrs(1, &rootPos);
    std::vector<NNOutput> outputs;
    Lc0Encoder::encode_position(rootPos, histPtrs, inputs[0], inFmt);
    backend_->evaluate_batch(inputs, posPtrs, outputs);
    if (rootProofCfg.nnEvalCounter) rootProofCfg.nnEvalCounter->fetch_add(1, std::memory_order_relaxed);

    if (rootProofCfg.enabled && !rootAttack.empty()) {
        auto candidates = RootTactics::select_candidates(rootPos, legal, outputs[0].policy,
                                                         rootAttack, rootProofCfg);
        RootTactics::run_proof(rootPos, legal, candidates, rootProofCfg,
                               rootProofCp, proofNodes, stopFlag);
        if (!rootProofCp.empty()) proofPtr = &rootProofCp;
        if (rootProofCfg.debug) {
            for (int i = 0; i < legal.size; ++i) {
                std::cout << "info string rootproof " << legal.moves[i].to_uci()
                          << " att=" << ((i < static_cast<int>(rootAttack.size())) ? rootAttack[static_cast<size_t>(i)] : 0.0f)
                          << " proof=" << rootProofCp[static_cast<size_t>(i)]
                          << " see=" << see_value(rootPos, legal.moves[i])
                          << '\n';
            }
        }
    }

    std::vector<float> extLogitDelta, extQBonus;
    const std::vector<float>* extLogitPtr = nullptr;
    const std::vector<float>* extQPtr = nullptr;
    if (enableExtRootTactics && useTacticalPolicyBoost && !useTacticalFilter) {
        compute_extended_root_tactics(rootPos, legal, outputs[0].policy, atcCfg,
                                      extLogitDelta, extQBonus, tacticalNodes, stopFlag, inFmt);
        extLogitPtr = &extLogitDelta;
        extQPtr = &extQBonus;
    }

    float value = outputs[0].value;
    return build_children_from_policy(root, rootPos, legal, outputs[0].policy, cache_, value,
                                      useTacticalFilter, useTacticalPolicyBoost, atcCfg, policyTemp, context,
                                      attackPtr, proofPtr, &rootProofCfg, extLogitPtr, extQPtr, inFmt);
}

void extract_pv_from(const MctsNode* root, std::vector<Move>& pv, const MctsNode* rootBest) {
    pv.clear();
    const MctsNode* cur = root;
    while (cur && !cur->children.empty()) {
        const MctsNode* best = (cur == root && rootBest) ? rootBest : nullptr;
        if (!best) {
            uint32_t bestVisits = 0;
            for (const auto& c : cur->children) {
                if (c->visits > bestVisits) {
                    bestVisits = c->visits;
                    best = c.get();
                }
            }
        }
        if (!best) break;
        pv.push_back(best->move);
        cur = best;
    }
}

void sanitize_tree(MctsNode& n) {
    n.virtualLoss = 0;
    n.inFlight = false;
    for (auto& c : n.children) {
        if (c) sanitize_tree(*c);
    }
}

Move MctsEngine::search(Position& rootPos,
                        const std::vector<Position>& gameHistory,
                        const MctsConfig& cfg,
                        std::atomic<bool>& stopFlag,
                        uint64_t& outNodes,
                        int& outScoreCp,
                        std::vector<Move>& outPv,
                        const InfoCallback& onInfo,
                        std::unique_ptr<MctsNode>* inOutRoot,
                        MctsSearchStats* outStats) {
    MctsConfig cfgLocal = cfg;
    std::unique_ptr<MctsNode> root;
    bool hadReusedTree = false;
    if (inOutRoot && *inOutRoot && (*inOutRoot)->expanded) {
        root = std::move(*inOutRoot);
        sanitize_tree(*root);
        root->move = Move::none();
        hadReusedTree = (root->visits >= 256);
    } else {
        root = std::make_unique<MctsNode>();
    }

    std::atomic<uint64_t> tacticalNodes{0};
    std::atomic<uint64_t> proofNodes{0};
    std::atomic<uint64_t> simulations{0};
    std::atomic<uint64_t> nnEvaluations{0};
    cfgLocal.nnEvalCounter = &nnEvaluations;
    cfgLocal.rootProof.nnEvalCounter = &nnEvaluations;
    auto startTime = std::chrono::steady_clock::now();

    auto stats_snapshot = [&]() -> MctsSearchStats {
        MctsSearchStats s;
        s.simulations = simulations.load(std::memory_order_relaxed);
        s.tacticalNodes = tacticalNodes.load(std::memory_order_relaxed);
        s.proofNodes = proofNodes.load(std::memory_order_relaxed);
        s.nnEvaluations = nnEvaluations.load(std::memory_order_relaxed);
        return s;
    };

    std::vector<const Position*> rootHistPtrs;
    rootHistPtrs.reserve(gameHistory.size());
    for (const auto& hp : gameHistory) rootHistPtrs.push_back(&hp);
    const float policyTemp = uses_lc0_policy(cfgLocal) ? cfgLocal.policySoftmaxTemp : 1.0f;
    const int rootInFmt = backend_ ? backend_->required_input_format() : 1;
    const EncoderTransform rootTr = Lc0Encoder::choose_transform(rootPos, rootInFmt);
    const uint64_t rootContext = make_eval_context(cfgLocal.cacheGeneration,
                                                   cfgLocal.useTacticalFilter,
                                                   cfgLocal.useTacticalPolicyBoost,
                                                   policyTemp,
                                                   cfgLocal.atc,
                                                   rootPos,
                                                   rootHistPtrs,
                                                   rootInFmt,
                                                   rootTr);

    std::vector<float> rootAttack;
    std::vector<float> rootProofCp;
    uint64_t rootProofNodes = 0;
    if (!root->expanded && (cfgLocal.rootProof.enabled || cfgLocal.rootProofAuto)) {
        MoveList rootLegal;
        generate_moves(rootPos, rootLegal, LEGAL);
        RootTactics::compute_attack(rootPos, rootLegal, rootAttack);
        rootProofCp.assign(static_cast<size_t>(rootLegal.size), 0.0f);

        if (cfgLocal.rootProofAuto) {
            float maxAttack = 0.0f;
            int negSee = 0;
            for (int i = 0; i < rootLegal.size; ++i) {
                maxAttack = std::max(maxAttack, rootAttack[static_cast<size_t>(i)]);
                if (see_value(rootPos, rootLegal.moves[i]) < 0) ++negSee;
            }
            cfgLocal.rootProof.enabled =
                should_auto_enable_root_proof(maxAttack, negSee);
        }
    }

    if (!root->expanded) {
        uint64_t rootTac = 0;
        const bool allowExtRoot = !(cfgLocal.hasTimeLimit && cfgLocal.timeLimitMs < 80);
        float rootVal = expand_root(root.get(), rootPos, gameHistory,
                                    cfgLocal.useTacticalFilter, cfgLocal.useTacticalPolicyBoost,
                                    cfgLocal.atc, policyTemp, rootContext,
                                    rootAttack, rootProofCp, cfgLocal.rootProof,
                                    &stopFlag, rootProofNodes, rootTac, allowExtRoot);
        tacticalNodes.fetch_add(rootTac, std::memory_order_relaxed);
        proofNodes.store(rootProofNodes, std::memory_order_relaxed);
        add_backup(*root, rootVal);
        simulations.store(1, std::memory_order_relaxed);
    }

    if (root->children.empty()) {
        outNodes = simulations.load(std::memory_order_relaxed)
                 + tacticalNodes.load(std::memory_order_relaxed)
                 + proofNodes.load(std::memory_order_relaxed);
        outScoreCp = value_to_cp(root->q());
        outPv.clear();
        if (outStats) *outStats = stats_snapshot();
        if (inOutRoot) *inOutRoot = std::move(root);
        return Move::none();
    }

    // Immediate 1-ply mate check at root across all MCTS modes so won positions
    // never delay mate-in-1 due to saturated +1.0 NN values or high non-mate priors.
    for (const auto& c : root->children) {
        if (!rootPos.gives_check(c->move)) continue;
        StateInfo chkSt;
        rootPos.do_move(c->move, chkSt);
        MoveList replies;
        generate_moves(rootPos, replies, LEGAL);
        rootPos.undo_move(c->move);
        if (replies.size == 0) {
            c->isTerminal = true;
            if (c->visits == 0) {
                c->visits = 1;
                c->totalValue = -1.0;
                c->totalValueSq = 1.0;
            }
            c->proofQBonus = std::max(c->proofQBonus, 2.0f);
            outNodes = root->visits
                     + tacticalNodes.load(std::memory_order_relaxed)
                     + proofNodes.load(std::memory_order_relaxed);
            outScoreCp = value_to_cp(root_adjusted_score(*c));
            outPv = { c->move };
            Move mateMove = c->move;
            if (outStats) *outStats = stats_snapshot();
            if (inOutRoot) *inOutRoot = std::move(root);
            return mateMove;
        }
    }

    const int numThreads = std::max(1, cfg.threads);
    const int batchSize = std::max(1, cfg.batchSize);
    const size_t maxGlobalBatch = std::clamp<size_t>(
        static_cast<size_t>(batchSize) * static_cast<size_t>(numThreads), 64, 256);

    auto lastInfoTime = startTime;
    std::mutex infoMutex;

    // ---- Global NN batch coordinator ----
    struct EvalJob {
        std::vector<Lc0InputTensor> inputs;
        std::vector<const Position*> posPtrs;
        std::promise<std::vector<NNOutput>> promise;
    };

    std::mutex queueMutex;
    std::condition_variable queueCv;
    std::deque<std::unique_ptr<EvalJob>> jobs;
    std::atomic<int> activeWorkers{numThreads};

    auto evaluatorFn = [&]() {
        while (true) {
            std::vector<std::unique_ptr<EvalJob>> localJobs;
            {
                std::unique_lock<std::mutex> lock(queueMutex);
                queueCv.wait(lock, [&]() {
                    return !jobs.empty() || activeWorkers.load(std::memory_order_relaxed) == 0;
                });
                if (jobs.empty() && activeWorkers.load(std::memory_order_relaxed) == 0) break;

                size_t collected = 0;
                while (!jobs.empty()) {
                    const size_t add = jobs.front()->inputs.size();
                    if (!localJobs.empty() && collected + add > maxGlobalBatch) break;
                    localJobs.push_back(std::move(jobs.front()));
                    jobs.pop_front();
                    collected += add;
                }
            }

            size_t total = 0;
            for (const auto& j : localJobs) total += j->inputs.size();
            std::vector<Lc0InputTensor> allInputs;
            std::vector<const Position*> allPtrs;
            allInputs.reserve(total);
            allPtrs.reserve(total);
            for (auto& j : localJobs) {
                for (auto& in : j->inputs) allInputs.push_back(std::move(in));
                for (const Position* pp : j->posPtrs) allPtrs.push_back(pp);
            }

            std::vector<NNOutput> allOut;
            std::exception_ptr error;
            try {
                backend_->evaluate_batch(allInputs, allPtrs, allOut);
                if (allOut.size() < total) allOut.resize(total);
                nnEvaluations.fetch_add(allOut.size(), std::memory_order_relaxed);
            } catch (...) {
                error = std::current_exception();
            }

            size_t off = 0;
            for (auto& j : localJobs) {
                const size_t n = j->inputs.size();
                if (error) {
                    j->promise.set_exception(error);
                } else {
                    std::vector<NNOutput> out(allOut.begin() + static_cast<std::ptrdiff_t>(off),
                                              allOut.begin() + static_cast<std::ptrdiff_t>(off + n));
                    j->promise.set_value(std::move(out));
                }
                off += n;
            }
        }
    };

    auto workerFn = [&]() {
        struct ActiveGuard {
            std::atomic<int>& active;
            std::condition_variable& cv;
            ~ActiveGuard() {
                active.fetch_sub(1, std::memory_order_relaxed);
                cv.notify_all();
            }
        } activeGuard{activeWorkers, queueCv};

        struct PendingBatch {
            std::vector<std::unique_ptr<PendingLeaf>> leaves;
            std::future<std::vector<NNOutput>> fut;
            bool hasJob{false};
        };

        auto finishBatch = [&](PendingBatch& pb) -> bool {
            if (pb.leaves.empty()) return false;
            std::vector<NNOutput> nnOutputs;
            if (pb.hasJob) {
                nnOutputs = pb.fut.get();
            }

            // 3. Lock-free prior/ATC preparation
            for (auto& leafPtr : pb.leaves) {
                PendingLeaf& leaf = *leafPtr;
                if (leaf.isTerminal || leaf.fromCache) continue;
                const NNOutput& polOut = nnOutputs[leaf.policyBatchIdx];

                float nnValue = polOut.value;
                if (!leaf.quiet) {
                    // Hybrid mode: blend single-NN leaf value with the tactical
                    // quiescence certificate only when qsearch finds an actual
                    // tactical swing vs static material (avoiding static-material bias).
                    if (cfg.useTacticalFilter && cfg.hybridQWeight > 0.0f) {
                        const int staticCp = tactical_static_eval(leaf.pos);
                        const float swing = static_cast<float>(std::abs(leaf.qScore - staticCp));
                        const float heat = std::clamp(
                            swing / std::max(1.0f, cfg.atc.heatScaleCp), 0.0f, 1.0f);
                        const float lambda = std::clamp(cfg.hybridQWeight * heat, 0.0f, 0.35f);
                        nnValue = (1.0f - lambda) * nnValue +
                                  lambda * cp_to_value(static_cast<float>(leaf.qScore));
                    }
                }

                const int inFmt = backend_ ? backend_->required_input_format() : 1;
                leaf.value = compute_priors_from_policy(leaf.pos, leaf.legal, polOut.policy,
                                                        nnValue, cfg.useTacticalFilter,
                                                        cfg.useTacticalPolicyBoost,
                                                        cfg.atc, policyTemp, leaf.priors,
                                                        nullptr, nullptr, nullptr, nullptr, inFmt);
            }

            // 4. Expansion & backpropagation (under treeMutex_)
            bool earlyStopHit = false;
            {
                std::lock_guard<std::mutex> lock(treeMutex_);
                for (auto& leafPtr : pb.leaves) {
                    PendingLeaf& leaf = *leafPtr;
                    MctsNode* node = leaf.node;

                    if (leaf.isTerminal) {
                        node->isTerminal = true;
                        node->terminalValue = leaf.value;
                        node->expanded = true;
                    } else if (leaf.fromCache) {
                        if (!node->expanded) build_children_from_cache(node, leaf.cached);
                    } else if (!node->expanded) {
                        install_children_from_priors(node, leaf.pos, leaf.legal, leaf.priors,
                                                     cache_, leaf.value, leaf.evalContext);
                    }

                    double backVal = static_cast<double>(leaf.value);
                    for (int i = static_cast<int>(leaf.path.size()) - 1; i >= 0; --i) {
                        MctsNode* pnode = leaf.path[i];
                        if (pnode->virtualLoss > 0) pnode->virtualLoss -= 1;
                        add_backup(*pnode, backVal);
                        backVal = -backVal;
                    }
                    node->inFlight = false;
                }
                simulations.fetch_add(pb.leaves.size(), std::memory_order_relaxed);

                auto now = std::chrono::steady_clock::now();
                int64_t elapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                    now - startTime).count();

                if (cfg.hasTimeLimit && cfg.enableEarlyStop &&
                    rootPos.game_ply() >= 16 && root->children.size() > 1) {
                    int64_t minTimeMs = hadReusedTree
                        ? std::max<int64_t>(100, cfg.timeLimitMs / 4)
                        : std::max<int64_t>(200, (cfg.timeLimitMs * 2) / 5);
                    if (elapsedMs >= minTimeMs) {
                        uint32_t v1 = 0, v2 = 0;
                        for (const auto& c : root->children) {
                            if (c->visits > v1) { v2 = v1; v1 = c->visits; }
                            else if (c->visits > v2) { v2 = c->visits; }
                        }
                        if (v1 >= 200 && v1 >= 8 * std::max<uint32_t>(1, v2)) {
                            stopFlag.store(true, std::memory_order_relaxed);
                            earlyStopHit = true;
                        }
                    }
                }

                if (!earlyStopHit && onInfo) {
                    auto sinceLast = std::chrono::duration_cast<std::chrono::milliseconds>(
                        now - lastInfoTime).count();
                    if (sinceLast >= 300) {
                        std::lock_guard<std::mutex> infoLock(infoMutex);
                        auto sinceLast2 = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - lastInfoTime).count();
                        if (sinceLast2 >= 300 && !root->children.empty()) {
                            lastInfoTime = now;
                            MctsNode* curBest = pick_best_root_child(root.get(), cfg);
                            std::vector<Move> curPv;
                            extract_pv_from(root.get(), curPv, curBest);
                            uint64_t curNodes = simulations.load(std::memory_order_relaxed)
                                              + tacticalNodes.load(std::memory_order_relaxed)
                                              + proofNodes.load(std::memory_order_relaxed);
                            int curCp = value_to_cp(root_adjusted_score(*curBest));
                            int64_t elapsed = std::max<int64_t>(1, elapsedMs);
                            onInfo(curNodes, curCp, curPv, elapsed, stats_snapshot());
                        }
                    }
                }
            }
            pb.leaves.clear();
            pb.hasJob = false;
            return earlyStopHit;
        };

        PendingBatch inflight;

        while (!stopFlag.load(std::memory_order_relaxed)) {
            if (cfg.nodeLimit > 0 &&
                simulations.load(std::memory_order_relaxed) + inflight.leaves.size() >= cfg.nodeLimit) {
                break;
            }
            if (cfg.hasTimeLimit) {
                auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - startTime).count();
                if (elapsed >= cfg.timeLimitMs) {
                    stopFlag.store(true, std::memory_order_relaxed);
                    break;
                }
            }

            PendingBatch curBatch;
            curBatch.leaves.reserve(batchSize);

            // 1. Selection phase (under treeMutex_)
            {
                std::lock_guard<std::mutex> lock(treeMutex_);
                std::vector<std::vector<MctsNode*>> collisionPaths;
                int collisions = 0;
                const int maxCollisions = batchSize;

                for (int b = 0; b < batchSize; ++b) {
                    if (cfg.nodeLimit > 0 &&
                        simulations.load(std::memory_order_relaxed) +
                        inflight.leaves.size() + curBatch.leaves.size() >= cfg.nodeLimit) {
                        break;
                    }

                    auto leaf = std::make_unique<PendingLeaf>();
                    leaf->pos = rootPos;
                    MctsNode* cur = root.get();
                    leaf->path.push_back(cur);

                    while (cur->expanded && !cur->isTerminal && !cur->children.empty()) {
                        cur = select_child(cur, cfg);
                        if (!cur) break;
                        leaf->pathPositions.push_back(leaf->pos); // pre-move state
                        leaf->path.push_back(cur);
                        leaf->states.emplace_back();
                        leaf->pos.do_move(cur->move, leaf->states.back());
                    }

                    if (cur->inFlight) {
                        if (!uses_lc0_policy(cfg)) break;
                        if (++collisions > maxCollisions) break;
                        for (MctsNode* p : leaf->path) p->virtualLoss += 1;
                        collisionPaths.push_back(std::move(leaf->path));
                        continue;
                    }

                    for (MctsNode* p : leaf->path) p->virtualLoss += 1;
                    cur->inFlight = true;
                    leaf->node = cur;

                    if (cur->isTerminal) {
                        leaf->resolved = true;
                        leaf->isTerminal = true;
                        leaf->value = cur->terminalValue;
                    }
                    curBatch.leaves.push_back(std::move(leaf));
                }

                for (const auto& cpath : collisionPaths) {
                    for (MctsNode* p : cpath) {
                        if (p->virtualLoss > 0) p->virtualLoss -= 1;
                    }
                }
            }

            if (curBatch.leaves.empty()) {
                if (!inflight.leaves.empty()) {
                    if (finishBatch(inflight)) break;
                } else {
                    std::this_thread::yield();
                }
                continue;
            }

            auto& batch = curBatch.leaves;

            // 2. Tactical resolution & NN batch preparation (outside treeMutex_)
            std::vector<Lc0InputTensor> nnInputs;
            std::vector<const Position*> nnPosPtrs;
            uint64_t localTacNodes = 0;

            for (auto& leafPtr : batch) {
                PendingLeaf& leaf = *leafPtr;
                if (leaf.resolved) continue;

                generate_moves(leaf.pos, leaf.legal, LEGAL);
                if (leaf.legal.size == 0) {
                    leaf.resolved = true;
                    leaf.isTerminal = true;
                    if (leaf.pos.checkers()) {
                        const float ply = static_cast<float>(leaf.pathPositions.size());
                        leaf.value = -1.0f + std::min(0.05f, ply * 1e-4f);
                    } else {
                        leaf.value = 0.0f;
                    }
                    continue;
                }
                if (leaf.pos.rule50_count() >= 100 ||
                    is_repetition_draw(leaf.pos, gameHistory, leaf.pathPositions)) {
                    leaf.resolved = true;
                    leaf.isTerminal = true;
                    leaf.value = 0.0f;
                    continue;
                }

                if (cfg.useSyzygy && Syzygy::is_available()) {
                    float tbVal = 0.0f;
                    if (Syzygy::probe_wdl(leaf.pos, tbVal)) {
                        leaf.resolved = true;
                        leaf.isTerminal = true;
                        leaf.value = tbVal;
                        continue;
                    }
                }

                // Policy-side history: the exact vector used by Lc0Encoder for
                // the leaf position. This is the identity stored in the cache.
                std::vector<const Position*> histPolicy;
                const size_t ghSize = gameHistory.size();
                const size_t ghStart = (ghSize > 8) ? (ghSize - 8) : 0;
                for (size_t i = ghStart; i < ghSize; ++i) histPolicy.push_back(&gameHistory[i]);
                for (const auto& pp : leaf.pathPositions) histPolicy.push_back(&pp);

                const int inFmt = backend_ ? backend_->required_input_format() : 1;
                const EncoderTransform tr = Lc0Encoder::choose_transform(leaf.pos, inFmt);
                leaf.evalContext = make_eval_context(cfg.cacheGeneration,
                                                     cfg.useTacticalFilter,
                                                     cfg.useTacticalPolicyBoost,
                                                     policyTemp,
                                                     cfg.atc,
                                                     leaf.pos,
                                                     histPolicy,
                                                     inFmt,
                                                     tr);

                if (cache_ && cache_->probe({ leaf.pos.key(), leaf.evalContext }, leaf.cached)) {
                    leaf.resolved = true;
                    leaf.fromCache = true;
                    leaf.value = leaf.cached.value;
                    continue;
                }

                leaf.quiet = cfg.useTacticalFilter ? is_quiet_position(leaf.pos, 0) : true;
                if (!leaf.quiet) {
                    constexpr uint64_t kMaxLeafQNodes = 512;
                    leaf.qScore = tactical_quiescence(leaf.pos, -30000, 30000, 0, localTacNodes,
                                                      localTacNodes + kMaxLeafQNodes);
                    if (std::abs(leaf.qScore) >= 28000) {
                        leaf.resolved = true;
                        leaf.isTerminal = true;
                        leaf.value = cp_to_value(static_cast<float>(leaf.qScore));
                        continue;
                    }
                }
                leaf.policyBatchIdx = static_cast<int>(nnInputs.size());
                leaf.valueBatchIdx = leaf.policyBatchIdx;
                nnInputs.emplace_back();
                Lc0Encoder::encode_position(leaf.pos, histPolicy, nnInputs.back(), inFmt);
                nnPosPtrs.push_back(&leaf.pos);
            }

            tacticalNodes.fetch_add(localTacNodes, std::memory_order_relaxed);

            if (!nnInputs.empty()) {
                auto job = std::make_unique<EvalJob>();
                job->inputs = std::move(nnInputs);
                job->posPtrs = std::move(nnPosPtrs);
                curBatch.fut = job->promise.get_future();
                curBatch.hasJob = true;
                {
                    std::lock_guard<std::mutex> lock(queueMutex);
                    jobs.push_back(std::move(job));
                }
                queueCv.notify_all();
            }

            if (uses_lc0_policy(cfg)) {
                bool hitEarlyStop = false;
                if (!inflight.leaves.empty()) {
                    hitEarlyStop = finishBatch(inflight);
                }
                inflight = std::move(curBatch);
                if (hitEarlyStop) break;
            } else {
                if (finishBatch(curBatch)) break;
            }
        }

        if (!inflight.leaves.empty()) {
            finishBatch(inflight);
        }
    };

    std::thread evaluator(evaluatorFn);
    std::vector<std::thread> workers;
    workers.reserve(numThreads);
    for (int t = 0; t < numThreads; ++t) workers.emplace_back(workerFn);
    for (auto& w : workers) w.join();
    evaluator.join();

    MctsNode* bestChild = pick_best_root_child(root.get(), cfg);

    outNodes = root->visits
             + tacticalNodes.load(std::memory_order_relaxed)
             + proofNodes.load(std::memory_order_relaxed);
    outScoreCp = value_to_cp(root_adjusted_score(*bestChild));
    extract_pv_from(root.get(), outPv, bestChild);
    Move bestMove = bestChild->move;
    if (outStats) *outStats = stats_snapshot();
    if (inOutRoot) *inOutRoot = std::move(root);
    return bestMove;
}

} // namespace axiom
