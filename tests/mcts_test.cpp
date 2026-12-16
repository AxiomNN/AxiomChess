#include "bitboard.hpp"
#include "lc0_encoder.hpp"
#include "mcts.hpp"
#include "movegen.hpp"
#include "neural_backend.hpp"
#include "nn_cache.hpp"
#include "position.hpp"
#include "search.hpp"
#include "zobrist.hpp"
#include <atomic>
#include <chrono>
#include <cmath>
#include <iostream>
#include <memory>
#include <vector>

namespace {
axiom::Move find_move_uci(const axiom::Position& pos, const std::string& uci) {
    axiom::MoveList list;
    axiom::generate_moves(pos, list, axiom::LEGAL);
    for (axiom::Move m : list) {
        if (m.to_uci() == uci) return m;
    }
    return axiom::Move::none();
}
} // namespace

int main() {
    axiom::Bitboards::init();
    axiom::Zobrist::init();
    axiom::Lc0Encoder::init();

    int passed = 0;
    int total = 0;

    auto check = [&](const char* name, bool cond) {
        ++total;
        if (cond) {
            ++passed;
            std::cout << "[PASS] " << name << '\n';
        } else {
            std::cout << "[FAIL] " << name << '\n';
        }
    };

    // 0. SearchMode -> SelectionPolicy isolation
    {
        auto lc0 = axiom::make_mcts_config(axiom::SearchMode::MCTS);
        auto ext = axiom::make_mcts_config(axiom::SearchMode::MCTS_EXTENDED);
        auto hyb = axiom::make_mcts_config(axiom::SearchMode::HYBRID_MCTS);

        check("MCTS uses Lc0Pure policy",
              lc0.selectionPolicy == axiom::SelectionPolicy::Lc0Pure);
        check("MCTS_EXTENDED uses Lc0Pure policy",
              ext.selectionPolicy == axiom::SelectionPolicy::Lc0Pure);
        check("HYBRID_MCTS uses Lc0Pure policy",
              hyb.selectionPolicy == axiom::SelectionPolicy::Lc0Pure);

        check("MCTS has no tactical correction",
              !lc0.useTacticalFilter && !lc0.useTacticalPolicyBoost);
        check("MCTS_EXTENDED enables ATC only",
              !ext.useTacticalFilter && ext.useTacticalPolicyBoost);
        check("HYBRID_MCTS enables tactical filter only",
              hyb.useTacticalFilter && !hyb.useTacticalPolicyBoost);

        check("RootProof auto enables on strong quiet attack",
              axiom::should_auto_enable_root_proof(0.50f, 0));
        check("RootProof auto enables on negative SEE with real attack",
              axiom::should_auto_enable_root_proof(0.32f, 1));
        check("RootProof auto stays off on moderate no-sacrifice positions",
              !axiom::should_auto_enable_root_proof(0.20f, 3));
    }

    {
        axiom::MctsNode n;
        n.visits = 10;
        n.totalValue = -5.0;   // q = -0.5  =>  -q = +0.5
        n.proofQBonus = 0.15f;

        check("root_adjusted_score includes advisory bonus",
              std::abs(axiom::root_adjusted_score(n) - 0.65) < 1e-6);
    }

    {
        axiom::MctsNode n;
        axiom::add_backup(n, 0.8);
        axiom::add_backup(n, -0.4);

        check("add_backup keeps visits/value/valueSq consistent",
              n.visits == 2 &&
              std::abs(n.totalValue - 0.4) < 1e-9 &&
              std::abs(n.totalValueSq - 0.80) < 1e-9);
    }

    // 1. LC0 112-plane encoder & 1858 policy index check
    {
        axiom::Position pos;
        axiom::StateInfo st;
        pos.set("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", &st);

        axiom::Lc0InputTensor tensor;
        axiom::Lc0Encoder::encode_single_position(pos, tensor);
        // Plane 111 should be all 1.0f, Plane 104 (White OOO) = 1.0f, Plane 108 (side=White) = 0.0f
        check("LC0 plane 111 all ones", tensor[111 * 64] == 1.0f && tensor[111 * 64 + 63] == 1.0f);
        check("LC0 plane 104 castling", tensor[104 * 64] == 1.0f);
        check("LC0 plane 108 side-to-move White", tensor[108 * 64] == 0.0f);

        // Every legal move from startpos must map to a valid index in [0..1857]
        axiom::MoveList legal;
        axiom::generate_moves(pos, legal, axiom::LEGAL);
        bool allMapped = true;
        for (axiom::Move m : legal) {
            int idx = axiom::Lc0Encoder::move_to_policy_index(m, axiom::WHITE, {});
            if (idx < 0 || idx >= axiom::LC0_POLICY_SIZE) {
                allMapped = false;
                break;
            }
        }
        check("All startpos legal moves map to [0..1857]", allMapped);
    }

    // 1b. Canonical LC0 encoder transforms, plane 108 ep, rule50, policy transform
    {
        axiom::Position pos;
        axiom::StateInfo st;
        pos.set("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", &st);
        check("Startpos canonical transform is identity",
              axiom::Lc0Encoder::choose_transform(pos, 3).bits == axiom::NoTransform);

        axiom::Position posPawns;
        axiom::StateInfo stPawns;
        posPawns.set("4k3/8/8/8/8/8/4P3/K7 w - - 0 1", &stPawns);
        check("Canonical flip with pawns when king on a1",
              axiom::Lc0Encoder::choose_transform(posPawns, 3).bits == axiom::FlipTransform);

        axiom::Position posNoPawns;
        axiom::StateInfo stNoPawns;
        posNoPawns.set("4k3/8/8/8/8/8/7K/8 w - - 0 1", &stNoPawns);
        check("Canonical transpose selected when king on h2 without pawns",
              axiom::Lc0Encoder::choose_transform(posNoPawns, 3).bits == axiom::TransposeTransform);

        axiom::Position posEp;
        axiom::StateInfo stEp;
        posEp.set("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1", &stEp);
        axiom::Lc0InputTensor epTensor;
        axiom::Lc0Encoder::encode_single_position(posEp, epTensor, 3);
        uint64_t plane108 = 0;
        for (int sq = 0; sq < 64; ++sq) {
            if (epTensor[108 * 64 + sq] > 0.5f) plane108 |= (1ULL << sq);
        }
        check("Plane 108 canonical ep file mask (file E)",
              plane108 == 0x1010101010101010ULL);

        axiom::Position posR50;
        axiom::StateInfo stR50;
        posR50.set("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 37 20", &stR50);
        axiom::Lc0InputTensor tFmt3, tFmt4;
        axiom::Lc0Encoder::encode_single_position(posR50, tFmt3, 3);
        axiom::Lc0Encoder::encode_single_position(posR50, tFmt4, 4);
        check("Rule50 raw for format 3", std::abs(tFmt3[109 * 64] - 37.0f) < 1e-5f);
        check("Rule50 /100 for format 4", std::abs(tFmt4[109 * 64] - 0.37f) < 1e-5f);

        axiom::Move a1b1 = axiom::Move::make(axiom::SQ_A1, axiom::SQ_B1);
        axiom::Move h1g1 = axiom::Move::make(axiom::SQ_H1, axiom::SQ_G1);
        int t = axiom::Lc0Encoder::move_to_policy_index(a1b1, axiom::WHITE, {axiom::FlipTransform});
        int r = axiom::Lc0Encoder::move_to_policy_index(h1g1, axiom::WHITE, {});
        check("Policy follows canonical flip", t == r && t >= 0);

        axiom::Move h8g8 = axiom::Move::make(axiom::SQ_H8, axiom::SQ_G8);
        int idxT = axiom::Lc0Encoder::move_to_policy_index(a1b1, axiom::WHITE, {axiom::TransposeTransform});
        int idxR = axiom::Lc0Encoder::move_to_policy_index(h8g8, axiom::WHITE, {});
        check("Policy transpose matches lc0 MoveToNNIndex", idxT == idxR && idxT >= 0);

        auto plane_nonzero = [](const axiom::Lc0InputTensor& ten, int planeIdx) {
            for (int sq = 0; sq < 64; ++sq) {
                if (ten[planeIdx * 64 + sq] != 0.0f) return true;
            }
            return false;
        };

        // Canonical history stops at rule50 == 0
        {
            axiom::Position p0, p1;
            axiom::StateInfo s0, s1;
            p0.set("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", &s0);
            p1 = p0;
            p1.do_move(find_move_uci(p1, "e2e4"), s1); // pawn push -> rule50 == 0
            axiom::Lc0InputTensor ten;
            axiom::Lc0Encoder::encode_position(p1, {&p0}, ten, 3);
            check("Canonical history stops at rule50==0", !plane_nonzero(ten, 13));
        }

        // Canonical history stops at castling change
        {
            axiom::Position p0, p1;
            axiom::StateInfo s0, s1;
            p0.set("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 5 10", &s0);
            p1 = p0;
            p1.do_move(find_move_uci(p1, "e1d1"), s1); // loses white castling rights, rule50 == 6
            axiom::Lc0InputTensor ten;
            axiom::Lc0Encoder::encode_position(p1, {&p0}, ten, 3);
            check("Canonical history stops at castling change", !plane_nonzero(ten, 13));
        }

        // Canonical history stops at prior en-passant
        {
            axiom::Position p0, p1;
            axiom::StateInfo s0, s1;
            p0.set("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1", &s0);
            p1 = p0;
            p1.do_move(find_move_uci(p1, "g8f6"), s1); // rule50 == 1, same castling, prior had ep
            axiom::Lc0InputTensor ten;
            axiom::Lc0Encoder::encode_position(p1, {&p0}, ten, 3);
            check("Canonical history stops at prior en-passant", !plane_nonzero(ten, 13));
        }

        // Canonical V2 (format 5) skips non-repeats and keeps repeats with plane 12
        {
            axiom::Position p0, p1, p2;
            axiom::StateInfo s0, s1, s2;
            p0.set("4k3/8/8/8/8/8/8/4K2N w - - 4 10", &s0);
            p1 = p0;
            p1.do_move(find_move_uci(p1, "h1f2"), s1); // non-repeat (r50=5)
            p2 = p1;
            p2.do_move(find_move_uci(p2, "e8d8"), s2); // non-repeat (r50=6)

            axiom::Lc0InputTensor tenSkip;
            axiom::Lc0Encoder::encode_position(p2, {&p0, &p1}, tenSkip, 5);
            check("Canonical V2 skips non-repeats beyond current", !plane_nonzero(tenSkip, 13));

            axiom::Position r0, r1, r2;
            axiom::StateInfo rs0, rs1, rs2;
            r0.set("4k3/8/8/8/8/8/8/4K2N w - - 4 10", &rs0);
            r1 = r0;
            r1.do_move(find_move_uci(r1, "h1f2"), rs1);
            r2 = r1;
            r2.do_move(find_move_uci(r2, "e8d8"), rs2);
            axiom::Position r3 = r2;
            axiom::StateInfo rs3;
            r3.do_move(find_move_uci(r3, "f2h1"), rs3);
            axiom::Position r4 = r3;
            axiom::StateInfo rs4;
            r4.do_move(find_move_uci(r4, "d8e8"), rs4); // repeats r0!

            axiom::Lc0InputTensor tenRep;
            axiom::Lc0Encoder::encode_position(r4, {&r0, &r1, &r2, &r3}, tenRep, 5);
            check("Canonical V2 sets plane 12 on repeated current position",
                  tenRep[12 * 64] == 1.0f);
        }
    }

    // 2. MCTS finds Mate in 1 via Hybrid Tactical/MCTS search
    {
        axiom::Position pos;
        axiom::StateInfo st;
        // White Qa6, Kg6; Black Kh8, black pawn b7 blocks Qc8.
        // Qa6-a8 is the unique mate in 1: Qa8+ covers g8/h8, Kg6 covers h7/g7.
        pos.set("7k/1p6/Q5K1/8/8/8/8/8 w - - 0 1", &st);

        auto backend = axiom::create_neural_backend("");
        axiom::MctsEngine mcts(std::move(backend));
        axiom::MctsConfig cfg = axiom::make_mcts_config(axiom::SearchMode::HYBRID_MCTS);
        cfg.nodeLimit = 100;
        std::atomic<bool> stop{false};
        uint64_t nodes = 0;
        int scoreCp = 0;
        std::vector<axiom::Move> pv;

        std::vector<axiom::Position> emptyHist;
        axiom::Move best = mcts.search(pos, emptyHist, cfg, stop, nodes, scoreCp, pv);
        check("MCTS finds mate-in-1 (Qa6-a8#)", best.to_uci() == "a6a8");
        check("MCTS reports positive winning score", scoreCp > 500);
    }

    // 3. MCTS runs cleanly from Startpos
    {
        axiom::Position pos;
        axiom::StateInfo st;
        pos.set("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", &st);

        auto backend = axiom::create_neural_backend("");
        axiom::MctsEngine mcts(std::move(backend));
        axiom::MctsConfig cfg = axiom::make_mcts_config(axiom::SearchMode::HYBRID_MCTS);
        cfg.nodeLimit = 200;
        std::atomic<bool> stop{false};
        uint64_t nodes = 0;
        int scoreCp = 0;
        std::vector<axiom::Move> pv;

        std::vector<axiom::Position> emptyHist;
        axiom::Move best = mcts.search(pos, emptyHist, cfg, stop, nodes, scoreCp, pv);
        check("MCTS returns legal move on Startpos", best.is_ok() && !pv.empty());
    }

    // 4. Multi-threaded Batched MCTS + NNCache
    {
        axiom::Position pos;
        axiom::StateInfo st;
        pos.set("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", &st);

        std::shared_ptr<axiom::INeuralBackend> backend = axiom::create_neural_backend("");
        axiom::NNCache cache(16);
        axiom::MctsEngine mcts(backend, &cache);
        axiom::MctsConfig cfg = axiom::make_mcts_config(axiom::SearchMode::HYBRID_MCTS);
        cfg.threads = 4;
        cfg.batchSize = 8;
        cfg.nodeLimit = 400;
        std::atomic<bool> stop{false};
        uint64_t nodes = 0;
        int scoreCp = 0;
        std::vector<axiom::Move> pv;

        auto t0 = std::chrono::steady_clock::now();
        std::vector<axiom::Position> emptyHist;
        axiom::Move best = mcts.search(pos, emptyHist, cfg, stop, nodes, scoreCp, pv);
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        check("4-thread batched MCTS returns legal move", best.is_ok() && !pv.empty());
        check("NNCache stores evaluated positions", cache.lookups() > 0);

        // Second search on same position should get cache hits
        uint64_t prevHits = cache.hits();
        mcts.search(pos, emptyHist, cfg, stop, nodes, scoreCp, pv);
        check("NNCache produces hits on repeat search", cache.hits() > prevHits);
        std::cout << "4-thread MCTS 400 sims: " << ms << " ms | Cache hits: " << cache.hits() << "/" << cache.lookups() << '\n';
    }

    // 5. Tree Reuse preserves visits across consecutive searches
    {
        axiom::Position pos;
        axiom::StateInfo st;
        pos.set("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", &st);

        std::shared_ptr<axiom::INeuralBackend> backend = axiom::create_neural_backend("");
        axiom::MctsEngine mcts(backend);
        axiom::MctsConfig cfg = axiom::make_mcts_config(axiom::SearchMode::HYBRID_MCTS);
        cfg.nodeLimit = 150;
        std::atomic<bool> stop{false};
        uint64_t nodes = 0;
        int scoreCp = 0;
        std::vector<axiom::Move> pv;
        std::vector<axiom::Position> emptyHist;

        std::unique_ptr<axiom::MctsNode> tree;
        mcts.search(pos, emptyHist, cfg, stop, nodes, scoreCp, pv, nullptr, &tree);
        uint32_t firstVisits = tree ? tree->visits : 0;

        // Re-search same root with tree reuse
        mcts.search(pos, emptyHist, cfg, stop, nodes, scoreCp, pv, nullptr, &tree);
        uint32_t secondVisits = tree ? tree->visits : 0;
        check("Tree Reuse accumulates visits across searches", secondVisits > firstVisits && firstVisits >= 150);
    }

    // 6. Perpetual check / repetition draw evaluates close to 0 cp
    {
        axiom::Position pos0, pos1, pos2;
        axiom::StateInfo st0, st1, st2;
        pos0.set("4Q3/6pk/5p2/8/8/8/7K/1qr5 w - - 2 2", &st0);
        pos1 = pos0;
        pos1.do_move(find_move_uci(pos1, "e8h5"), st1);
        pos2 = pos1;
        pos2.do_move(find_move_uci(pos2, "h7g8"), st2);

        std::vector<axiom::Position> gameHist = { pos0, pos1 };

        std::shared_ptr<axiom::INeuralBackend> backend = axiom::create_neural_backend("");
        axiom::MctsEngine mcts(backend);
        axiom::MctsConfig cfg = axiom::make_mcts_config(axiom::SearchMode::HYBRID_MCTS);
        cfg.nodeLimit = 200;
        std::atomic<bool> stop{false};
        uint64_t nodes = 0;
        int scoreCp = 0;
        std::vector<axiom::Move> pv;

        axiom::Move best = mcts.search(pos2, gameHist, cfg, stop, nodes, scoreCp, pv);
        check("Perpetual check evaluates near draw (|scoreCp| <= 100)", std::abs(scoreCp) <= 100);
        std::cout << "Perpetual check best=" << best.to_uci() << " scoreCp=" << scoreCp << '\n';
    }

    // 7. MCTS-Extended (tactical Policy boost, single NN call per leaf)
    {
        axiom::Position pos;
        axiom::StateInfo st;
        pos.set("3r2k1/5ppp/8/8/8/8/5PPP/3Q2K1 w - - 0 1", &st); // Qxd8# or winning rook capture

        std::shared_ptr<axiom::INeuralBackend> backend = axiom::create_neural_backend("");
        axiom::MctsEngine mcts(backend);
        axiom::MctsConfig cfg = axiom::make_mcts_config(axiom::SearchMode::MCTS_EXTENDED);
        cfg.nodeLimit = 100;
        std::atomic<bool> stop{false};
        uint64_t nodes = 0;
        int scoreCp = 0;
        std::vector<axiom::Move> pv;
        std::vector<axiom::Position> emptyHist;

        axiom::Move best = mcts.search(pos, emptyHist, cfg, stop, nodes, scoreCp, pv);
        check("MCTS-Extended finds tactical capture/mate (Qd1xd8#)", best.to_uci() == "d1d8");
    }

    // 8. MCTS-Extended with 1-move-ahead threats (promotion threat / discovered battery)
    {
        axiom::Position pos;
        axiom::StateInfo st;
        pos.set("6k1/8/4P3/8/8/8/8/4K3 w - - 0 1", &st); // e6-e7 threatens promotion

        std::shared_ptr<axiom::INeuralBackend> backend = axiom::create_neural_backend("");
        axiom::MctsEngine mcts(backend);
        axiom::MctsConfig cfg = axiom::make_mcts_config(axiom::SearchMode::MCTS_EXTENDED);
        cfg.nodeLimit = 100;
        std::atomic<bool> stop{false};
        uint64_t nodes = 0;
        int scoreCp = 0;
        std::vector<axiom::Move> pv;
        std::vector<axiom::Position> emptyHist;

        axiom::Move best = mcts.search(pos, emptyHist, cfg, stop, nodes, scoreCp, pv);
        check("MCTS-Extended advances 7th-rank promotion threat (e6e7)", best.to_uci() == "e6e7");
    }

    // 9. MCTS-Extended avoids stalemate and rewards forcing mate/restriction
    {
        axiom::Position pos;
        axiom::StateInfo st;
        // White Qb5, Kc6 vs Black Ka8: Qb5-b7# is mate (0 legal moves + check), whereas Kb6 is stalemate (0 legal moves, no check)
        pos.set("k7/8/2K5/1Q6/8/8/8/8 w - - 0 1", &st);

        std::shared_ptr<axiom::INeuralBackend> backend = axiom::create_neural_backend("");
        axiom::MctsEngine mcts(backend);
        axiom::MctsConfig cfg = axiom::make_mcts_config(axiom::SearchMode::MCTS_EXTENDED);
        cfg.nodeLimit = 100;
        std::atomic<bool> stop{false};
        uint64_t nodes = 0;
        int scoreCp = 0;
        std::vector<axiom::Move> pv;
        std::vector<axiom::Position> emptyHist;

        axiom::Move best = mcts.search(pos, emptyHist, cfg, stop, nodes, scoreCp, pv);
        check("MCTS-Extended finds mate-in-1 and avoids stalemate (Qb5-b7#)", best.to_uci() == "b5b7");
    }

    // 10. All MCTS modes find quiet promotion mate-in-1 immediately (e2e1q# or e2e1r#)
    {
        axiom::Position pos;
        axiom::StateInfo st;
        pos.set("2k4b/8/4p3/8/8/P2p2P1/1r2p3/K7 b - - 4 51", &st);
        std::shared_ptr<axiom::INeuralBackend> backend = axiom::create_neural_backend("");
        std::vector<axiom::Position> emptyHist;

        for (axiom::SearchMode mode : { axiom::SearchMode::MCTS,
                                        axiom::SearchMode::MCTS_EXTENDED,
                                        axiom::SearchMode::HYBRID_MCTS }) {
            axiom::MctsEngine mcts(backend);
            axiom::MctsConfig cfg = axiom::make_mcts_config(mode);
            cfg.nodeLimit = 50;
            std::atomic<bool> stop{false};
            uint64_t nodes = 0;
            int scoreCp = 0;
            std::vector<axiom::Move> pv;
            axiom::Move best = mcts.search(pos, emptyHist, cfg, stop, nodes, scoreCp, pv);
            const std::string uci = best.to_uci();
            check("MCTS mode finds promotion mate-in-1 (e2e1q/e2e1r)",
                  uci == "e2e1q" || uci == "e2e1r");
        }
    }

    std::cout << "\nMCTS tests passed: " << passed << "/" << total << '\n';
    return (passed == total) ? 0 : 1;
}
