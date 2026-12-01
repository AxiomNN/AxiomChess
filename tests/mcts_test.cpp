#include "bitboard.hpp"
#include "lc0_encoder.hpp"
#include "mcts.hpp"
#include "movegen.hpp"
#include "neural_backend.hpp"
#include "nn_cache.hpp"
#include "position.hpp"
#include "zobrist.hpp"
#include <atomic>
#include <chrono>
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
            int idx = axiom::Lc0Encoder::move_to_policy_index(m, axiom::WHITE);
            if (idx < 0 || idx >= axiom::LC0_POLICY_SIZE) {
                allMapped = false;
                break;
            }
        }
        check("All startpos legal moves map to [0..1857]", allMapped);
    }

    // 2. MCTS finds Mate in 1 via Hybrid Tactical/MCTS search
    {
        axiom::Position pos;
        axiom::StateInfo st;
        // White Qa6, Kf6; Black Kh8 -> Qa8# or Qb7#? Wait: Qa6-a8 is mate! (Kf6 covers g7, g6; Qa8# covers h8, g8, b8)
        pos.set("7k/8/Q4K2/8/8/8/8/8 w - - 0 1", &st);

        auto backend = axiom::create_neural_backend("");
        axiom::MctsEngine mcts(std::move(backend));
        axiom::MctsConfig cfg;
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
        axiom::MctsConfig cfg;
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
        axiom::MctsConfig cfg;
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
        axiom::MctsConfig cfg;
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
        axiom::MctsConfig cfg;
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
        axiom::MctsConfig cfg;
        cfg.nodeLimit = 100;
        cfg.useTacticalFilter = false;
        cfg.useTacticalPolicyBoost = true;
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
        axiom::MctsConfig cfg;
        cfg.nodeLimit = 100;
        cfg.useTacticalFilter = false;
        cfg.useTacticalPolicyBoost = true;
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
        axiom::MctsConfig cfg;
        cfg.nodeLimit = 100;
        cfg.useTacticalFilter = false;
        cfg.useTacticalPolicyBoost = true;
        std::atomic<bool> stop{false};
        uint64_t nodes = 0;
        int scoreCp = 0;
        std::vector<axiom::Move> pv;
        std::vector<axiom::Position> emptyHist;

        axiom::Move best = mcts.search(pos, emptyHist, cfg, stop, nodes, scoreCp, pv);
        check("MCTS-Extended finds mate-in-1 and avoids stalemate (Qb5-b7#)", best.to_uci() == "b5b7");
    }

    std::cout << "\nMCTS tests passed: " << passed << "/" << total << '\n';
    return (passed == total) ? 0 : 1;
}
