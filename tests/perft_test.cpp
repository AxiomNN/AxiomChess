#include "bitboard.hpp"
#include "perft.hpp"
#include "position.hpp"
#include "zobrist.hpp"
#include <chrono>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

struct PerftCase {
    const char* name;
    const char* fen;
    int depth;
    uint64_t expected;
};

int main() {
    axiom::Bitboards::init();
    axiom::Zobrist::init();

    auto expect_invalid_fen = [](const char* fen) {
        axiom::Position p;
        axiom::StateInfo st;
        try {
            p.set(fen, &st);
        } catch (const std::exception&) {
            return true;
        }
        return false;
    };

    bool fenOk = true;
    fenOk &= expect_invalid_fen("8/8/8/8/8/8/8/8 w - - 0 1");           // no kings
    fenOk &= expect_invalid_fen("4k3/8/8/8/8/8/8/4K3 w KQkq - 0 1");    // rights without rooks
    fenOk &= expect_invalid_fen("4k3/8/8/8/8/8/8/4K3 w - e3 0 1");      // ep wrong rank / no pawn
    fenOk &= expect_invalid_fen("8/8/8/8/8/4k3/4K3/8 w - - 0 1");       // kings adjacent
    std::cout << (fenOk ? "[PASS] Invalid FEN rejection\n"
                        : "[FAIL] Invalid FEN rejection\n");
    if (!fenOk) return 1;

    const std::vector<PerftCase> cases = {
        { "Startpos d1", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 1, 20 },
        { "Startpos d2", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 2, 400 },
        { "Startpos d3", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 3, 8902 },
        { "Startpos d4", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 4, 197281 },
        { "Startpos d5", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 5, 4865609 },
        { "Kiwipete d1", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 1, 48 },
        { "Kiwipete d2", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 2, 2039 },
        { "Kiwipete d3", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 3, 97862 },
        { "Kiwipete d4", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 4, 4085603 },
        { "Pos3 d4",     "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 4, 43238 },
        { "Pos3 d5",     "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 5, 674624 },
        { "Pos4 d4",     "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 4, 422333 },
        { "Pos5 d4",     "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 4, 2103487 },
        { "Pos6 d4",     "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", 4, 3894594 }
    };

    int passed = 0;
    uint64_t totalNodes = 0;
    auto tStart = std::chrono::steady_clock::now();

    for (const auto& tc : cases) {
        axiom::Position pos;
        axiom::StateInfo st;
        pos.set(tc.fen, &st);
        const uint64_t initialKey = pos.key();

        uint64_t got = axiom::perft(pos, tc.depth);
        totalNodes += got;
        bool ok = (got == tc.expected) && (pos.key() == initialKey);
        if (ok) {
            ++passed;
            std::cout << "[PASS] " << tc.name << " = " << got << '\n';
        } else {
            std::cout << "[FAIL] " << tc.name << " expected " << tc.expected << " got " << got
                      << " (key match: " << (pos.key() == initialKey ? "yes" : "NO") << ")\n";
        }
    }

    auto tEnd = std::chrono::steady_clock::now();
    double secs = std::chrono::duration<double>(tEnd - tStart).count();
    std::cout << "\nPassed " << passed << "/" << cases.size()
              << " | Total nodes: " << totalNodes
              << " | Time: " << secs << " s"
              << " | Speed: " << static_cast<uint64_t>(totalNodes / secs) << " NPS\n";

    return (passed == static_cast<int>(cases.size())) ? 0 : 1;
}
