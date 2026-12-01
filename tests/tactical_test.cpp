#include "bitboard.hpp"
#include "movegen.hpp"
#include "position.hpp"
#include "tactical.hpp"
#include "zobrist.hpp"
#include <cassert>
#include <iostream>
#include <string>

namespace {

axiom::Move find_move(const axiom::Position& pos, const std::string& uci) {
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

    // 1. SEE tests: PxN (winning) vs QxP defended by pawn (losing)
    {
        axiom::Position pos;
        axiom::StateInfo st;
        pos.set("4k3/8/8/3p4/4P3/8/8/3QK3 w - - 0 1", &st);
        // e4xd5 captures undefended pawn (+100)
        axiom::Move exd5 = find_move(pos, "e4d5");
        check("SEE exd5 undefended == 100", axiom::see_value(pos, exd5) == 100);

        pos.set("4k3/8/2p5/3p4/4P3/8/Q7/4K3 w - - 0 1", &st);
        // a2xd5 is defended by c6 pawn -> Queen (900) for Pawn (100) = -800
        axiom::Move qxd5 = find_move(pos, "a2d5");
        check("SEE Qxd5 defended by pawn == -800", axiom::see_value(pos, qxd5) == -800);
        // e4xd5 is defended by c6 pawn (Qb1 does not attack d5) -> Pawn (100) for Pawn (100) = 0
        pos.set("4k3/8/2p5/3p4/4P3/8/8/1Q2K3 w - - 0 1", &st);
        axiom::Move exd5_2 = find_move(pos, "e4d5");
        check("SEE exd5 defended by pawn == 0", axiom::see_value(pos, exd5_2) == 0);
    }

    // 2. 5-tier Priority Ordering & Discovered Check
    {
        axiom::Position pos;
        axiom::StateInfo st;
        // White Rook on e1, White Bishop on e4, Black King on e8, Black Queen on d5
        // Be4xd5 is a discovered check + capture (CAT1)!
        pos.set("4k3/8/8/3q4/4B3/8/8/4R1K1 w - - 0 1", &st);
        axiom::Move bxd5 = find_move(pos, "e4d5");
        check("Discovered check detection (Be4xd5)", axiom::is_discovered_check(pos, bxd5));

        axiom::TacticalMoveList tmoves;
        axiom::generate_tactical_moves(pos, tmoves, 0);
        check("Top priority move is CAT1 (Be4xd5)",
              tmoves.size > 0 && tmoves.moves[0].move == bxd5 && tmoves.moves[0].category == axiom::CAT1_CHECK_CAP_OR_DISC);
    }

    // 3. Tempo Gain (Cat 4): Pawn attacks undefended/higher-value piece
    {
        axiom::Position pos;
        axiom::StateInfo st;
        // White pawn e2->e4 attacks nothing, d2->d4 attacks Knight on c5? Let's put Knight on c5, White pawn on d3->d4
        pos.set("4k3/8/8/2n5/8/3P4/8/4K3 w - - 0 1", &st);
        axiom::Move d3d4 = find_move(pos, "d3d4");
        check("Tempo gain detection (d3-d4 attacks Nc5)", axiom::is_tempo_gain(pos, d3d4));
        check("Position with tempo gain is NOT quiet", !axiom::is_quiet_position(pos, 0));
    }

    // 4. Quiet Position detection (Startpos has no captures, checks, tempo gains, or zugzwang)
    {
        axiom::Position pos;
        axiom::StateInfo st;
        pos.set("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", &st);
        check("Startpos is Quiet", axiom::is_quiet_position(pos, 0));
    }

    // 5. Zugzwang detection (all legal moves lose material)
    {
        axiom::Position pos;
        axiom::StateInfo st;
        // Black Kh8, Ng8; White Kf7, Ph7, Pg6, Pg5 -> King has no moves, Knight only has f6/e7/h6 (all SEE < 0)
        pos.set("6nk/5K1P/6P1/6P1/8/8/8/8 b - - 0 1", &st);
        check("Zugzwang detected when only legal moves lose material", axiom::is_zugzwang(pos));
    }

    // 6. Enhanced Quiescence Search resolves hanging piece / tactical capture sequence
    {
        axiom::Position pos;
        axiom::StateInfo st;
        // White Queen on d1 can capture undefended Black Rook on d8 (1. Qxd8+)
        pos.set("3r2k1/5ppp/8/8/8/8/5PPP/3Q2K1 w - - 0 1", &st);
        uint64_t qnodes = 0;
        int score = axiom::tactical_quiescence(pos, -30000, 30000, 0, qnodes);
        check("Tactical QSearch finds winning capture (+500cp)", score >= 450);
    }

    std::cout << "\nTactical tests passed: " << passed << "/" << total << '\n';
    return (passed == total) ? 0 : 1;
}
