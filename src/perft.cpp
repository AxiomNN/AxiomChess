#include "perft.hpp"
#include "movegen.hpp"
#include <iostream>

namespace axiom {

uint64_t perft(Position& pos, int depth) {
    if (depth == 0) return 1ULL;

    MoveList list;
    generate_moves(pos, list, LEGAL);

    if (depth == 1) return static_cast<uint64_t>(list.size);

    uint64_t nodes = 0;
    StateInfo st;
    for (Move m : list) {
        pos.do_move(m, st);
        nodes += perft(pos, depth - 1);
        pos.undo_move(m);
    }
    return nodes;
}

uint64_t perft_divide(Position& pos, int depth) {
    MoveList list;
    generate_moves(pos, list, LEGAL);

    uint64_t total = 0;
    StateInfo st;
    for (Move m : list) {
        pos.do_move(m, st);
        uint64_t cnt = (depth <= 1) ? 1ULL : perft(pos, depth - 1);
        pos.undo_move(m);
        total += cnt;
        std::cout << m.to_uci() << ": " << cnt << '\n';
    }
    std::cout << "\nNodes searched: " << total << '\n';
    return total;
}

} // namespace axiom
