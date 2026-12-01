#pragma once

#include "position.hpp"
#include "types.hpp"

namespace axiom {

enum GenType {
    CAPTURES,
    QUIETS,
    NON_EVASIONS,
    EVASIONS,
    LEGAL
};

struct MoveList {
    Move moves[256];
    int size{0};

    void push(Move m) { moves[size++] = m; }
    const Move* begin() const { return moves; }
    const Move* end() const { return moves + size; }
    Move* begin() { return moves; }
    Move* end() { return moves + size; }
};

void generate_moves(const Position& pos, MoveList& list, GenType type = LEGAL);

} // namespace axiom
