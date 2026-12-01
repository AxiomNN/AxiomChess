#pragma once

#include "types.hpp"

namespace axiom::Zobrist {

extern Key psq[PIECE_NB][SQUARE_NB];
extern Key enpassant[FILE_NB];
extern Key castling[CASTLING_RIGHT_NB];
extern Key side;

void init();

} // namespace axiom::Zobrist
