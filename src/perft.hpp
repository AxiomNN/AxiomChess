#pragma once

#include "position.hpp"
#include <cstdint>

namespace axiom {

uint64_t perft(Position& pos, int depth);
uint64_t perft_divide(Position& pos, int depth);

} // namespace axiom
