#pragma once

#include "position.hpp"
#include "types.hpp"
#include <array>
#include <vector>

namespace axiom {

constexpr int LC0_INPUT_PLANES = 112;
constexpr int LC0_PLANE_SIZE = 64;
constexpr int LC0_INPUT_SIZE = LC0_INPUT_PLANES * LC0_PLANE_SIZE; // 7168
constexpr int LC0_HISTORY_LEN = 8;
constexpr int LC0_POLICY_SIZE = 1858;

using Lc0InputTensor = std::array<float, LC0_INPUT_SIZE>;

namespace Lc0Encoder {

void init();

// Returns true if canonical input encoding mirrors the board horizontally (files a-h).
bool should_flip(const Position& pos, int inputFormat);

// Encodes the current position and up to 7 previous positions into 112x8x8 floats
// oriented from the perspective of pos.side_to_move().
void encode_position(const Position& pos,
                     const std::vector<const Position*>& history,
                     Lc0InputTensor& out,
                     int inputFormat = 1);

// Overload when only the current Position (with StateInfo chain) is available
void encode_single_position(const Position& pos, Lc0InputTensor& out, int inputFormat = 1);

// Maps a legal move (from stm's perspective) to [0..1857], or -1 if invalid
int move_to_policy_index(Move m, Color stm, bool mirror = false);

} // namespace Lc0Encoder

} // namespace axiom
