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

enum EncoderTransformBits : int {
    NoTransform        = 0,
    FlipTransform      = 1,  // file a<->h
    MirrorTransform    = 2,  // rank 1<->8
    TransposeTransform = 4   // anti-diagonal (f,r) <-> (7-r, 7-f)
};

struct EncoderTransform {
    int bits{NoTransform};

    bool empty() const { return bits == NoTransform; }
    bool has(int bit) const { return (bits & bit) != 0; }
};

inline bool is_canonical_format(int inputFormat) { return inputFormat >= 3; }
inline bool is_hectoplies_format(int inputFormat) { return inputFormat >= 4; }
inline bool is_canonical_v2_format(int inputFormat) { return inputFormat == 5 || inputFormat == 133; }
inline bool is_canonical_armageddon_format(int inputFormat) { return inputFormat == 132 || inputFormat == 133; }

namespace Lc0Encoder {

void init();

// Chooses the canonical board transform (Flip/Mirror/Transpose) for inputFormat >= 3.
EncoderTransform choose_transform(const Position& pos, int inputFormat);

// Encodes the current position and up to 7 previous positions into 112x8x8 floats
// oriented from the perspective of pos.side_to_move().
void encode_position(const Position& pos,
                     const std::vector<const Position*>& history,
                     Lc0InputTensor& out,
                     int inputFormat = 1,
                     EncoderTransform* outTransform = nullptr);

// Overload when only the current Position (with StateInfo chain) is available
void encode_single_position(const Position& pos, Lc0InputTensor& out, int inputFormat = 1);

// Maps a legal move (from stm's perspective) to [0..1857], or -1 if invalid
int move_to_policy_index(Move m, Color stm, EncoderTransform tr = {});

} // namespace Lc0Encoder

} // namespace axiom
