#include "zobrist.hpp"

namespace axiom::Zobrist {

Key psq[PIECE_NB][SQUARE_NB];
Key enpassant[FILE_NB];
Key castling[CASTLING_RIGHT_NB];
Key side;

namespace {
class SplitMix64 {
    uint64_t x;
public:
    constexpr explicit SplitMix64(uint64_t seed) : x(seed) {}
    uint64_t next() {
        uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
};
} // namespace

void init() {
    static bool initialized = false;
    if (initialized) return;
    initialized = true;

    SplitMix64 rng(0x123456789ABCDEF0ULL);

    for (int pc = 0; pc < PIECE_NB; ++pc) {
        for (int sq = 0; sq < SQUARE_NB; ++sq) {
            psq[pc][sq] = (pc == NO_PIECE) ? 0ULL : rng.next();
        }
    }
    for (int f = 0; f < FILE_NB; ++f) {
        enpassant[f] = rng.next();
    }
    for (int cr = 0; cr < CASTLING_RIGHT_NB; ++cr) {
        castling[cr] = (cr == NO_CASTLING) ? 0ULL : rng.next();
    }
    side = rng.next();
}

} // namespace axiom::Zobrist
