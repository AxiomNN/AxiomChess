#include "bitboard.hpp"
#include <algorithm>
#include <cmath>
#include <vector>

namespace axiom {

Bitboard PseudoAttacks[PIECE_TYPE_NB][SQUARE_NB];
Bitboard PawnAttacks[COLOR_NB][SQUARE_NB];
Bitboard BetweenBB[SQUARE_NB][SQUARE_NB];
Bitboard LineBB[SQUARE_NB][SQUARE_NB];

Magic RookMagics[SQUARE_NB];
Magic BishopMagics[SQUARE_NB];

namespace {

Bitboard RookTable[0x19000];
Bitboard BishopTable[0x1480];

class PRNG {
    uint64_t s;
public:
    constexpr explicit PRNG(uint64_t seed) : s(seed) {}
    uint64_t rand64() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return s * 2685821657736338717ULL;
    }
    uint64_t sparse_rand64() {
        return rand64() & rand64() & rand64();
    }
};

Bitboard sliding_attack(PieceType pt, Square sq, Bitboard occupied) {
    Bitboard attacks = 0;
    const Direction rook_dirs[4]   = { NORTH, SOUTH, EAST, WEST };
    const Direction bishop_dirs[4] = { NORTH_EAST, SOUTH_EAST, SOUTH_WEST, NORTH_WEST };
    const Direction* dirs = (pt == ROOK) ? rook_dirs : bishop_dirs;

    for (int d = 0; d < 4; ++d) {
        Square s = sq;
        while (true) {
            File f = file_of(s);
            Rank r = rank_of(s);
            if ((dirs[d] == EAST || dirs[d] == NORTH_EAST || dirs[d] == SOUTH_EAST) && f == FILE_H) break;
            if ((dirs[d] == WEST || dirs[d] == NORTH_WEST || dirs[d] == SOUTH_WEST) && f == FILE_A) break;
            if ((dirs[d] == NORTH || dirs[d] == NORTH_EAST || dirs[d] == NORTH_WEST) && r == RANK_8) break;
            if ((dirs[d] == SOUTH || dirs[d] == SOUTH_EAST || dirs[d] == SOUTH_WEST) && r == RANK_1) break;
            s = s + dirs[d];
            attacks |= square_bb(s);
            if (occupied & square_bb(s)) break;
        }
    }
    return attacks;
}

void init_magics(PieceType pt, Bitboard table[], Magic magics[]) {
    static constexpr int seeds[8] = { 728, 10316, 55013, 32803, 12281, 15100, 16645, 255 };
    Bitboard occupancy[4096];
    Bitboard reference[4096];
    int epoch[4096] = {};
    int cnt = 0;
    int size = 0;

    for (Square s = SQ_A1; s <= SQ_H8; s = Square(s + 1)) {
        Bitboard edges = ((Rank1BB | Rank8BB) & ~rank_bb(s)) | ((FileABB | FileHBB) & ~file_bb(s));
        Magic& m = magics[s];
        m.mask = sliding_attack(pt, s, 0) & ~edges;
        m.shift = 64 - popcount(m.mask);
        m.attacks = (s == SQ_A1) ? table : magics[s - 1].attacks + size;

        Bitboard b = 0;
        size = 0;
        do {
            occupancy[size] = b;
            reference[size] = sliding_attack(pt, s, b);
            size++;
            b = (b - m.mask) & m.mask;
        } while (b);

        PRNG rng(seeds[rank_of(s)]);
        for (int i = 0; i < size;) {
            for (m.magic = 0; popcount((m.magic * m.mask) >> 56) < 6;) {
                m.magic = rng.sparse_rand64();
            }
            for (++cnt, i = 0; i < size; ++i) {
                unsigned idx = m.index(occupancy[i]);
                if (epoch[idx] < cnt) {
                    epoch[idx] = cnt;
                    m.attacks[idx] = reference[i];
                } else if (m.attacks[idx] != reference[i]) {
                    break;
                }
            }
        }
    }
}

int distance_sq(Square s1, Square s2) {
    return std::max(std::abs(file_of(s1) - file_of(s2)), std::abs(rank_of(s1) - rank_of(s2)));
}

} // namespace

namespace Bitboards {

void init() {
    static bool initialized = false;
    if (initialized) return;
    initialized = true;

    for (Square s = SQ_A1; s <= SQ_H8; s = Square(s + 1)) {
        Bitboard b = square_bb(s);
        PawnAttacks[WHITE][s] = pawn_attacks_bb<WHITE>(b);
        PawnAttacks[BLACK][s] = pawn_attacks_bb<BLACK>(b);

        // King attacks
        Bitboard k = shift<EAST>(b) | shift<WEST>(b);
        Bitboard kb = b | k;
        k |= shift<NORTH>(kb) | shift<SOUTH>(kb);
        PseudoAttacks[KING][s] = k;

        // Knight attacks
        Bitboard n = 0;
        for (int step : { -17, -15, -10, -6, 6, 10, 15, 17 }) {
            int to = int(s) + step;
            if (to >= 0 && to < 64 && distance_sq(s, Square(to)) <= 2) {
                n |= square_bb(Square(to));
            }
        }
        PseudoAttacks[KNIGHT][s] = n;
    }

    init_magics(ROOK, RookTable, RookMagics);
    init_magics(BISHOP, BishopTable, BishopMagics);

    for (Square s1 = SQ_A1; s1 <= SQ_H8; s1 = Square(s1 + 1)) {
        PseudoAttacks[BISHOP][s1] = attacks_bb<BISHOP>(s1, 0);
        PseudoAttacks[ROOK][s1]   = attacks_bb<ROOK>(s1, 0);
        PseudoAttacks[QUEEN][s1]  = PseudoAttacks[BISHOP][s1] | PseudoAttacks[ROOK][s1];

        for (Square s2 = SQ_A1; s2 <= SQ_H8; s2 = Square(s2 + 1)) {
            BetweenBB[s1][s2] = 0;
            LineBB[s1][s2] = 0;
            if (s1 == s2) continue;

            for (PieceType pt : { BISHOP, ROOK }) {
                if (PseudoAttacks[pt][s1] & square_bb(s2)) {
                    LineBB[s1][s2] = (attacks_bb(pt, s1, 0) & attacks_bb(pt, s2, 0)) | square_bb(s1) | square_bb(s2);
                    BetweenBB[s1][s2] = attacks_bb(pt, s1, square_bb(s2)) & attacks_bb(pt, s2, square_bb(s1));
                    break;
                }
            }
        }
    }
}

} // namespace Bitboards
} // namespace axiom
