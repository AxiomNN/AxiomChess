#pragma once

#include "types.hpp"
#include <bit>
#include <cassert>

namespace axiom {

constexpr Bitboard FileABB = 0x0101010101010101ULL;
constexpr Bitboard FileBBB = FileABB << 1;
constexpr Bitboard FileCBB = FileABB << 2;
constexpr Bitboard FileDBB = FileABB << 3;
constexpr Bitboard FileEBB = FileABB << 4;
constexpr Bitboard FileFBB = FileABB << 5;
constexpr Bitboard FileGBB = FileABB << 6;
constexpr Bitboard FileHBB = FileABB << 7;

constexpr Bitboard Rank1BB = 0xFFULL;
constexpr Bitboard Rank2BB = Rank1BB << (8 * 1);
constexpr Bitboard Rank3BB = Rank1BB << (8 * 2);
constexpr Bitboard Rank4BB = Rank1BB << (8 * 3);
constexpr Bitboard Rank5BB = Rank1BB << (8 * 4);
constexpr Bitboard Rank6BB = Rank1BB << (8 * 5);
constexpr Bitboard Rank7BB = Rank1BB << (8 * 6);
constexpr Bitboard Rank8BB = Rank1BB << (8 * 7);

constexpr Bitboard square_bb(Square s) {
    return 1ULL << s;
}

constexpr Bitboard file_bb(File f) {
    return FileABB << f;
}

constexpr Bitboard file_bb(Square s) {
    return file_bb(file_of(s));
}

constexpr Bitboard rank_bb(Rank r) {
    return Rank1BB << (8 * r);
}

constexpr Bitboard rank_bb(Square s) {
    return rank_bb(rank_of(s));
}

inline int popcount(Bitboard b) {
    return std::popcount(b);
}

inline Square lsb(Bitboard b) {
    assert(b != 0);
    return Square(std::countr_zero(b));
}

inline Square pop_lsb(Bitboard& b) {
    const Square s = lsb(b);
    b &= b - 1;
    return s;
}

constexpr bool more_than_one(Bitboard b) {
    return b & (b - 1);
}

template <Direction D>
constexpr Bitboard shift(Bitboard b) {
    if constexpr (D == NORTH) return b << 8;
    else if constexpr (D == SOUTH) return b >> 8;
    else if constexpr (D == NORTH + NORTH) return b << 16;
    else if constexpr (D == SOUTH + SOUTH) return b >> 16;
    else if constexpr (D == EAST) return (b & ~FileHBB) << 1;
    else if constexpr (D == WEST) return (b & ~FileABB) >> 1;
    else if constexpr (D == NORTH_EAST) return (b & ~FileHBB) << 9;
    else if constexpr (D == NORTH_WEST) return (b & ~FileABB) << 7;
    else if constexpr (D == SOUTH_EAST) return (b & ~FileHBB) >> 7;
    else if constexpr (D == SOUTH_WEST) return (b & ~FileABB) >> 9;
    else return 0;
}

template <Color C>
constexpr Bitboard pawn_attacks_bb(Bitboard b) {
    return C == WHITE ? (shift<NORTH_WEST>(b) | shift<NORTH_EAST>(b))
                      : (shift<SOUTH_WEST>(b) | shift<SOUTH_EAST>(b));
}

struct Magic {
    Bitboard mask;
    Bitboard magic;
    Bitboard* attacks;
    unsigned shift;

    unsigned index(Bitboard occupied) const {
        return unsigned(((occupied & mask) * magic) >> shift);
    }
};

extern Bitboard PseudoAttacks[PIECE_TYPE_NB][SQUARE_NB];
extern Bitboard PawnAttacks[COLOR_NB][SQUARE_NB];
extern Bitboard BetweenBB[SQUARE_NB][SQUARE_NB];
extern Bitboard LineBB[SQUARE_NB][SQUARE_NB];

extern Magic RookMagics[SQUARE_NB];
extern Magic BishopMagics[SQUARE_NB];

namespace Bitboards {
void init();
}

inline Bitboard pawn_attacks(Color c, Square s) {
    return PawnAttacks[c][s];
}

template <PieceType Pt>
inline Bitboard attacks_bb(Square s) {
    assert(Pt != PAWN);
    return PseudoAttacks[Pt][s];
}

template <PieceType Pt>
inline Bitboard attacks_bb(Square s, Bitboard occupied) {
    if constexpr (Pt == BISHOP) {
        return BishopMagics[s].attacks[BishopMagics[s].index(occupied)];
    } else if constexpr (Pt == ROOK) {
        return RookMagics[s].attacks[RookMagics[s].index(occupied)];
    } else if constexpr (Pt == QUEEN) {
        return attacks_bb<BISHOP>(s, occupied) | attacks_bb<ROOK>(s, occupied);
    } else {
        return PseudoAttacks[Pt][s];
    }
}

inline Bitboard attacks_bb(PieceType pt, Square s, Bitboard occupied) {
    switch (pt) {
        case BISHOP: return attacks_bb<BISHOP>(s, occupied);
        case ROOK:   return attacks_bb<ROOK>(s, occupied);
        case QUEEN:  return attacks_bb<QUEEN>(s, occupied);
        default:     return PseudoAttacks[pt][s];
    }
}

inline Bitboard between_bb(Square s1, Square s2) {
    return BetweenBB[s1][s2];
}

inline Bitboard line_bb(Square s1, Square s2) {
    return LineBB[s1][s2];
}

inline bool aligned(Square s1, Square s2, Square s3) {
    return (LineBB[s1][s2] & square_bb(s3)) != 0;
}

} // namespace axiom
