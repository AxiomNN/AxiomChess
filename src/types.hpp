#pragma once

#include <cstdint>
#include <string>

namespace axiom {

using Bitboard = uint64_t;
using Key = uint64_t;

enum Color : int {
    WHITE = 0,
    BLACK = 1,
    COLOR_NB = 2
};

constexpr Color operator~(Color c) {
    return Color(c ^ 1);
}

enum PieceType : int {
    NO_PIECE_TYPE = 0,
    PAWN = 1,
    KNIGHT = 2,
    BISHOP = 3,
    ROOK = 4,
    QUEEN = 5,
    KING = 6,
    ALL_PIECES = 0,
    PIECE_TYPE_NB = 7
};

enum Piece : int {
    NO_PIECE = 0,
    W_PAWN = 1, W_KNIGHT, W_BISHOP, W_ROOK, W_QUEEN, W_KING,
    B_PAWN = 9, B_KNIGHT, B_BISHOP, B_ROOK, B_QUEEN, B_KING,
    PIECE_NB = 16
};

constexpr Piece make_piece(Color c, PieceType pt) {
    return Piece((c << 3) | pt);
}

constexpr PieceType type_of(Piece pc) {
    return PieceType(pc & 7);
}

constexpr Color color_of(Piece pc) {
    return Color(pc >> 3);
}

enum Square : int {
    SQ_A1, SQ_B1, SQ_C1, SQ_D1, SQ_E1, SQ_F1, SQ_G1, SQ_H1,
    SQ_A2, SQ_B2, SQ_C2, SQ_D2, SQ_E2, SQ_F2, SQ_G2, SQ_H2,
    SQ_A3, SQ_B3, SQ_C3, SQ_D3, SQ_E3, SQ_F3, SQ_G3, SQ_H3,
    SQ_A4, SQ_B4, SQ_C4, SQ_D4, SQ_E4, SQ_F4, SQ_G4, SQ_H4,
    SQ_A5, SQ_B5, SQ_C5, SQ_D5, SQ_E5, SQ_F5, SQ_G5, SQ_H5,
    SQ_A6, SQ_B6, SQ_C6, SQ_D6, SQ_E6, SQ_F6, SQ_G6, SQ_H6,
    SQ_A7, SQ_B7, SQ_C7, SQ_D7, SQ_E7, SQ_F7, SQ_G7, SQ_H7,
    SQ_A8, SQ_B8, SQ_C8, SQ_D8, SQ_E8, SQ_F8, SQ_G8, SQ_H8,
    SQ_NONE = 64,
    SQUARE_NB = 64
};

enum File : int {
    FILE_A, FILE_B, FILE_C, FILE_D, FILE_E, FILE_F, FILE_G, FILE_H, FILE_NB
};

enum Rank : int {
    RANK_1, RANK_2, RANK_3, RANK_4, RANK_5, RANK_6, RANK_7, RANK_8, RANK_NB
};

enum Direction : int {
    NORTH = 8,
    EAST = 1,
    SOUTH = -NORTH,
    WEST = -EAST,
    NORTH_EAST = NORTH + EAST,
    SOUTH_EAST = SOUTH + EAST,
    SOUTH_WEST = SOUTH + WEST,
    NORTH_WEST = NORTH + WEST
};

constexpr Square make_square(File f, Rank r) {
    return Square((r << 3) | f);
}

constexpr File file_of(Square s) {
    return File(s & 7);
}

constexpr Rank rank_of(Square s) {
    return Rank(s >> 3);
}

constexpr Rank relative_rank(Color c, Rank r) {
    return Rank(r ^ (c * 7));
}

constexpr Rank relative_rank(Color c, Square s) {
    return relative_rank(c, rank_of(s));
}

constexpr Direction pawn_push(Color c) {
    return c == WHITE ? NORTH : SOUTH;
}

constexpr Square operator+(Square s, Direction d) {
    return Square(int(s) + int(d));
}

constexpr Square operator-(Square s, Direction d) {
    return Square(int(s) - int(d));
}

inline Square& operator+=(Square& s, Direction d) {
    return s = s + d;
}

enum CastlingRights : int {
    NO_CASTLING = 0,
    WHITE_OO = 1,
    WHITE_OOO = 2,
    BLACK_OO = 4,
    BLACK_OOO = 8,
    KING_SIDE = WHITE_OO | BLACK_OO,
    QUEEN_SIDE = WHITE_OOO | BLACK_OOO,
    WHITE_CASTLING = WHITE_OO | WHITE_OOO,
    BLACK_CASTLING = BLACK_OO | BLACK_OOO,
    ANY_CASTLING = WHITE_CASTLING | BLACK_CASTLING,
    CASTLING_RIGHT_NB = 16
};

enum MoveType : uint16_t {
    NORMAL = 0,
    PROMOTION = 1 << 14,
    EN_PASSANT = 2 << 14,
    CASTLING = 3 << 14
};

// 16-bit move encoding (Stockfish-style):
// bits  0.. 5: destination square (0..63)
// bits  6..11: origin square (0..63)
// bits 12..13: promotion piece type - 2 (0=Knight, 1=Bishop, 2=Rook, 3=Queen)
// bits 14..15: move type (0=Normal, 1=Promotion, 2=EnPassant, 3=Castling)
class Move {
public:
    Move() = default;
    constexpr explicit Move(uint16_t d) : data_(d) {}

    static constexpr Move make(Square from, Square to) {
        return Move(uint16_t((from << 6) | to));
    }

    template <MoveType T>
    static constexpr Move make(Square from, Square to, PieceType pt = KNIGHT) {
        return Move(uint16_t(T | ((pt - KNIGHT) << 12) | (from << 6) | to));
    }

    static constexpr Move none() { return Move(0); }

    constexpr Square from_sq() const { return Square((data_ >> 6) & 0x3F); }
    constexpr Square to_sq() const { return Square(data_ & 0x3F); }
    constexpr MoveType type_of() const { return MoveType(data_ & (3 << 14)); }
    constexpr PieceType promotion_type() const { return PieceType(((data_ >> 12) & 3) + KNIGHT); }
    constexpr uint16_t raw() const { return data_; }
    constexpr bool is_ok() const { return data_ != 0; }

    constexpr bool operator==(const Move& o) const { return data_ == o.data_; }
    constexpr bool operator!=(const Move& o) const { return data_ != o.data_; }

    std::string to_uci() const {
        if (data_ == 0) return "0000";
        Square from = from_sq();
        Square to = to_sq();
        std::string s;
        s += char('a' + file_of(from));
        s += char('1' + rank_of(from));
        s += char('a' + file_of(to));
        s += char('1' + rank_of(to));
        if (type_of() == PROMOTION) {
            constexpr char promo_chars[] = "nbrq";
            s += promo_chars[promotion_type() - KNIGHT];
        }
        return s;
    }

private:
    uint16_t data_{0};
};

inline std::string square_to_string(Square s) {
    return { char('a' + file_of(s)), char('1' + rank_of(s)) };
}

} // namespace axiom
