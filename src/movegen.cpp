#include "movegen.hpp"

namespace axiom {

namespace {

template <Direction D>
void make_promotions(MoveList& list, Square to) {
    Square from = to - D;
    list.push(Move::make<PROMOTION>(from, to, QUEEN));
    list.push(Move::make<PROMOTION>(from, to, ROOK));
    list.push(Move::make<PROMOTION>(from, to, BISHOP));
    list.push(Move::make<PROMOTION>(from, to, KNIGHT));
}

template <Color Us, GenType Type>
void generate_pawn_moves(const Position& pos, MoveList& list, Bitboard target) {
    constexpr Color Them = ~Us;
    constexpr Bitboard TRank7BB = (Us == WHITE ? Rank7BB : Rank2BB);
    constexpr Bitboard TRank3BB = (Us == WHITE ? Rank3BB : Rank6BB);
    constexpr Direction Up = pawn_push(Us);
    constexpr Direction UpRight = (Us == WHITE ? NORTH_EAST : SOUTH_WEST);
    constexpr Direction UpLeft  = (Us == WHITE ? NORTH_WEST : SOUTH_EAST);

    Bitboard emptySquares = ~pos.pieces();
    Bitboard enemies = (Type == EVASIONS) ? pos.checkers() : pos.pieces(Them);

    Bitboard pawnsOn7    = pos.pieces(Us, PAWN) & TRank7BB;
    Bitboard pawnsNotOn7 = pos.pieces(Us, PAWN) & ~TRank7BB;

    // Single and double pushes
    if constexpr (Type != CAPTURES) {
        Bitboard b1 = shift<Up>(pawnsNotOn7) & emptySquares;
        Bitboard b2 = shift<Up>(b1 & TRank3BB) & emptySquares;

        if constexpr (Type == EVASIONS) {
            b1 &= target;
            b2 &= target;
        }

        while (b1) {
            Square to = pop_lsb(b1);
            list.push(Move::make(to - Up, to));
        }
        while (b2) {
            Square to = pop_lsb(b2);
            list.push(Move::make(to - Up - Up, to));
        }
    }

    // Promotions
    if (pawnsOn7) {
        Bitboard b1 = shift<UpRight>(pawnsOn7) & enemies;
        Bitboard b2 = shift<UpLeft>(pawnsOn7) & enemies;
        Bitboard b3 = shift<Up>(pawnsOn7) & emptySquares;

        if constexpr (Type == EVASIONS) {
            b3 &= target;
        }

        while (b1) make_promotions<UpRight>(list, pop_lsb(b1));
        while (b2) make_promotions<UpLeft>(list, pop_lsb(b2));
        while (b3) make_promotions<Up>(list, pop_lsb(b3));
    }

    // Captures and En Passant
    if constexpr (Type != QUIETS) {
        Bitboard b1 = shift<UpRight>(pawnsNotOn7) & enemies;
        Bitboard b2 = shift<UpLeft>(pawnsNotOn7) & enemies;

        while (b1) {
            Square to = pop_lsb(b1);
            list.push(Move::make(to - UpRight, to));
        }
        while (b2) {
            Square to = pop_lsb(b2);
            list.push(Move::make(to - UpLeft, to));
        }

        if (pos.ep_square() != SQ_NONE) {
            if constexpr (Type == EVASIONS) {
                if (!(target & (square_bb(pos.ep_square()) | square_bb(pos.ep_square() - Up)))) {
                    return;
                }
            }
            Bitboard b = pawnsNotOn7 & pawn_attacks(Them, pos.ep_square());
            while (b) {
                Square from = pop_lsb(b);
                list.push(Move::make<EN_PASSANT>(from, pos.ep_square()));
            }
        }
    }
}

template <PieceType Pt>
void generate_piece_moves(const Position& pos, MoveList& list, Color us, Bitboard target) {
    Bitboard bb = pos.pieces(us, Pt);
    Bitboard occupied = pos.pieces();
    while (bb) {
        Square from = pop_lsb(bb);
        Bitboard b = attacks_bb<Pt>(from, occupied) & target;
        while (b) {
            list.push(Move::make(from, pop_lsb(b)));
        }
    }
}

template <Color Us, GenType Type>
void generate_all(const Position& pos, MoveList& list) {
    const Square ksq = pos.king_square(Us);
    Bitboard target = 0;

    bool doubleCheck = false;
    if constexpr (Type == EVASIONS) {
        doubleCheck = more_than_one(pos.checkers());
    }
    if (!doubleCheck) {
        if constexpr (Type == EVASIONS) {
            target = between_bb(ksq, lsb(pos.checkers())) | pos.checkers();
        } else if constexpr (Type == NON_EVASIONS) {
            target = ~pos.pieces(Us);
        } else if constexpr (Type == CAPTURES) {
            target = pos.pieces(~Us);
        } else {
            target = ~pos.pieces();
        }

        generate_pawn_moves<Us, Type>(pos, list, target);
        generate_piece_moves<KNIGHT>(pos, list, Us, target);
        generate_piece_moves<BISHOP>(pos, list, Us, target);
        generate_piece_moves<ROOK>(pos, list, Us, target);
        generate_piece_moves<QUEEN>(pos, list, Us, target);
    }

    // King moves
    Bitboard kingTarget = (Type == EVASIONS) ? ~pos.pieces(Us) : target;
    Bitboard b = attacks_bb<KING>(ksq) & kingTarget;
    while (b) {
        list.push(Move::make(ksq, pop_lsb(b)));
    }

    // Castling
    if constexpr (Type == QUIETS || Type == NON_EVASIONS) {
        if (!pos.checkers()) {
            constexpr CastlingRights OO  = (Us == WHITE ? WHITE_OO : BLACK_OO);
            constexpr CastlingRights OOO = (Us == WHITE ? WHITE_OOO : BLACK_OOO);
            constexpr Rank R = (Us == WHITE ? RANK_1 : RANK_8);

            if (pos.can_castle(OO)) {
                Bitboard path = square_bb(make_square(FILE_F, R)) | square_bb(make_square(FILE_G, R));
                if (!(pos.pieces() & path)) {
                    list.push(Move::make<CASTLING>(ksq, make_square(FILE_G, R)));
                }
            }
            if (pos.can_castle(OOO)) {
                Bitboard path = square_bb(make_square(FILE_B, R))
                              | square_bb(make_square(FILE_C, R))
                              | square_bb(make_square(FILE_D, R));
                if (!(pos.pieces() & path)) {
                    list.push(Move::make<CASTLING>(ksq, make_square(FILE_C, R)));
                }
            }
        }
    }
}

} // namespace

void generate_moves(const Position& pos, MoveList& list, GenType type) {
    list.size = 0;

    if (type == LEGAL) {
        MoveList pseudo;
        if (pos.checkers()) {
            if (pos.side_to_move() == WHITE) generate_all<WHITE, EVASIONS>(pos, pseudo);
            else                             generate_all<BLACK, EVASIONS>(pos, pseudo);
        } else {
            if (pos.side_to_move() == WHITE) generate_all<WHITE, NON_EVASIONS>(pos, pseudo);
            else                             generate_all<BLACK, NON_EVASIONS>(pos, pseudo);
        }

        for (Move m : pseudo) {
            if (pos.is_legal(m)) {
                list.push(m);
            }
        }
        return;
    }

    if (pos.side_to_move() == WHITE) {
        switch (type) {
            case CAPTURES:     generate_all<WHITE, CAPTURES>(pos, list); break;
            case QUIETS:       generate_all<WHITE, QUIETS>(pos, list); break;
            case NON_EVASIONS: generate_all<WHITE, NON_EVASIONS>(pos, list); break;
            case EVASIONS:     generate_all<WHITE, EVASIONS>(pos, list); break;
            default: break;
        }
    } else {
        switch (type) {
            case CAPTURES:     generate_all<BLACK, CAPTURES>(pos, list); break;
            case QUIETS:       generate_all<BLACK, QUIETS>(pos, list); break;
            case NON_EVASIONS: generate_all<BLACK, NON_EVASIONS>(pos, list); break;
            case EVASIONS:     generate_all<BLACK, EVASIONS>(pos, list); break;
            default: break;
        }
    }
}

} // namespace axiom
