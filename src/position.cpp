#include "position.hpp"
#include "zobrist.hpp"
#include <cstring>
#include <stdexcept>
#include <sstream>

namespace axiom {

namespace {
constexpr char PieceToChar[] = " PNBRQK  pnbrqk";
}

void Position::put_piece(Piece pc, Square s) {
    board_[s] = pc;
    Bitboard b = square_bb(s);
    byTypeBB_[ALL_PIECES] |= b;
    byTypeBB_[type_of(pc)] |= b;
    byColorBB_[color_of(pc)] |= b;
}

void Position::remove_piece(Square s) {
    Piece pc = board_[s];
    board_[s] = NO_PIECE;
    Bitboard b = square_bb(s);
    byTypeBB_[ALL_PIECES] ^= b;
    byTypeBB_[type_of(pc)] ^= b;
    byColorBB_[color_of(pc)] ^= b;
}

void Position::move_piece(Square from, Square to) {
    Piece pc = board_[from];
    Bitboard fromTo = square_bb(from) | square_bb(to);
    byTypeBB_[ALL_PIECES] ^= fromTo;
    byTypeBB_[type_of(pc)] ^= fromTo;
    byColorBB_[color_of(pc)] ^= fromTo;
    board_[from] = NO_PIECE;
    board_[to] = pc;
}

Bitboard Position::attackers_to(Square s, Bitboard occupied) const {
    return (pawn_attacks(BLACK, s) & pieces(WHITE, PAWN))
         | (pawn_attacks(WHITE, s) & pieces(BLACK, PAWN))
         | (attacks_bb<KNIGHT>(s) & pieces(KNIGHT))
         | (attacks_bb<ROOK>(s, occupied) & pieces(ROOK, QUEEN))
         | (attacks_bb<BISHOP>(s, occupied) & pieces(BISHOP, QUEEN))
         | (attacks_bb<KING>(s) & pieces(KING));
}

Bitboard Position::slider_blockers(Bitboard sliders, Square s, Bitboard& pinnersOut) const {
    Bitboard blockers = 0;
    pinnersOut = 0;

    Bitboard snipers = ((attacks_bb<ROOK>(s, 0) & pieces(ROOK, QUEEN))
                      | (attacks_bb<BISHOP>(s, 0) & pieces(BISHOP, QUEEN))) & sliders;
    Bitboard occupancy = pieces() ^ snipers;

    while (snipers) {
        Square sniperSq = pop_lsb(snipers);
        Bitboard b = between_bb(s, sniperSq) & occupancy;
        if (b && !more_than_one(b)) {
            blockers |= b;
            if (b & pieces(color_of(piece_on(s)))) {
                pinnersOut |= square_bb(sniperSq);
            }
        }
    }
    return blockers;
}

void Position::set_check_info(StateInfo* si) const {
    si->blockersForKing[WHITE] = slider_blockers(pieces(BLACK), king_square(WHITE), si->pinners[BLACK]);
    si->blockersForKing[BLACK] = slider_blockers(pieces(WHITE), king_square(BLACK), si->pinners[WHITE]);

    Square ksq = king_square(~sideToMove_);
    si->checkSquares[PAWN]   = pawn_attacks(~sideToMove_, ksq);
    si->checkSquares[KNIGHT] = attacks_bb<KNIGHT>(ksq);
    si->checkSquares[BISHOP] = attacks_bb<BISHOP>(ksq, pieces());
    si->checkSquares[ROOK]   = attacks_bb<ROOK>(ksq, pieces());
    si->checkSquares[QUEEN]  = si->checkSquares[BISHOP] | si->checkSquares[ROOK];
    si->checkSquares[KING]   = 0;
}

void Position::set_state(StateInfo* si) {
    si->key = 0;
    for (Square s = SQ_A1; s <= SQ_H8; s = Square(s + 1)) {
        if (!empty(s)) {
            si->key ^= Zobrist::psq[piece_on(s)][s];
        }
    }
    if (si->epSquare != SQ_NONE) {
        si->key ^= Zobrist::enpassant[file_of(si->epSquare)];
    }
    si->key ^= Zobrist::castling[si->castlingRights];
    if (sideToMove_ == BLACK) {
        si->key ^= Zobrist::side;
    }

    si->checkersBB = attackers_to(king_square(sideToMove_)) & pieces(~sideToMove_);
    set_check_info(si);
}

void Position::set(const std::string& fenStr, StateInfo* si) {
    std::memset(board_, 0, sizeof(board_));
    std::memset(byTypeBB_, 0, sizeof(byTypeBB_));
    std::memset(byColorBB_, 0, sizeof(byColorBB_));

    *si = StateInfo{};
    st_ = si;

    std::istringstream ss(fenStr);
    std::string boardPart, turnPart, castlingPart, epPart;
    int halfmove = 0, fullmove = 1;

    ss >> boardPart >> turnPart >> castlingPart >> epPart >> halfmove >> fullmove;

    Square sq = SQ_A8;
    for (char c : boardPart) {
        if (c == '/') {
            sq = Square(int(sq) - 16);
        } else if (c >= '1' && c <= '8') {
            sq = Square(int(sq) + (c - '0'));
        } else {
            const char* p = std::strchr(PieceToChar, c);
            if (!p || p[0] == ' ') {
                throw std::invalid_argument(std::string("Invalid FEN piece character: ") + c);
            }
            if (sq < SQ_A1 || sq > SQ_H8) {
                throw std::invalid_argument("Invalid FEN board placement");
            }
            put_piece(Piece(p - PieceToChar), sq);
            sq = Square(int(sq) + 1);
        }
    }
    if (sq != SQ_H1 + 1) {
        throw std::invalid_argument("Invalid FEN rank count");
    }

    if (popcount(pieces(WHITE, KING)) != 1 ||
        popcount(pieces(BLACK, KING)) != 1) {
        throw std::invalid_argument("Invalid FEN: each side must have exactly one king");
    }
    if (popcount(pieces(WHITE, PAWN)) > 8 ||
        popcount(pieces(BLACK, PAWN)) > 8) {
        throw std::invalid_argument("Invalid FEN: too many pawns");
    }

    sideToMove_ = (turnPart == "b") ? BLACK : WHITE;

    si->castlingRights = NO_CASTLING;
    if (castlingPart != "-") {
        for (char c : castlingPart) {
            if (c == 'K') si->castlingRights |= WHITE_OO;
            else if (c == 'Q') si->castlingRights |= WHITE_OOO;
            else if (c == 'k') si->castlingRights |= BLACK_OO;
            else if (c == 'q') si->castlingRights |= BLACK_OOO;
        }
    }

    auto has_piece = [&](Color c, PieceType pt, Square s) {
        return piece_on(s) == make_piece(c, pt);
    };
    if ((si->castlingRights & WHITE_OO) &&
        !(has_piece(WHITE, KING, SQ_E1) && has_piece(WHITE, ROOK, SQ_H1))) {
        throw std::invalid_argument("Invalid FEN: inconsistent white kingside castling rights");
    }
    if ((si->castlingRights & WHITE_OOO) &&
        !(has_piece(WHITE, KING, SQ_E1) && has_piece(WHITE, ROOK, SQ_A1))) {
        throw std::invalid_argument("Invalid FEN: inconsistent white queenside castling rights");
    }
    if ((si->castlingRights & BLACK_OO) &&
        !(has_piece(BLACK, KING, SQ_E8) && has_piece(BLACK, ROOK, SQ_H8))) {
        throw std::invalid_argument("Invalid FEN: inconsistent black kingside castling rights");
    }
    if ((si->castlingRights & BLACK_OOO) &&
        !(has_piece(BLACK, KING, SQ_E8) && has_piece(BLACK, ROOK, SQ_A8))) {
        throw std::invalid_argument("Invalid FEN: inconsistent black queenside castling rights");
    }

    if (epPart != "-" && epPart.size() == 2 &&
        epPart[0] >= 'a' && epPart[0] <= 'h' &&
        epPart[1] >= '1' && epPart[1] <= '8') {
        File f = File(epPart[0] - 'a');
        Rank r = Rank(epPart[1] - '1');
        si->epSquare = make_square(f, r);
    } else if (epPart != "-") {
        throw std::invalid_argument("Invalid FEN: malformed en-passant square");
    } else {
        si->epSquare = SQ_NONE;
    }

    if (si->epSquare != SQ_NONE) {
        const Rank r = rank_of(si->epSquare);
        const Color epOwner = ~sideToMove_;
        if ((sideToMove_ == WHITE && r != RANK_6) ||
            (sideToMove_ == BLACK && r != RANK_3)) {
            throw std::invalid_argument("Invalid FEN: en-passant square on wrong rank");
        }
        const Square behind = Square(static_cast<int>(si->epSquare) + pawn_push(epOwner));
        if (piece_on(behind) != make_piece(epOwner, PAWN)) {
            throw std::invalid_argument("Invalid FEN: en-passant square has no pawn behind it");
        }
    }

    if (attackers_to(king_square(~sideToMove_)) & pieces(sideToMove_, KING)) {
        throw std::invalid_argument("Invalid FEN: kings adjacent");
    }

    si->rule50 = halfmove;
    gamePly_ = std::max(2 * (fullmove - 1), 0) + (sideToMove_ == BLACK ? 1 : 0);

    set_state(si);
}

std::string Position::fen() const {
    std::ostringstream ss;
    for (int r = RANK_8; r >= RANK_1; --r) {
        int emptyCnt = 0;
        for (int f = FILE_A; f <= FILE_H; ++f) {
            Piece pc = piece_on(make_square(File(f), Rank(r)));
            if (pc == NO_PIECE) {
                ++emptyCnt;
            } else {
                if (emptyCnt) {
                    ss << emptyCnt;
                    emptyCnt = 0;
                }
                ss << PieceToChar[pc];
            }
        }
        if (emptyCnt) ss << emptyCnt;
        if (r > RANK_1) ss << '/';
    }

    ss << (sideToMove_ == WHITE ? " w " : " b ");

    if (st_->castlingRights == NO_CASTLING) {
        ss << '-';
    } else {
        if (st_->castlingRights & WHITE_OO)  ss << 'K';
        if (st_->castlingRights & WHITE_OOO) ss << 'Q';
        if (st_->castlingRights & BLACK_OO)  ss << 'k';
        if (st_->castlingRights & BLACK_OOO) ss << 'q';
    }

    ss << ' ';
    if (st_->epSquare == SQ_NONE) {
        ss << '-';
    } else {
        ss << square_to_string(st_->epSquare);
    }

    ss << ' ' << st_->rule50 << ' ' << (1 + (gamePly_ - (sideToMove_ == BLACK ? 1 : 0)) / 2);
    return ss.str();
}

bool Position::is_legal(Move m) const {
    Color us = sideToMove_;
    Square from = m.from_sq();
    Square to = m.to_sq();
    Square ksq = king_square(us);

    if (m.type_of() == EN_PASSANT) {
        Square capsq = to - pawn_push(us);
        Bitboard occupied = (pieces() ^ square_bb(from) ^ square_bb(capsq)) | square_bb(to);
        return !(attacks_bb<ROOK>(ksq, occupied) & pieces(~us, ROOK, QUEEN))
            && !(attacks_bb<BISHOP>(ksq, occupied) & pieces(~us, BISHOP, QUEEN));
    }

    if (m.type_of() == CASTLING) {
        // King destination and intermediate square are already checked in movegen,
        // verify here as well for completeness.
        Direction step = (to > from) ? WEST : EAST;
        for (Square s = to; s != from; s = s + step) {
            if (attackers_to(s) & pieces(~us)) {
                return false;
            }
        }
        return !(attackers_to(from) & pieces(~us));
    }

    if (type_of(piece_on(from)) == KING) {
        return !(attackers_to(to, pieces() ^ square_bb(from)) & pieces(~us));
    }

    return !(blockers_for_king(us) & square_bb(from)) || aligned(from, to, ksq);
}

bool Position::gives_check(Move m) const {
    Square from = m.from_sq();
    Square to = m.to_sq();
    PieceType pt = type_of(piece_on(from));

    if (check_squares(pt) & square_bb(to)) {
        return true;
    }

    if ((blockers_for_king(~sideToMove_) & square_bb(from))
        && !aligned(from, to, king_square(~sideToMove_))) {
        return true;
    }

    switch (m.type_of()) {
        case NORMAL:
            return false;
        case PROMOTION:
            return (attacks_bb(m.promotion_type(), to, pieces() ^ square_bb(from))
                  & square_bb(king_square(~sideToMove_))) != 0;
        case EN_PASSANT: {
            Square capsq = to - pawn_push(sideToMove_);
            Bitboard b = (pieces() ^ square_bb(from) ^ square_bb(capsq)) | square_bb(to);
            Square ksq = king_square(~sideToMove_);
            return ((attacks_bb<ROOK>(ksq, b) & pieces(sideToMove_, ROOK, QUEEN))
                  | (attacks_bb<BISHOP>(ksq, b) & pieces(sideToMove_, BISHOP, QUEEN))) != 0;
        }
        case CASTLING: {
            Square rto = (to > from) ? Square(to - 1) : Square(to + 1);
            return (check_squares(ROOK) & square_bb(rto)) != 0;
        }
    }
    return false;
}

void Position::do_move(Move m, StateInfo& newSt) {
    Key k = st_->key ^ Zobrist::side;

    std::memcpy(&newSt, st_, offsetof(StateInfo, checkersBB));
    newSt.previous = st_;
    st_ = &newSt;

    ++gamePly_;
    ++st_->rule50;
    ++st_->pliesFromNull;

    Color us = sideToMove_;
    Color them = ~us;
    Square from = m.from_sq();
    Square to = m.to_sq();
    Piece pc = piece_on(from);
    Piece captured = (m.type_of() == EN_PASSANT) ? make_piece(them, PAWN) : piece_on(to);

    if (m.type_of() == CASTLING) {
        bool kingSide = (to > from);
        Square rfrom = kingSide ? make_square(FILE_H, rank_of(from)) : make_square(FILE_A, rank_of(from));
        Square rto   = kingSide ? Square(to - 1) : Square(to + 1);
        Piece rook = make_piece(us, ROOK);

        remove_piece(from);
        remove_piece(rfrom);
        put_piece(pc, to);
        put_piece(rook, rto);

        k ^= Zobrist::psq[pc][from] ^ Zobrist::psq[pc][to];
        k ^= Zobrist::psq[rook][rfrom] ^ Zobrist::psq[rook][rto];
        captured = NO_PIECE;
    } else {
        if (captured != NO_PIECE) {
            Square capsq = to;
            if (m.type_of() == EN_PASSANT) {
                capsq = to - pawn_push(us);
            }
            remove_piece(capsq);
            k ^= Zobrist::psq[captured][capsq];
            st_->rule50 = 0;
        }

        move_piece(from, to);
        k ^= Zobrist::psq[pc][from] ^ Zobrist::psq[pc][to];

        if (m.type_of() == PROMOTION) {
            Piece promo = make_piece(us, m.promotion_type());
            remove_piece(to);
            put_piece(promo, to);
            k ^= Zobrist::psq[pc][to] ^ Zobrist::psq[promo][to];
        }
    }

    st_->capturedPiece = captured;

    if (st_->epSquare != SQ_NONE) {
        k ^= Zobrist::enpassant[file_of(st_->epSquare)];
        st_->epSquare = SQ_NONE;
    }

    if (type_of(pc) == PAWN) {
        st_->rule50 = 0;
        if ((int(to) ^ int(from)) == 16) {
            Square ep = to - pawn_push(us);
            if (pawn_attacks(us, ep) & pieces(them, PAWN)) {
                st_->epSquare = ep;
                k ^= Zobrist::enpassant[file_of(ep)];
            }
        }
    }

    // Update castling rights
    static constexpr int CastlingMask[SQUARE_NB] = {
        ~WHITE_OOO, 0, 0, 0, ~WHITE_CASTLING, 0, 0, ~WHITE_OO,
        0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0,
        ~BLACK_OOO, 0, 0, 0, ~BLACK_CASTLING, 0, 0, ~BLACK_OO
    };
    int maskFrom = CastlingMask[from] ? CastlingMask[from] : ~0;
    int maskTo   = CastlingMask[to]   ? CastlingMask[to]   : ~0;
    int newCastling = st_->castlingRights & maskFrom & maskTo;
    if (newCastling != st_->castlingRights) {
        k ^= Zobrist::castling[st_->castlingRights] ^ Zobrist::castling[newCastling];
        st_->castlingRights = newCastling;
    }

    st_->key = k;
    sideToMove_ = them;
    st_->checkersBB = attackers_to(king_square(them)) & pieces(us);
    set_check_info(st_);
}

void Position::undo_move(Move m) {
    sideToMove_ = ~sideToMove_;
    Color us = sideToMove_;
    Square from = m.from_sq();
    Square to = m.to_sq();
    Piece captured = st_->capturedPiece;

    if (m.type_of() == CASTLING) {
        bool kingSide = (to > from);
        Square rfrom = kingSide ? make_square(FILE_H, rank_of(from)) : make_square(FILE_A, rank_of(from));
        Square rto   = kingSide ? Square(to - 1) : Square(to + 1);
        Piece king = make_piece(us, KING);
        Piece rook = make_piece(us, ROOK);
        remove_piece(to);
        remove_piece(rto);
        put_piece(king, from);
        put_piece(rook, rfrom);
    } else {
        if (m.type_of() == PROMOTION) {
            remove_piece(to);
            put_piece(make_piece(us, PAWN), from);
        } else {
            move_piece(to, from);
        }

        if (captured != NO_PIECE) {
            Square capsq = (m.type_of() == EN_PASSANT) ? (to - pawn_push(us)) : to;
            put_piece(captured, capsq);
        }
    }

    st_ = st_->previous;
    --gamePly_;
}

void Position::do_null_move(StateInfo& newSt) {
    std::memcpy(&newSt, st_, offsetof(StateInfo, checkersBB));
    newSt.previous = st_;
    st_ = &newSt;

    if (st_->epSquare != SQ_NONE) {
        st_->key ^= Zobrist::enpassant[file_of(st_->epSquare)];
        st_->epSquare = SQ_NONE;
    }

    st_->key ^= Zobrist::side;
    ++st_->rule50;
    st_->pliesFromNull = 0;
    ++gamePly_;

    sideToMove_ = ~sideToMove_;
    st_->checkersBB = 0;
    set_check_info(st_);
}

void Position::undo_null_move() {
    st_ = st_->previous;
    sideToMove_ = ~sideToMove_;
    --gamePly_;
}

} // namespace axiom
