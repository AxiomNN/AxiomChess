#pragma once

#include "bitboard.hpp"
#include "types.hpp"
#include <string>

namespace axiom {

struct StateInfo {
    Key key{0};
    int castlingRights{NO_CASTLING};
    Square epSquare{SQ_NONE};
    int rule50{0};
    int pliesFromNull{0};
    Piece capturedPiece{NO_PIECE};
    Bitboard checkersBB{0};
    Bitboard blockersForKing[COLOR_NB]{0, 0};
    Bitboard pinners[COLOR_NB]{0, 0};
    Bitboard checkSquares[PIECE_TYPE_NB]{};
    StateInfo* previous{nullptr};
};

class Position {
public:
    Position() = default;

    void set(const std::string& fen, StateInfo* si);
    std::string fen() const;

    // Bitboard accessors
    Bitboard pieces(PieceType pt = ALL_PIECES) const { return byTypeBB_[pt]; }
    template <typename... PieceTypes>
    Bitboard pieces(PieceType pt, PieceTypes... pts) const {
        return byTypeBB_[pt] | pieces(pts...);
    }
    Bitboard pieces(Color c) const { return byColorBB_[c]; }
    template <typename... PieceTypes>
    Bitboard pieces(Color c, PieceTypes... pts) const {
        return byColorBB_[c] & pieces(pts...);
    }

    Piece piece_on(Square s) const { return board_[s]; }
    bool empty(Square s) const { return board_[s] == NO_PIECE; }
    Square king_square(Color c) const { return lsb(pieces(c, KING)); }

    Color side_to_move() const { return sideToMove_; }
    Square ep_square() const { return st_->epSquare; }
    int castling_rights() const { return st_->castlingRights; }
    bool can_castle(CastlingRights cr) const { return (st_->castlingRights & cr) != 0; }
    int rule50_count() const { return st_->rule50; }
    int game_ply() const { return gamePly_; }
    Key key() const { return st_->key; }

    Bitboard checkers() const { return st_->checkersBB; }
    Bitboard blockers_for_king(Color c) const { return st_->blockersForKing[c]; }
    Bitboard pinners(Color c) const { return st_->pinners[c]; }
    Bitboard check_squares(PieceType pt) const { return st_->checkSquares[pt]; }

    Bitboard attackers_to(Square s, Bitboard occupied) const;
    Bitboard attackers_to(Square s) const { return attackers_to(s, pieces()); }
    Bitboard slider_blockers(Bitboard sliders, Square s, Bitboard& pinners) const;

    bool is_legal(Move m) const;
    bool gives_check(Move m) const;
    bool is_capture(Move m) const {
        return (!empty(m.to_sq()) && m.type_of() != CASTLING) || m.type_of() == EN_PASSANT;
    }

    void do_move(Move m, StateInfo& newSt);
    void undo_move(Move m);
    void do_null_move(StateInfo& newSt);
    void undo_null_move();
    void relink_state(StateInfo* si) { st_ = si; }
    const StateInfo* state_ptr() const { return st_; }

private:
    void put_piece(Piece pc, Square s);
    void remove_piece(Square s);
    void move_piece(Square from, Square to);
    void set_state(StateInfo* si);
    void set_check_info(StateInfo* si) const;

    Piece board_[SQUARE_NB]{};
    Bitboard byTypeBB_[PIECE_TYPE_NB]{};
    Bitboard byColorBB_[COLOR_NB]{};
    Color sideToMove_{WHITE};
    int gamePly_{0};
    StateInfo* st_{nullptr};
};

} // namespace axiom
