#include "tactical.hpp"
#include "movegen.hpp"
#include <algorithm>

namespace axiom {

namespace {

PieceType min_attacker(const Position& pos, Square sq, Color stm, Bitboard& occupied, Bitboard& attackers) {
    for (PieceType pt = PAWN; pt <= KING; pt = PieceType(pt + 1)) {
        Bitboard bb = attackers & pos.pieces(stm, pt);
        if (bb) {
            Square from = lsb(bb);
            occupied ^= square_bb(from);
            if (pt == PAWN || pt == BISHOP || pt == QUEEN) {
                attackers |= attacks_bb<BISHOP>(sq, occupied) & pos.pieces(BISHOP, QUEEN);
            }
            if (pt == ROOK || pt == QUEEN) {
                attackers |= attacks_bb<ROOK>(sq, occupied) & pos.pieces(ROOK, QUEEN);
            }
            attackers &= occupied;
            return pt;
        }
    }
    return NO_PIECE_TYPE;
}

int non_pawn_material(const Position& pos, Color c) {
    return popcount(pos.pieces(c, KNIGHT)) * TacticalPieceValue[KNIGHT]
         + popcount(pos.pieces(c, BISHOP)) * TacticalPieceValue[BISHOP]
         + popcount(pos.pieces(c, ROOK))   * TacticalPieceValue[ROOK]
         + popcount(pos.pieces(c, QUEEN))  * TacticalPieceValue[QUEEN];
}

} // namespace

int see_value(const Position& pos, Move m) {
    if (m.type_of() == CASTLING) return 0;

    Square from = m.from_sq();
    Square to = m.to_sq();
    Color stm = pos.side_to_move();

    int gain[32];
    int d = 0;

    PieceType nextVictim = (m.type_of() == PROMOTION) ? m.promotion_type() : type_of(pos.piece_on(from));
    Bitboard occupied = pos.pieces() ^ square_bb(from);

    if (m.type_of() == EN_PASSANT) {
        Square capsq = to - pawn_push(stm);
        occupied ^= square_bb(capsq);
        gain[0] = TacticalPieceValue[PAWN];
    } else {
        gain[0] = TacticalPieceValue[type_of(pos.piece_on(to))];
    }

    if (m.type_of() == PROMOTION) {
        gain[0] += TacticalPieceValue[m.promotion_type()] - TacticalPieceValue[PAWN];
    }

    Bitboard attackers = pos.attackers_to(to, occupied) & occupied;
    Color side = ~stm;

    while (true) {
        ++d;
        gain[d] = TacticalPieceValue[nextVictim] - gain[d - 1];
        if (std::max(-gain[d - 1], gain[d]) < 0) {
            break;
        }
        nextVictim = min_attacker(pos, to, side, occupied, attackers);
        if (nextVictim == NO_PIECE_TYPE) {
            break;
        }
        side = ~side;
    }

    while (--d > 0) {
        gain[d - 1] = -std::max(-gain[d - 1], gain[d]);
    }
    return gain[0];
}

bool see_ge(const Position& pos, Move m, int threshold) {
    return see_value(pos, m) >= threshold;
}

int mvv_lva_score(const Position& pos, Move m) {
    PieceType victim = (m.type_of() == EN_PASSANT) ? PAWN : type_of(pos.piece_on(m.to_sq()));
    PieceType aggressor = type_of(pos.piece_on(m.from_sq()));
    int score = TacticalPieceValue[victim] * 10 - TacticalPieceValue[aggressor];
    if (m.type_of() == PROMOTION) {
        score += TacticalPieceValue[m.promotion_type()];
    }
    return score;
}

bool is_discovered_check(const Position& pos, Move m) {
    Color them = ~pos.side_to_move();
    Square from = m.from_sq();
    if (!(pos.blockers_for_king(them) & square_bb(from))) {
        return false;
    }
    return !aligned(from, m.to_sq(), pos.king_square(them));
}

bool is_tempo_gain(const Position& pos, Move m) {
    if (pos.is_capture(m) || m.type_of() == CASTLING) return false;

    Color us = pos.side_to_move();
    Color them = ~us;
    Square from = m.from_sq();
    Square to = m.to_sq();
    PieceType pt = (m.type_of() == PROMOTION) ? m.promotion_type() : type_of(pos.piece_on(from));
    if (pt == KING) return false;

    // Must not hang the moving piece for free
    if (!see_ge(pos, m, 0)) return false;

    Bitboard occupiedAfter = (pos.pieces() ^ square_bb(from)) | square_bb(to);
    Bitboard newAttacks = (pt == PAWN)
        ? pawn_attacks(us, to)
        : attacks_bb(pt, to, occupiedAfter);

    // Exclude enemy king (checks are handled by categories 1 and 2)
    Bitboard targets = newAttacks & (pos.pieces(them) ^ pos.pieces(them, KING));
    if (!targets) return false;

    int myVal = TacticalPieceValue[pt];
    while (targets) {
        Square targetSq = pop_lsb(targets);
        PieceType targetPt = type_of(pos.piece_on(targetSq));
        if (TacticalPieceValue[targetPt] > myVal) {
            return true;
        }
        // Threatening an undefended enemy piece
        Bitboard defenders = pos.attackers_to(targetSq, occupiedAfter) & pos.pieces(them);
        if (!defenders) {
            return true;
        }
    }
    return false;
}

int tactical_static_eval(const Position& pos) {
    int score = 0;
    for (PieceType pt = PAWN; pt <= QUEEN; pt = PieceType(pt + 1)) {
        score += popcount(pos.pieces(WHITE, pt)) * TacticalPieceValue[pt];
        score -= popcount(pos.pieces(BLACK, pt)) * TacticalPieceValue[pt];
    }

    // Light positional tie-breaker for pawns & centralization (useful in endgames / Zugzwang)
    Bitboard wp = pos.pieces(WHITE, PAWN);
    while (wp) {
        Square s = pop_lsb(wp);
        score += rank_of(s) * 5;
    }
    Bitboard bp = pos.pieces(BLACK, PAWN);
    while (bp) {
        Square s = pop_lsb(bp);
        score -= (7 - rank_of(s)) * 5;
    }

    return (pos.side_to_move() == WHITE) ? score : -score;
}

bool is_zugzwang(Position& pos) {
    Color us = pos.side_to_move();
    // Endgame Gate: Zugzwang is primarily relevant in low-material endgames
    if (non_pawn_material(pos, us) > TacticalPieceValue[ROOK]) {
        return false;
    }
    if (pos.checkers()) {
        return false;
    }

    MoveList list;
    generate_moves(pos, list, LEGAL);
    if (list.size == 0 || list.size > 10) {
        return false;
    }

    int staticNow = tactical_static_eval(pos);
    StateInfo st;
    for (Move m : list) {
        pos.do_move(m, st);
        int evalAfter = -tactical_static_eval(pos);
        pos.undo_move(m);
        // If any legal move maintains or improves the static evaluation (and doesn't lose material via SEE)
        if (evalAfter >= staticNow && see_ge(pos, m, 0)) {
            return false;
        }
    }
    return true;
}

void generate_tactical_moves(Position& pos, TacticalMoveList& out, int tacticalPly) {
    out.size = 0;
    if (tacticalPly >= MAX_TACTICAL_PLY) {
        return;
    }

    MoveList legal;
    generate_moves(pos, legal, LEGAL);

    for (Move m : legal) {
        bool cap = pos.is_capture(m);
        bool chk = pos.gives_check(m);
        bool disc = chk && is_discovered_check(pos, m);

        if (chk && (cap || disc)) {
            int sc = (cap ? mvv_lva_score(pos, m) : 5000) + (disc ? 2000 : 0);
            out.push(m, CAT1_CHECK_CAP_OR_DISC, sc);
        } else if (chk) {
            // Prune losing checks deeper in tactical search to avoid horizon explosion
            if (tacticalPly < 2 || see_ge(pos, m, 0)) {
                out.push(m, CAT2_SIMPLE_CHECK, see_value(pos, m));
            }
        } else if (cap || m.type_of() == PROMOTION) {
            int see = see_value(pos, m);
            if (see >= 0) {
                out.push(m, CAT3_CAPTURE, mvv_lva_score(pos, m) + see);
            }
        } else if (tacticalPly <= 1 && is_tempo_gain(pos, m)) {
            out.push(m, CAT4_TEMPO_GAIN, 100);
        }
    }

    std::sort(out.moves, out.moves + out.size, [](const TacticalMove& a, const TacticalMove& b) {
        if (a.category != b.category) {
            return a.category < b.category;
        }
        return a.score > b.score;
    });
}

bool is_quiet_position(Position& pos, int tacticalPly) {
    if (tacticalPly >= MAX_TACTICAL_PLY) {
        return true;
    }
    TacticalMoveList tmoves;
    generate_tactical_moves(pos, tmoves, tacticalPly);
    if (tmoves.size > 0) {
        return false;
    }
    return !is_zugzwang(pos);
}

int tactical_quiescence(Position& pos, int alpha, int beta, int tacticalPly, uint64_t& nodes, uint64_t nodeCap) {
    ++nodes;

    if (pos.rule50_count() >= 100) {
        return 0;
    }

    bool inCheck = (pos.checkers() != 0);
    int standPat = tactical_static_eval(pos);

    if (!inCheck) {
        if (standPat >= beta) {
            return beta;
        }
        if (standPat > alpha) {
            alpha = standPat;
        }
    }

    if (tacticalPly >= MAX_TACTICAL_PLY || (nodeCap > 0 && nodes >= nodeCap)) {
        return inCheck ? standPat : alpha;
    }

    // If in check, we must search all legal evasions to avoid missing mate/stalemate
    if (inCheck) {
        MoveList evasions;
        generate_moves(pos, evasions, LEGAL);
        if (evasions.size == 0) {
            return -29000 + tacticalPly;
        }

        StateInfo st;
        for (Move m : evasions) {
            if (nodeCap > 0 && nodes >= nodeCap) break;
            pos.do_move(m, st);
            int score = -tactical_quiescence(pos, -beta, -alpha, tacticalPly + 1, nodes, nodeCap);
            pos.undo_move(m);
            if (score >= beta) return beta;
            if (score > alpha) alpha = score;
        }
        return alpha;
    }

    TacticalMoveList tmoves;
    generate_tactical_moves(pos, tmoves, tacticalPly);

    // Quiet Position reached (no moves in categories 1-4)
    if (tmoves.size == 0) {
        // Category 5: Zugzwang check in endgames
        if (is_zugzwang(pos)) {
            MoveList legal;
            generate_moves(pos, legal, LEGAL);
            StateInfo st;
            int best = -30000;
            for (Move m : legal) {
                if (nodeCap > 0 && nodes >= nodeCap) break;
                pos.do_move(m, st);
                int score = -tactical_quiescence(pos, -beta, -alpha, tacticalPly + 1, nodes, nodeCap);
                pos.undo_move(m);
                if (score > best) best = score;
                if (score >= beta) return beta;
                if (score > alpha) alpha = score;
            }
            return best;
        }
        return standPat;
    }

    StateInfo st;
    for (int i = 0; i < tmoves.size; ++i) {
        if (nodeCap > 0 && nodes >= nodeCap) break;
        Move m = tmoves.moves[i].move;
        pos.do_move(m, st);
        int score = -tactical_quiescence(pos, -beta, -alpha, tacticalPly + 1, nodes, nodeCap);
        pos.undo_move(m);

        if (score >= beta) {
            return beta;
        }
        if (score > alpha) {
            alpha = score;
        }
    }

    return alpha;
}

} // namespace axiom
