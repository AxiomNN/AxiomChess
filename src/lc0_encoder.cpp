#include "lc0_encoder.hpp"
#include <algorithm>
#include <cassert>
#include <cstring>

namespace axiom {

namespace {

// Lookup table: [from_sq][to_sq][promo_idx (0=none/Q, 1=N, 2=B, 3=R)] -> [0..1857]
int PolicyLookup[SQUARE_NB][SQUARE_NB][4];

Square orient_square(Square s, Color stm, bool mirror = false) {
    int sq = (stm == WHITE) ? int(s) : (int(s) ^ 56);
    if (mirror) sq ^= 7;
    return Square(sq);
}

void write_bitboard_plane(float* plane, Bitboard bb, Color stm, bool mirror = false) {
    while (bb) {
        Square s = orient_square(pop_lsb(bb), stm, mirror);
        plane[s] = 1.0f;
    }
}

void fill_plane(float* plane, float val) {
    std::fill(plane, plane + LC0_PLANE_SIZE, val);
}

} // namespace

namespace Lc0Encoder {

void init() {
    static bool initialized = false;
    if (initialized) return;
    initialized = true;

    for (int f = 0; f < SQUARE_NB; ++f) {
        for (int t = 0; t < SQUARE_NB; ++t) {
            for (int p = 0; p < 4; ++p) {
                PolicyLookup[f][t][p] = -1;
            }
        }
    }

    int idx = 0;

    auto is_queen_or_knight = [](int from, int to) {
        if (from == to) return false;
        int fx = from & 7, fy = from >> 3;
        int tx = to & 7,   ty = to >> 3;
        int dx = std::abs(tx - fx);
        int dy = std::abs(ty - fy);
        if (dx == 0 || dy == 0 || dx == dy) return true;
        if ((dx == 1 && dy == 2) || (dx == 2 && dy == 1)) return true;
        return false;
    };

    // LC0 canonical policy order: (from 0..63, to 0..63) for queen/knight moves (1792 entries)
    for (int from = 0; from < SQUARE_NB; ++from) {
        for (int to = 0; to < SQUARE_NB; ++to) {
            if (is_queen_or_knight(from, to)) {
                PolicyLookup[from][to][0] = idx++;
            }
        }
    }

    // Pawn underpromotions from rank 7 to rank 8 (N=1, B=2, R=3) -> 66 entries
    for (int f = FILE_A; f <= FILE_H; ++f) {
        Square from = make_square(File(f), RANK_7);
        for (int df : { -1, 0, 1 }) {
            int tf = f + df;
            if (tf >= FILE_A && tf <= FILE_H) {
                Square to = make_square(File(tf), RANK_8);
                for (int p = 1; p <= 3; ++p) {
                    PolicyLookup[from][to][p] = idx++;
                }
            }
        }
    }

    assert(idx == LC0_POLICY_SIZE);
}

bool should_flip(const Position& pos, int inputFormat) {
    if (inputFormat < 3) return false;
    if (pos.castling_rights() != NO_CASTLING) return false;
    const Square ks = orient_square(pos.king_square(pos.side_to_move()), pos.side_to_move(), false);
    return file_of(ks) >= FILE_E;
}

int move_to_policy_index(Move m, Color stm, bool mirror) {
    Square from = orient_square(m.from_sq(), stm, mirror);
    Square to = orient_square(m.to_sq(), stm, mirror);
    int promoIdx = 0;
    if (m.type_of() == PROMOTION) {
        PieceType pt = m.promotion_type();
        if (pt == KNIGHT) promoIdx = 1;
        else if (pt == BISHOP) promoIdx = 2;
        else if (pt == ROOK) promoIdx = 3;
        // Queen promotion uses promoIdx = 0 (queen-like move)
    }
    return PolicyLookup[from][to][promoIdx];
}

void encode_position(const Position& pos,
                     const std::vector<const Position*>& history,
                     Lc0InputTensor& out,
                     int inputFormat) {
    out.fill(0.0f);
    Color us = pos.side_to_move();
    Color them = ~us;
    const bool mirror = should_flip(pos, inputFormat);

    int histCount = static_cast<int>(history.size());
    const Position* earliest = (histCount > 0) ? history.front() : &pos;
    const bool fillMissingHistory = (earliest->game_ply() > 0 || earliest->rule50_count() > 0);
    for (int h = 0; h < LC0_HISTORY_LEN; ++h) {
        const Position* hp = nullptr;
        bool isSynthetic = false;
        if (h == 0) {
            hp = &pos;
        } else if (histCount >= h) {
            hp = history[histCount - h];
        } else if (fillMissingHistory) {
            hp = earliest;
            isSynthetic = true;
        }
        if (!hp) break;

        int base = h * 13;
        for (PieceType pt = PAWN; pt <= KING; pt = PieceType(pt + 1)) {
            write_bitboard_plane(&out[(base + (pt - PAWN)) * 64], hp->pieces(us, pt), us, mirror);
        }
        for (PieceType pt = PAWN; pt <= KING; pt = PieceType(pt + 1)) {
            write_bitboard_plane(&out[(base + 6 + (pt - PAWN)) * 64], hp->pieces(them, pt), us, mirror);
        }
        // Plane base + 12: repetition flag (set if key matches an earlier real position)
        bool repeated = false;
        if (!isSynthetic) {
            for (int prev = h + 1; prev < LC0_HISTORY_LEN && histCount >= prev; ++prev) {
                if (history[histCount - prev]->key() == hp->key()) {
                    repeated = true;
                    break;
                }
            }
        }
        if (repeated) {
            fill_plane(&out[(base + 12) * 64], 1.0f);
        }
    }

    // Auxiliary planes 104..111
    CastlingRights usOOO  = (us == WHITE) ? WHITE_OOO : BLACK_OOO;
    CastlingRights usOO   = (us == WHITE) ? WHITE_OO  : BLACK_OO;
    CastlingRights thOOO  = (us == WHITE) ? BLACK_OOO : WHITE_OOO;
    CastlingRights thOO   = (us == WHITE) ? BLACK_OO  : WHITE_OO;

    if (inputFormat >= 2) {
        // Rook-square castling planes (standard chess rook squares)
        if (pos.can_castle(usOOO)) out[104 * 64 + SQ_A1] = 1.0f;
        if (pos.can_castle(usOO))  out[105 * 64 + SQ_H1] = 1.0f;
        if (pos.can_castle(thOOO)) out[106 * 64 + SQ_A8] = 1.0f;
        if (pos.can_castle(thOO))  out[107 * 64 + SQ_H8] = 1.0f;
        if (inputFormat == 2 && us == BLACK) {
            fill_plane(&out[108 * 64], 1.0f);
        }
    } else {
        if (pos.can_castle(usOOO)) fill_plane(&out[104 * 64], 1.0f);
        if (pos.can_castle(usOO))  fill_plane(&out[105 * 64], 1.0f);
        if (pos.can_castle(thOOO)) fill_plane(&out[106 * 64], 1.0f);
        if (pos.can_castle(thOO))  fill_plane(&out[107 * 64], 1.0f);
        if (us == BLACK)           fill_plane(&out[108 * 64], 1.0f);
    }

    fill_plane(&out[109 * 64], static_cast<float>(pos.rule50_count()) / 100.0f);
    // Plane 110 stays 0.0f
    fill_plane(&out[111 * 64], 1.0f);
}

void encode_single_position(const Position& pos, Lc0InputTensor& out, int inputFormat) {
    std::vector<const Position*> emptyHist;
    encode_position(pos, emptyHist, out, inputFormat);
}

} // namespace Lc0Encoder
} // namespace axiom
