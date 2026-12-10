#include "lc0_encoder.hpp"
#include <algorithm>
#include <cassert>
#include <cstring>

namespace axiom {

namespace {

// Lookup table: [from_sq][to_sq][promo_idx (0=none/Q, 1=N, 2=B, 3=R)] -> [0..1857]
int PolicyLookup[SQUARE_NB][SQUARE_NB][4];

uint64_t reverse_bits_in_bytes(uint64_t v) {
    uint64_t r = 0;
    for (int i = 0; i < 8; ++i) {
        uint8_t b = static_cast<uint8_t>(v >> (i * 8));
        b = static_cast<uint8_t>(((b & 0xF0) >> 4) | ((b & 0x0F) << 4));
        b = static_cast<uint8_t>(((b & 0xCC) >> 2) | ((b & 0x33) << 2));
        b = static_cast<uint8_t>(((b & 0xAA) >> 1) | ((b & 0x55) << 1));
        r |= static_cast<uint64_t>(b) << (i * 8);
    }
    return r;
}

uint64_t reverse_bytes_in_bytes(uint64_t v) {
    return ((v & 0xFF00000000000000ULL) >> 56) |
           ((v & 0x00FF000000000000ULL) >> 40) |
           ((v & 0x0000FF0000000000ULL) >> 24) |
           ((v & 0x000000FF00000000ULL) >> 8)  |
           ((v & 0x00000000FF000000ULL) << 8)  |
           ((v & 0x0000000000FF0000ULL) << 24) |
           ((v & 0x000000000000FF00ULL) << 40) |
           ((v & 0x00000000000000FFULL) << 56);
}

uint64_t transpose_bits(uint64_t x) {
    uint64_t t1 = (x ^ (x >> 7)) & 0x00AA00AA00AA00AAULL;
    x = x ^ t1 ^ (t1 << 7);
    uint64_t t2 = (x ^ (x >> 14)) & 0x0000CCCC0000CCCCULL;
    x = x ^ t2 ^ (t2 << 14);
    uint64_t t3 = (x ^ (x >> 28)) & 0x00000000F0F0F0F0ULL;
    return x ^ t3 ^ (t3 << 28);
}

uint64_t anti_diagonal_transpose_bits(uint64_t x) {
    return reverse_bits_in_bytes(reverse_bytes_in_bytes(transpose_bits(x)));
}

uint64_t apply_transform_bb(EncoderTransform tr, uint64_t v) {
    if (tr.has(FlipTransform))      v = reverse_bits_in_bytes(v);
    if (tr.has(MirrorTransform))    v = reverse_bytes_in_bytes(v);
    if (tr.has(TransposeTransform)) v = anti_diagonal_transpose_bits(v);
    return v;
}

Square orient_square_plane(Square s, Color stm, EncoderTransform tr = {}) {
    int sq = (stm == WHITE) ? static_cast<int>(s)
                            : (static_cast<int>(s) ^ 56);

    if (!tr.empty()) {
        int f = sq & 7;
        int r = sq >> 3;

        if (tr.has(FlipTransform))   f ^= 7;
        if (tr.has(MirrorTransform)) r ^= 7;
        if (tr.has(TransposeTransform)) {
            const int nf = 7 - r;
            const int nr = 7 - f;
            f = nf;
            r = nr;
        }

        sq = (r << 3) | f;
    }
    return static_cast<Square>(sq);
}

Square orient_square_policy(Square s, Color stm, EncoderTransform tr = {}) {
    int sq = (stm == WHITE) ? static_cast<int>(s)
                            : (static_cast<int>(s) ^ 56);

    if (!tr.empty()) {
        int f = sq & 7;
        int r = sq >> 3;

        if ((tr.bits & (MirrorTransform | TransposeTransform)) != 0) r ^= 7;
        if ((tr.bits & (FlipTransform | TransposeTransform)) != 0)   f ^= 7;

        sq = (r << 3) | f;
    }
    return static_cast<Square>(sq);
}

Bitboard orient_bb(Bitboard bb, Color stm) {
    if (stm == WHITE) return bb;
    Bitboard out = 0;
    while (bb) out |= square_bb(Square(pop_lsb(bb) ^ 56));
    return out;
}

int compare_transposing(Bitboard oriented, EncoderTransform initial) {
    uint64_t v = apply_transform_bb(initial, oriented);
    uint64_t alt = anti_diagonal_transpose_bits(v);
    if (v < alt) return -1;
    if (v > alt) return 1;
    return 0;
}

bool has_prior_occurrence(const std::vector<const Position*>& seq,
                          int hidx,
                          const Position* hp) {
    if (hidx <= 0) return false;
    const Key k = hp->key();
    for (int j = 0; j < hidx; ++j) {
        if (seq[static_cast<size_t>(j)]->key() == k) return true;
    }
    return false;
}

void write_bitboard_plane(float* plane, Bitboard bb, Color stm, EncoderTransform tr = {}) {
    while (bb) {
        Square s = orient_square_plane(pop_lsb(bb), stm, tr);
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

EncoderTransform choose_transform(const Position& pos, int inputFormat) {
    EncoderTransform tr{};
    if (!is_canonical_format(inputFormat)) return tr;
    if (pos.castling_rights() != NO_CASTLING) return tr;

    const Color us = pos.side_to_move();
    const Bitboard ours   = orient_bb(pos.pieces(us), us);
    const Bitboard theirs = orient_bb(pos.pieces(~us), us);
    const Bitboard all    = ours | theirs;

    Bitboard ourKing = ours & orient_bb(pos.pieces(KING), us);
    if (ourKing & 0x0F0F0F0F0F0F0F0FULL) {
        tr.bits |= FlipTransform;
        ourKing = reverse_bits_in_bytes(ourKing);
    }

    if (orient_bb(pos.pieces(PAWN), us) != 0) {
        return tr;
    }

    if (ourKing & 0xFFFFFFFF00000000ULL) {
        tr.bits |= MirrorTransform;
        ourKing = reverse_bytes_in_bytes(ourKing);
    }

    if (ourKing & 0xE0C08000ULL) {
        tr.bits |= TransposeTransform;
        return tr;
    }

    if (ourKing & 0x10204080ULL) {
        const Bitboard orientedKnights = orient_bb(pos.pieces(KNIGHT), us);
        const Bitboard orientedBishops = orient_bb(pos.pieces(BISHOP), us);
        const Bitboard orientedRooks   = orient_bb(pos.pieces(ROOK), us);
        const Bitboard orientedQueens  = orient_bb(pos.pieces(QUEEN), us);
        const Bitboard orientedKings   = orient_bb(pos.pieces(KING), us);

        const Bitboard tests[] = {
            all, ours, orientedKings, orientedQueens,
            orientedRooks, orientedKnights, orientedBishops
        };

        for (Bitboard bb : tests) {
            const int c = compare_transposing(bb, tr);
            if (c < 0) return tr;
            if (c > 0) {
                tr.bits |= TransposeTransform;
                return tr;
            }
        }
    }

    return tr;
}

int move_to_policy_index(Move m, Color stm, EncoderTransform tr) {
    Square from = orient_square_policy(m.from_sq(), stm, tr);
    Square to   = orient_square_policy(m.to_sq(), stm, tr);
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
                     int inputFormat,
                     EncoderTransform* outTransform) {
    out.fill(0.0f);
    Color us = pos.side_to_move();
    Color them = ~us;
    const EncoderTransform tr = choose_transform(pos, inputFormat);
    if (outTransform) *outTransform = tr;

    std::vector<const Position*> seq;
    seq.reserve(history.size() + 1);
    if (!history.empty()) seq.insert(seq.end(), history.begin(), history.end());
    seq.push_back(&pos);

    const bool canonical = is_canonical_format(inputFormat);
    const bool skipNonRepeats = is_canonical_v2_format(inputFormat);
    const Position* earliest = seq.front();
    const bool fillMissingHistory = (earliest->game_ply() > 0 || earliest->rule50_count() > 0);

    int written = 0;
    for (int hidx = static_cast<int>(seq.size()) - 1;
         written < LC0_HISTORY_LEN;
         --hidx) {
        const Position* hp = nullptr;
        bool isSynthetic = false;
        if (hidx >= 0) {
            hp = seq[static_cast<size_t>(hidx)];
        } else if (fillMissingHistory && !skipNonRepeats) {
            hp = earliest;
            isSynthetic = true;
        } else {
            break;
        }

        const bool isCurrent = (hidx == static_cast<int>(seq.size()) - 1);

        if (canonical && !isCurrent &&
            hp->castling_rights() != pos.castling_rights()) {
            break;
        }
        if (canonical && !isCurrent &&
            hp->ep_square() != SQ_NONE) {
            break;
        }

        const bool repeated = (!isSynthetic && has_prior_occurrence(seq, hidx, hp));
        if (skipNonRepeats && !isCurrent && !repeated) {
            if (hp->rule50_count() == 0) break;
            continue;
        }

        const int base = written * 13;
        for (PieceType pt = PAWN; pt <= KING; pt = PieceType(pt + 1)) {
            write_bitboard_plane(&out[(base + (pt - PAWN)) * 64], hp->pieces(us, pt), us, tr);
        }
        for (PieceType pt = PAWN; pt <= KING; pt = PieceType(pt + 1)) {
            write_bitboard_plane(&out[(base + 6 + (pt - PAWN)) * 64], hp->pieces(them, pt), us, tr);
        }
        if (repeated) {
            fill_plane(&out[(base + 12) * 64], 1.0f);
        }

        ++written;
        if (canonical && hp->rule50_count() == 0) {
            break;
        }
    }

    // Auxiliary planes 104..111
    CastlingRights usOOO  = (us == WHITE) ? WHITE_OOO : BLACK_OOO;
    CastlingRights usOO   = (us == WHITE) ? WHITE_OO  : BLACK_OO;
    CastlingRights thOOO  = (us == WHITE) ? BLACK_OOO : WHITE_OOO;
    CastlingRights thOO   = (us == WHITE) ? BLACK_OO  : WHITE_OO;

    if (inputFormat >= 2) {
        // Rook-square castling planes (standard chess rook squares)
        if (pos.can_castle(usOOO)) write_bitboard_plane(&out[104 * 64], square_bb(SQ_A1), WHITE, tr);
        if (pos.can_castle(usOO))  write_bitboard_plane(&out[105 * 64], square_bb(SQ_H1), WHITE, tr);
        if (pos.can_castle(thOOO)) write_bitboard_plane(&out[106 * 64], square_bb(SQ_A8), WHITE, tr);
        if (pos.can_castle(thOO))  write_bitboard_plane(&out[107 * 64], square_bb(SQ_H8), WHITE, tr);
    } else {
        if (pos.can_castle(usOOO)) fill_plane(&out[104 * 64], 1.0f);
        if (pos.can_castle(usOO))  fill_plane(&out[105 * 64], 1.0f);
        if (pos.can_castle(thOOO)) fill_plane(&out[106 * 64], 1.0f);
        if (pos.can_castle(thOO))  fill_plane(&out[107 * 64], 1.0f);
    }

    if (is_canonical_format(inputFormat)) {
        Bitboard epMask = (pos.ep_square() == SQ_NONE)
                        ? 0
                        : (0x0101010101010101ULL << static_cast<int>(file_of(pos.ep_square())));
        if (!tr.empty()) epMask = apply_transform_bb(tr, epMask);
        write_bitboard_plane(&out[108 * 64], epMask, WHITE, {});
    } else {
        if (us == BLACK) fill_plane(&out[108 * 64], 1.0f);
    }

    const float rule50 = is_hectoplies_format(inputFormat)
                       ? static_cast<float>(pos.rule50_count()) / 100.0f
                       : static_cast<float>(pos.rule50_count());
    fill_plane(&out[109 * 64], rule50);

    if (is_canonical_armageddon_format(inputFormat) && us == BLACK) {
        fill_plane(&out[110 * 64], 1.0f);
    }

    fill_plane(&out[111 * 64], 1.0f);
}

void encode_single_position(const Position& pos, Lc0InputTensor& out, int inputFormat) {
    std::vector<const Position*> emptyHist;
    encode_position(pos, emptyHist, out, inputFormat);
}

} // namespace Lc0Encoder
} // namespace axiom
