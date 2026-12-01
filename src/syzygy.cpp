#include "syzygy.hpp"
#include "bitboard.hpp"
#include "movegen.hpp"
#include <algorithm>
#include <atomic>
#include <iostream>
#include <mutex>

extern "C" {
#include "tbprobe.h"
}

namespace axiom::Syzygy {

namespace {

std::mutex g_initMutex;
std::atomic<bool> g_available{false};
std::atomic<int> g_maxPieces{0};

PieceType tb_promo_to_pt(unsigned prom) {
    switch (prom) {
        case TB_PROMOTES_QUEEN:  return QUEEN;
        case TB_PROMOTES_ROOK:   return ROOK;
        case TB_PROMOTES_BISHOP: return BISHOP;
        case TB_PROMOTES_KNIGHT: return KNIGHT;
        default:                 return NO_PIECE_TYPE;
    }
}

} // namespace

bool init(const std::string& path) {
    std::lock_guard<std::mutex> lock(g_initMutex);
    g_available.store(false, std::memory_order_release);
    g_maxPieces.store(0, std::memory_order_release);

    if (path.empty() || path == "<empty>") {
        tb_free();
        return false;
    }

    const bool ok = tb_init(path.c_str());
    const int largest = static_cast<int>(TB_LARGEST);
    if (!ok || largest < 3) {
        std::cout << "info string Syzygy: no valid tablebases found at \"" << path
                  << "\", falling back to normal search" << std::endl;
        tb_free();
        return false;
    }

    g_maxPieces.store(largest, std::memory_order_release);
    g_available.store(true, std::memory_order_release);
    std::cout << "info string Syzygy initialized: up to " << largest
              << "-piece tablebases from \"" << path << "\"" << std::endl;
    return true;
}

void free() {
    std::lock_guard<std::mutex> lock(g_initMutex);
    g_available.store(false, std::memory_order_release);
    g_maxPieces.store(0, std::memory_order_release);
    tb_free();
}

bool is_available() {
    return g_available.load(std::memory_order_acquire);
}

int max_pieces() {
    return g_maxPieces.load(std::memory_order_acquire);
}

bool probe_root(const Position& pos, Move& outBestMove, int& outScoreCp) {
    if (!is_available()) return false;
    const int maxP = max_pieces();
    if (maxP < 3) return false;
    if (pos.castling_rights() != NO_CASTLING) return false;

    const int pieces = popcount(pos.pieces());
    if (pieces > maxP) return false;

    const Bitboard white   = pos.pieces(WHITE);
    const Bitboard black   = pos.pieces(BLACK);
    const Bitboard kings   = pos.pieces(KING);
    const Bitboard queens  = pos.pieces(QUEEN);
    const Bitboard rooks   = pos.pieces(ROOK);
    const Bitboard bishops = pos.pieces(BISHOP);
    const Bitboard knights = pos.pieces(KNIGHT);
    const Bitboard pawns   = pos.pieces(PAWN);

    const unsigned rule50 = static_cast<unsigned>(pos.rule50_count());
    const unsigned ep = (pos.ep_square() == SQ_NONE) ? 0u : static_cast<unsigned>(pos.ep_square());
    const bool turn = (pos.side_to_move() == WHITE);

    const unsigned res = tb_probe_root(
        white, black, kings, queens, rooks, bishops, knights, pawns,
        rule50, 0u, ep, turn, nullptr);

    if (res == TB_RESULT_FAILED || res == TB_RESULT_CHECKMATE || res == TB_RESULT_STALEMATE) {
        return false;
    }

    const Square from = Square(TB_GET_FROM(res));
    const Square to   = Square(TB_GET_TO(res));
    const PieceType promPt = tb_promo_to_pt(TB_GET_PROMOTES(res));

    MoveList legal;
    generate_moves(pos, legal, LEGAL);
    Move matched = Move::none();
    for (Move m : legal) {
        if (m.from_sq() == from && m.to_sq() == to) {
            if (promPt == NO_PIECE_TYPE) {
                if (m.type_of() != PROMOTION) {
                    matched = m;
                    break;
                }
            } else if (m.type_of() == PROMOTION && m.promotion_type() == promPt) {
                matched = m;
                break;
            }
        }
    }
    if (!matched.is_ok()) {
        return false;
    }

    const unsigned wdl = TB_GET_WDL(res);
    const int dtz = static_cast<int>(TB_GET_DTZ(res));
    if (wdl == TB_WIN) {
        outScoreCp = 20000 - std::min(5000, dtz * 10);
    } else if (wdl == TB_LOSS) {
        outScoreCp = -20000 + std::min(5000, dtz * 10);
    } else {
        outScoreCp = 0; // TB_DRAW, TB_CURSED_WIN, TB_BLESSED_LOSS
    }

    outBestMove = matched;
    return true;
}

bool probe_wdl(const Position& pos, float& outValue) {
    if (!is_available()) return false;
    const int maxP = max_pieces();
    if (maxP < 3) return false;
    if (pos.castling_rights() != NO_CASTLING) return false;
    if (pos.rule50_count() != 0) return false;

    const int pieces = popcount(pos.pieces());
    if (pieces > maxP) return false;

    const Bitboard white   = pos.pieces(WHITE);
    const Bitboard black   = pos.pieces(BLACK);
    const Bitboard kings   = pos.pieces(KING);
    const Bitboard queens  = pos.pieces(QUEEN);
    const Bitboard rooks   = pos.pieces(ROOK);
    const Bitboard bishops = pos.pieces(BISHOP);
    const Bitboard knights = pos.pieces(KNIGHT);
    const Bitboard pawns   = pos.pieces(PAWN);

    const unsigned ep = (pos.ep_square() == SQ_NONE) ? 0u : static_cast<unsigned>(pos.ep_square());
    const bool turn = (pos.side_to_move() == WHITE);

    const unsigned res = tb_probe_wdl(
        white, black, kings, queens, rooks, bishops, knights, pawns,
        0u, 0u, ep, turn);

    if (res == TB_RESULT_FAILED) return false;

    if (res == TB_WIN) {
        outValue = 0.999f;
    } else if (res == TB_LOSS) {
        outValue = -0.999f;
    } else {
        outValue = 0.0f; // TB_DRAW, TB_CURSED_WIN, TB_BLESSED_LOSS
    }
    return true;
}

} // namespace axiom::Syzygy
