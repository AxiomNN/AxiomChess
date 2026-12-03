#pragma once

#include "position.hpp"
#include "types.hpp"

namespace axiom {

enum TacticalCategory : uint8_t {
    CAT1_CHECK_CAP_OR_DISC = 1, // Check with capture or discovered check
    CAT2_SIMPLE_CHECK      = 2, // Simple check (no capture, no discovery)
    CAT3_CAPTURE           = 3, // Capture (MVV-LVA / SEE)
    CAT4_TEMPO_GAIN        = 4, // Direct threat to higher-value or undefended piece (SEE >= 0)
    CAT5_ZUGZWANG          = 5  // Endgame Zugzwang marker
};

struct TacticalMove {
    Move move;
    TacticalCategory category;
    int score; // Higher is better within the same category
};

struct TacticalMoveList {
    TacticalMove moves[256];
    int size{0};

    void push(Move m, TacticalCategory cat, int sc) {
        moves[size++] = { m, cat, sc };
    }
};

constexpr int TacticalPieceValue[PIECE_TYPE_NB] = {
    0, 100, 320, 330, 500, 900, 20000
};

constexpr int MAX_TACTICAL_PLY = 6;

// Static Exchange Evaluation
int see_value(const Position& pos, Move m);
bool see_ge(const Position& pos, Move m, int threshold);

// MVV-LVA score
int mvv_lva_score(const Position& pos, Move m);

// Tactical detectors
bool is_discovered_check(const Position& pos, Move m);
bool is_tempo_gain(const Position& pos, Move m);
bool is_zugzwang(Position& pos);

// Generates and sorts tactical moves strictly by the 5-tier priority hierarchy
void generate_tactical_moves(Position& pos, TacticalMoveList& out, int tacticalPly);

// Returns true when no tactical moves exist (or tactical depth cap reached)
bool is_quiet_position(Position& pos, int tacticalPly);

// Static evaluation used by tactical quiescence / Zugzwang check
int tactical_static_eval(const Position& pos);

// Enhanced Quiescence Search following the 5-tier hierarchy until a Quiet Position
int tactical_quiescence(Position& pos, int alpha, int beta, int tacticalPly, uint64_t& nodes, uint64_t nodeCap = 0);

} // namespace axiom
