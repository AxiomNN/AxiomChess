#pragma once

#include "position.hpp"
#include "types.hpp"
#include <string>

namespace axiom::Syzygy {

// Initializes Syzygy tablebases from a semicolon/colon-separated path list.
// Safe fallback: if path is empty or no valid tablebases are found, disables
// probing cleanly (is_available() == false) and returns false.
bool init(const std::string& path);

// Frees any loaded Syzygy tablebase resources.
void free();

// Returns true if at least 3-piece tablebases are loaded and ready.
bool is_available();

// Returns maximum piece count supported by the loaded tablebases (0 if none).
int max_pieces();

// Probes DTZ tablebases at root. Returns true and fills outBestMove + outScoreCp
// only if probing succeeded and a legal matching move was found; otherwise
// returns false for safe fallback to normal search.
bool probe_root(const Position& pos, Move& outBestMove, int& outScoreCp);

// Thread-safe WDL probe for search leaves (requires rule50 == 0 and no castling).
// Returns true and sets outValue in {-0.999f, 0.0f, +0.999f}; returns false on
// any miss/failure for safe fallback to NN evaluation.
bool probe_wdl(const Position& pos, float& outValue);

} // namespace axiom::Syzygy
