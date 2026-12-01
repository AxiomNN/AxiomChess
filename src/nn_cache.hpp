#pragma once

#include "types.hpp"
#include <array>
#include <cstdint>
#include <mutex>
#include <vector>

namespace axiom {

// Identity of one NN evaluation. It is NOT just the board Zobrist key:
// LC0 input also depends on history planes, repetition flags and rule50.
struct EvalKey {
    Key board{0};       // Position::key()
    uint64_t context{0};// history + rule50 + repetition + mode/generation
};

struct CachedEval {
    EvalKey key{};
    float value{0.0f};
    uint8_t numMoves{0};
    uint16_t moves[256]{};
    float priors[256]{};
};

class NNCache {
public:
    explicit NNCache(size_t sizeMb = 16);

    void resize(size_t sizeMb);
    void clear();

    bool probe(EvalKey key, CachedEval& out) const;
    void store(const CachedEval& entry);

    uint64_t hits() const { return hits_; }
    uint64_t lookups() const { return lookups_; }

private:
    static constexpr size_t NUM_SHARDS = 64;

    std::vector<CachedEval> table_;
    mutable std::array<std::mutex, NUM_SHARDS> shards_;
    mutable uint64_t hits_{0};
    mutable uint64_t lookups_{0};
};

} // namespace axiom
