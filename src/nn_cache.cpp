#include "nn_cache.hpp"
#include <algorithm>

namespace axiom {

NNCache::NNCache(size_t sizeMb) {
    resize(sizeMb);
}

void NNCache::resize(size_t sizeMb) {
    size_t bytes = std::max<size_t>(1, sizeMb) * 1024ULL * 1024ULL;
    size_t count = std::max<size_t>(1024, bytes / sizeof(CachedEval));
    // Round down to power of two for fast bitmasking.
    size_t pow2 = 1;
    while ((pow2 << 1) <= count) {
        pow2 <<= 1;
    }
    table_.assign(pow2, CachedEval{});
    hits_ = 0;
    lookups_ = 0;
}

void NNCache::clear() {
    for (auto& e : table_) {
        e.key = EvalKey{};
    }
    hits_ = 0;
    lookups_ = 0;
}

bool NNCache::probe(EvalKey key, CachedEval& out) const {
    if (table_.empty() || key.board == 0) return false;
    // Mix both words so entries differing only in context do not alias.
    size_t idx = static_cast<size_t>(key.board ^ (key.context * 0x9E3779B97F4A7C15ULL)) & (table_.size() - 1);
    std::lock_guard<std::mutex> lock(shards_[idx & (NUM_SHARDS - 1)]);
    ++lookups_;
    const CachedEval& e = table_[idx];
    if (e.key.board == key.board && e.key.context == key.context) {
        out = e;
        ++hits_;
        return true;
    }
    return false;
}

void NNCache::store(const CachedEval& entry) {
    if (table_.empty() || entry.key.board == 0) return;
    size_t idx = static_cast<size_t>(entry.key.board ^ (entry.key.context * 0x9E3779B97F4A7C15ULL)) & (table_.size() - 1);
    std::lock_guard<std::mutex> lock(shards_[idx & (NUM_SHARDS - 1)]);
    table_[idx] = entry;
}

} // namespace axiom
