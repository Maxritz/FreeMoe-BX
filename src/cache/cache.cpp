#include "moefs/cache/cache.hpp"

namespace moefs { namespace cache {

AdaptiveCache::AdaptiveCache(uint64_t budget_bytes) : budget_(budget_bytes) {}

double AdaptiveCache::score(const CacheEntry& e) const {
    double freq = (double)e.access_count;
    double recency = 1.0 / (1.0 + (double)(tick_ - e.last_use_tick));
    double size_cost = (double)e.bytes / 1024.0;
    return freq + recency * 10.0 - size_cost * 0.001;
}

bool AdaptiveCache::insert(uint64_t chunk_id, uint64_t bytes, uint64_t gen) {
    tick_++;
    // evict if needed
    while (used_ + bytes > budget_ && !entries_.empty()) {
        if (!evict_one()) return false;
    }
    if (used_ + bytes > budget_) return false;
    CacheEntry e;
    e.chunk_id = chunk_id;
    e.state = ResidencyState::RamCached;
    e.bytes = bytes;
    e.generation = gen;
    e.last_use_tick = tick_;
    e.access_count = 1;
    entries_[chunk_id] = e;
    used_ += bytes;
    return true;
}

bool AdaptiveCache::pin(uint64_t chunk_id) {
    auto it = entries_.find(chunk_id);
    if (it == entries_.end()) return false;
    it->second.pin_count++;
    it->second.state = ResidencyState::InUse;
    return true;
}

void AdaptiveCache::unpin(uint64_t chunk_id) {
    auto it = entries_.find(chunk_id);
    if (it == entries_.end()) return;
    if (it->second.pin_count > 0) it->second.pin_count--;
    if (it->second.pin_count == 0) it->second.state = ResidencyState::RamCached;
}

bool AdaptiveCache::evict_one() {
    // find lowest score among unpinned
    uint64_t victim = 0; bool found = false; double minscore = 1e18;
    for (auto& [id, e] : entries_) {
        if (e.pin_count > 0 || e.state == ResidencyState::InUse) continue;
        double s = score(e);
        if (s < minscore) { minscore = s; victim = id; found = true; }
    }
    if (!found) return false;
    used_ -= entries_[victim].bytes;
    entries_.erase(victim);
    evictions_++;
    return true;
}

std::optional<CacheEntry> AdaptiveCache::find(uint64_t chunk_id) const {
    auto it = entries_.find(chunk_id);
    if (it == entries_.end()) return std::nullopt;
    // note: tick_ is mutable in spirit; const find doesn't update recency to keep API simple
    return it->second;
}

} } // namespaces
