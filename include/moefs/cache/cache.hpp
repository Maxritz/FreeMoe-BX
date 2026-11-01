/**
 * @file cache.hpp
 * @brief Adaptive expert-aware RAM cache with pinning and eviction.
 */
#pragma once
#include <cstdint>
#include <cstddef>
#include <vector>
#include <map>
#include <optional>

namespace moefs { namespace cache {

enum class ResidencyState { NotResident, IoQueued, RamCached, InUse, EvictionPending };

struct CacheEntry {
    uint64_t chunk_id = 0;
    ResidencyState state = ResidencyState::NotResident;
    uint32_t pin_count = 0;
    uint64_t last_use_tick = 0;
    uint64_t access_count = 0;
    uint64_t bytes = 0;
    uint64_t generation = 0;
};

class AdaptiveCache {
public:
    explicit AdaptiveCache(uint64_t budget_bytes);
    bool insert(uint64_t chunk_id, uint64_t bytes, uint64_t gen);
    bool pin(uint64_t chunk_id);
    void unpin(uint64_t chunk_id);
    bool evict_one(); // evicts lowest score, returns true if evicted
    std::optional<CacheEntry> find(uint64_t chunk_id) const;
    uint64_t used_bytes() const { return used_; }
    uint64_t budget() const { return budget_; }
    uint64_t evictions() const { return evictions_; }
private:
    uint64_t budget_;
    uint64_t used_ = 0;
    uint64_t tick_ = 0;
    uint64_t evictions_ = 0;
    std::map<uint64_t, CacheEntry> entries_;
    double score(const CacheEntry& e) const;
};

} } // namespaces