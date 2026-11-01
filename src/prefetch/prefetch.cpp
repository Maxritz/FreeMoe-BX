#include "moefs/prefetch/prefetch.hpp"
#include <algorithm>

namespace moefs { namespace prefetch {

std::string HistoryPrefetcher::make_key(const std::vector<uint32_t>& sorted_set) {
    std::string k;
    for (size_t i = 0; i < sorted_set.size(); i++) {
        if (i) k += ',';
        k += std::to_string(sorted_set[i]);
    }
    return k;
}

void HistoryPrefetcher::ObserveActual(uint32_t layer, const std::vector<uint32_t>& experts) {
    LayerState& s = state_[layer];
    if (experts.empty()) return;
    std::vector<uint32_t> sorted(experts);
    std::sort(sorted.begin(), sorted.end());
    sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
    std::string key = make_key(sorted);

    // transition from the previous anchor (never reflexive: an observation of
    // the same state anchors itself for the next transition instead)
    if (s.observations && !s.last_key.empty() && s.last_key != key) {
        s.trans[s.last_key][key]++;
        s.key_to_set[key] = sorted;
    } else {
        s.key_to_set[key] = sorted;
    }
    s.last_set = sorted;
    s.last_key = key;
    s.observations++;
}

std::vector<ExpertPrediction> HistoryPrefetcher::Predict(uint32_t layer) {
    auto it = state_.find(layer);
    if (it == state_.end()) return {};
    const LayerState& s = it->second;
    if (!s.observations) return {};

    // 1) Markov: most frequent successor of the previous anchor state.
    auto t = s.trans.find(s.last_key);
    if (t != s.trans.end() && !t->second.empty()) {
        uint64_t total = 0, best_count = 0;
        std::string best_key;
        for (auto& [kid, cnt] : t->second) {
            total += cnt;
            if (cnt > best_count || (cnt == best_count && kid < best_key)) {
                best_count = cnt;
                best_key = kid;
            }
        }
        auto ks = s.key_to_set.find(best_key);
        if (!best_key.empty() && ks != s.key_to_set.end()) {
            std::vector<ExpertPrediction> out;
            for (uint32_t e : ks->second)
                out.push_back({e, (float)((double)best_count / (double)total)});
            return out;
        }
    }

    // 2) Sticky fallback: the last observed state (temporal locality).
    std::vector<ExpertPrediction> out;
    for (uint32_t e : s.last_set)
        out.push_back({e, 0.25f});
    return out;
}

} } // namespaces
