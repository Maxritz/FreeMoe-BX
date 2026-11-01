#include "moefs/moe/router.hpp"
#include <algorithm>
#include <queue>

namespace moefs { namespace moe {

RouterOutput TopKRouter::Route(const std::vector<float>& hidden, uint32_t top_k) {
    RouterOutput out;
    // hidden is logits over experts
    std::vector<std::pair<float,uint32_t>> scores;
    for (uint32_t i = 0; i < (uint32_t)hidden.size(); i++) scores.push_back({hidden[i], i});
    std::sort(scores.rbegin(), scores.rend());
    float sum = 0.f;
    for (uint32_t i = 0; i < top_k && i < scores.size(); i++) { out.expert_ids.push_back(scores[i].second); sum += scores[i].first; }
    for (uint32_t i = 0; i < out.expert_ids.size(); i++) out.weights.push_back(scores[i].first / (sum > 0 ? sum : 1.f));
    return out;
}

} } // namespaces