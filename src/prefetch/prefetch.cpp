#include "moefs/prefetch/prefetch.hpp"
#include <vector>

namespace moefs { namespace prefetch {

std::vector<ExpertPrediction> HistoryPrefetcher::Predict(const std::vector<uint32_t>& recent_experts) {
    std::vector<ExpertPrediction> out;
    for (uint32_t e : recent_experts) {
        ExpertPrediction p{0, e, 0.5f, 1};
        out.push_back(p);
    }
    return out;
}

void HistoryPrefetcher::ObserveActual(uint32_t layer, const std::vector<uint32_t>& experts) {
    (void)layer; (void)experts;
}

} } // namespaces