#pragma once
#include <cstdint>
#include <vector>

namespace moefs { namespace prefetch {

struct ExpertPrediction { uint32_t layer_id; uint32_t expert_id; float confidence; uint32_t horizon; };

class IExpertPrefetcher {
public:
    virtual ~IExpertPrefetcher() = default;
    virtual std::vector<ExpertPrediction> Predict(const std::vector<uint32_t>& recent_experts) = 0;
    virtual void ObserveActual(uint32_t layer, const std::vector<uint32_t>& experts) = 0;
};

class HistoryPrefetcher : public IExpertPrefetcher {
public:
    std::vector<ExpertPrediction> Predict(const std::vector<uint32_t>& recent_experts) override;
    void ObserveActual(uint32_t layer, const std::vector<uint32_t>& experts) override;
};

} } // namespaces