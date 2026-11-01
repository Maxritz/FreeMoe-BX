/**
 * @file prefetch.hpp
 * @brief Expert prefetch predictors (v1).
 *
 * Contract (unchanged since v0, now actually enforced):
 *   - A predictor may only *observe* routed expert selections and *predict*
 *     future selections per layer. It must never change outputs: the caller
 *     owns routing; predictions are a warm-cache hint only.
 *   - Predictions carry a confidence in [0,1]. Callers bound prefetch work
 *     (expert count per call) and ignore out-of-range predictions.
 *
 * HistoryPrefetcher: first-order per-layer Markov chain over the *set* of
 * routed experts. After ObserveActual(L, S_n), Predict(L) returns the most
 * frequent successor set observed after the previous state (confidence =
 * count/total transitions out of that state), or — if the previous state was
 * never used as an anchor — the last observed set itself (sticky fallback,
 * confidence 0.25). Empty predictions before any observation of the layer.
 */
#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace moefs { namespace prefetch {

struct ExpertPrediction { uint32_t expert_id; float confidence; };

class IExpertPrefetcher {
public:
    virtual ~IExpertPrefetcher() = default;
    /// Predictions for the next routed selection of `layer` (expert-level; the
    /// caller expands each expert to its gate/up/down chunks). Empty = no hint.
    virtual std::vector<ExpertPrediction> Predict(uint32_t layer) = 0;
    /// Report the experts the router actually selected for this call of `layer`.
    virtual void ObserveActual(uint32_t layer, const std::vector<uint32_t>& experts) = 0;
};

class HistoryPrefetcher : public IExpertPrefetcher {
public:
    std::vector<ExpertPrediction> Predict(uint32_t layer) override;
    void ObserveActual(uint32_t layer, const std::vector<uint32_t>& experts) override;

    /// Number of layers with at least one observation (diagnostics/tests).
    size_t layers_observed() const { return (size_t)state_.size(); }

private:
    struct LayerState {
        std::vector<uint32_t> last_set;               // last observed (sorted, unique)
        std::string last_key;                          // key form of last_set
        std::map<std::string, std::map<std::string, uint64_t>> trans; // anchor key -> (successor key -> count)
        std::map<std::string, std::vector<uint32_t>> key_to_set;      // key -> set (for lookup)
        uint64_t observations = 0;
    };
    std::map<uint32_t, LayerState> state_;

    static std::string make_key(const std::vector<uint32_t>& sorted_set);
};

} } // namespaces
