#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace moefs { namespace moe {

struct ExpertWeights {
    std::vector<float> gate; // [intermediate, hidden]
    std::vector<float> up;   // [intermediate, hidden]
    std::vector<float> down; // [hidden, intermediate]
    int hidden = 0, intermediate = 0;
};

struct MoEConfig {
    int hidden = 0;
    int intermediate = 0;
    int num_experts = 0;
    int top_k = 2;
};

class MoELayer {
public:
    MoELayer(const MoEConfig& cfg, uint32_t seed = 42);
    // Run one MoE layer: input [hidden] -> output [hidden]
    void forward(const std::vector<float>& x, std::vector<float>& out);
    // Router scores (size num_experts)
    std::vector<float> router_scores(const std::vector<float>& x);
private:
    MoEConfig cfg_;
    std::vector<float> router_w_; // [num_experts, hidden]
    std::vector<ExpertWeights> experts_;
};

} } // namespaces