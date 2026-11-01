#include "moefs/moe/moe_layer.hpp"
#include "freemoe/math.hpp"
#include <random>
#include <cmath>
#include <algorithm>

namespace moefs { namespace moe {

MoELayer::MoELayer(const MoEConfig& cfg, uint32_t seed) : cfg_(cfg) {
    std::mt19937 g(seed);
    std::normal_distribution<float> d(0.f, 0.02f);
    int H = cfg.hidden, I = cfg.intermediate, E = cfg.num_experts;
    router_w_.assign(E*H, 0);
    for (auto& x : router_w_) x = d(g);
    experts_.resize(E);
    for (int e = 0; e < E; e++) {
        experts_[e].hidden = H; experts_[e].intermediate = I;
        experts_[e].gate.assign(I*H, 0);
        experts_[e].up.assign(I*H, 0);
        experts_[e].down.assign(H*I, 0);
        for (auto& x : experts_[e].gate) x = d(g);
        for (auto& x : experts_[e].up) x = d(g);
        for (auto& x : experts_[e].down) x = d(g);
    }
}

std::vector<float> MoELayer::router_scores(const std::vector<float>& x) {
    int E = cfg_.num_experts, H = cfg_.hidden;
    std::vector<float> scores(E);
    for (int e = 0; e < E; e++) {
        float s = 0;
        for (int h = 0; h < H; h++) s += router_w_[e*H + h] * x[h];
        scores[e] = s;
    }
    // softmax
    float mx = *std::max_element(scores.begin(), scores.end());
    float sum = 0;
    for (int e = 0; e < E; e++) { scores[e] = std::exp(scores[e]-mx); sum += scores[e]; }
    for (int e = 0; e < E; e++) scores[e] /= sum;
    return scores;
}

void MoELayer::forward(const std::vector<float>& x, std::vector<float>& out) {
    int H = cfg_.hidden, I = cfg_.intermediate, E = cfg_.num_experts, K = cfg_.top_k;
    auto scores = router_scores(x);
    // top-K
    std::vector<std::pair<float,int>> ranked;
    for (int e = 0; e < E; e++) ranked.push_back({scores[e], e});
    std::sort(ranked.rbegin(), ranked.rend());
    // normalize top-k weights
    float wsum = 0;
    for (int i = 0; i < K; i++) wsum += ranked[i].first;
    out.assign(H, 0.f);
    for (int i = 0; i < K; i++) {
        int e = ranked[i].second;
        float w = ranked[i].first / (wsum > 0 ? wsum : 1.f);
        auto& ex = experts_[e];
        // gate = x @ gate^T -> [I]; up = x @ up^T -> [I]; silu(gate)*up -> [I]; down -> [H]
        std::vector<float> g(I), u(I), h(I);
        for (int ii = 0; ii < I; ii++) {
            float ga = 0, ua = 0;
            for (int hh = 0; hh < H; hh++) { ga += ex.gate[ii*H+hh]*x[hh]; ua += ex.up[ii*H+hh]*x[hh]; }
            float silu = ga / (1.f + std::exp(-ga));
            h[ii] = silu * ua;
        }
        std::vector<float> o(H, 0);
        for (int hh = 0; hh < H; hh++) for (int ii = 0; ii < I; ii++) o[hh] += ex.down[hh*I+ii]*h[ii];
        for (int hh = 0; hh < H; hh++) out[hh] += w * o[hh];
    }
}

} } // namespaces
