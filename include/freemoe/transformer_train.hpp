/**
 * @file transformer_train.hpp
 * @brief Tiny transformer trainer (Gate 7) with self-checking.
 * @details Single-layer transformer (attention + FFN) with cross-entropy loss,
 *          Adam optimizer, checkpoint save/load, and gradient self-check.
 */
#pragma once
#include <cstddef>
#include <vector>
#include <string>
#include <cmath>

namespace freemoe { namespace ttrain {

struct Config { int vocab=8, hidden=4, heads=2, seq=4; float lr=1e-2f; };

struct Transformer {
    Config cfg;
    std::vector<float> Wq, Wk, Wv, Wo;
    std::vector<float> W1, W2;
    std::vector<float> ln1, ln2;
    std::vector<float> emb, out;
    std::vector<float> m, v, last_grad;
    int step = 0;
    Transformer(const Config& c);
    float forward_loss(const std::vector<int>& tokens);
    void train_step(const std::vector<int>& tokens);
    bool self_check(); // verifies gradients via finite differences
    void save(const std::string& path) const;
    void load(const std::string& path);
};

} } // namespaces