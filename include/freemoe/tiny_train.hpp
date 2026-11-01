/**
 * @file tiny_train.hpp
 * @brief Tiny linear model training proof (Gate 5).
 * @details Implements a single-feature linear model (y = w*x + b) with MSE loss,
 *          SGD updates, checkpoint save/load. Used to validate the native training
 *          pipeline without PyTorch.
 */
#pragma once
#include <cstddef>
#include <vector>
#include <string>
#include <fstream>

namespace freemoe { namespace train {

struct TinyModel {
    float w = 0.f, b = 0.f;
    float lr = 0.01f;
    void forward(const std::vector<float>& x, std::vector<float>& y) const;
    float loss_mse(const std::vector<float>& x, const std::vector<float>& target);
    void step(const std::vector<float>& x, const std::vector<float>& target);
    void save(const std::string& path) const;
    void load(const std::string& path);
};

} } // namespaces