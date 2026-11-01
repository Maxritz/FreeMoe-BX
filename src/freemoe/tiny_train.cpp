#include "freemoe/tiny_train.hpp"
#include <fstream>
#include <cmath>

namespace freemoe { namespace train {

void TinyModel::forward(const std::vector<float>& x, std::vector<float>& y) const {
    y.resize(x.size());
    for (std::size_t i = 0; i < x.size(); i++) y[i] = w * x[i] + b;
}

float TinyModel::loss_mse(const std::vector<float>& x, const std::vector<float>& target) {
    std::vector<float> y; forward(x, y);
    float s = 0.f;
    for (std::size_t i = 0; i < x.size(); i++) { float d = y[i]-target[i]; s += d*d; }
    return s / (float)x.size();
}

void TinyModel::step(const std::vector<float>& x, const std::vector<float>& target) {
    std::vector<float> y; forward(x, y);
    float gw = 0.f, gb = 0.f;
    for (std::size_t i = 0; i < x.size(); i++) {
        float d = 2.f*(y[i]-target[i])/(float)x.size();
        gw += d * x[i];
        gb += d;
    }
    w -= lr * gw;
    b -= lr * gb;
}

void TinyModel::save(const std::string& path) const {
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(&w), sizeof(w));
    f.write(reinterpret_cast<const char*>(&b), sizeof(b));
    f.write(reinterpret_cast<const char*>(&lr), sizeof(lr));
}

void TinyModel::load(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    f.read(reinterpret_cast<char*>(&w), sizeof(w));
    f.read(reinterpret_cast<char*>(&b), sizeof(b));
    f.read(reinterpret_cast<char*>(&lr), sizeof(lr));
}

} } // namespaces