#include "freemoe/vision.hpp"

namespace freemoe { namespace vision {

class StubEncoder : public IEncoder {
public:
    explicit StubEncoder(const VisionConfig& cfg) : cfg_(cfg) {}
    std::vector<int> encode(const std::vector<uint8_t>& rgb, int w, int h) override {
        // Stub: return sequential token IDs 0..num_tokens-1
        std::vector<int> toks(cfg_.num_tokens);
        for (int i = 0; i < cfg_.num_tokens; i++) toks[i] = i % 1000;
        (void)rgb; (void)w; (void)h;
        return toks;
    }
private:
    VisionConfig cfg_;
};

IEncoder* create(const VisionConfig& cfg) {
    return new StubEncoder(cfg);
}

} } // namespaces