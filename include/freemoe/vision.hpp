#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>
#include <string>

namespace freemoe { namespace vision {

struct VisionConfig {
    std::string type = "unitok"; // unitok | clip | vit
    int image_size = 256;
    int patch_size = 16;
    int hidden_size = 768;
    int num_tokens = 256;
};

// Stub encoder: converts a raw image (RGB bytes) into token IDs.
// Real implementation wraps UniTok/CLIP/ViT.
class IEncoder {
public:
    virtual ~IEncoder() = default;
    virtual std::vector<int> encode(const std::vector<uint8_t>& rgb, int w, int h) = 0;
};

// Factory (returns stub for now)
IEncoder* create(const VisionConfig& cfg);

} } // namespaces
