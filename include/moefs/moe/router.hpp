#pragma once
#include <cstdint>
#include <vector>

namespace moefs { namespace moe {

struct RouterOutput { std::vector<uint32_t> expert_ids; std::vector<float> weights; };

class IRouter {
public:
    virtual ~IRouter() = default;
    virtual RouterOutput Route(const std::vector<float>& hidden, uint32_t top_k) = 0;
};

class TopKRouter : public IRouter {
public:
    RouterOutput Route(const std::vector<float>& hidden, uint32_t top_k) override;
};

} } // namespaces