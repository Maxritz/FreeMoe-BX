#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace moefs { namespace model {

struct ModelIdentity { std::string architecture, model_name, revision; };
struct MoEConfig { uint32_t layer_count=0, experts_per_layer=0, routed_top_k=0, shared_expert_count=0, hidden_size=0; };

class IModelFamilyAdapter {
public:
    virtual ~IModelFamilyAdapter() = default;
    virtual bool CanHandle(const std::string& arch) const = 0;
    virtual ModelIdentity ReadIdentity(const std::string& arch) const = 0;
    virtual MoEConfig ReadMoEConfig(uint32_t layers, uint32_t experts, uint32_t topk, uint32_t hidden) const = 0;
};

class GenericAdapter : public IModelFamilyAdapter {
public:
    bool CanHandle(const std::string& arch) const override { return arch == "qwen2moe" || arch == "qwen3moe" || arch == "deepseek"; }
    ModelIdentity ReadIdentity(const std::string& arch) const override { ModelIdentity id; id.architecture = arch; id.model_name = arch; id.revision = "v0"; return id; }
    MoEConfig ReadMoEConfig(uint32_t layers, uint32_t experts, uint32_t topk, uint32_t hidden) const override {
        MoEConfig c; c.layer_count=layers; c.experts_per_layer=experts; c.routed_top_k=topk; c.hidden_size=hidden; return c;
    }
};

} } // namespaces