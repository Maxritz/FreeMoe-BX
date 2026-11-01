#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace moefs { namespace model {

// Adapter layer = INGEST-side compatibility only.
// FreeMoe's own arch string is "freemoe" (registered in the upstream fork as
// LLM_ARCH_FREEMOE). No third-party brand appears in FreeMoe's own model,
// weights, or runtime. The ExternalSourceAdapter below exists solely so the
// sidecar indexer can read arch tags verbatim inside foreign GGUF files
// (they are file-format identifiers, not product branding); its purpose is
// demand-paging expert tensors from a source archive into FreeMoe's own
// storage, then the source file is irrelevant.

 struct ModelIdentity { std::string architecture, model_name, revision; };
struct MoEConfig { uint32_t layer_count=0, experts_per_layer=0, routed_top_k=0, shared_expert_count=0, hidden_size=0; };

class IModelFamilyAdapter {
public:
    virtual ~IModelFamilyAdapter() = default;
    virtual bool CanHandle(const std::string& arch) const = 0;
    virtual ModelIdentity ReadIdentity(const std::string& arch) const = 0;
    virtual MoEConfig ReadMoEConfig(uint32_t layers, uint32_t experts, uint32_t topk, uint32_t hidden) const = 0;
};

// Native adapter: handles FreeMoe's own arch ("freemoe").
class FreeMoeAdapter : public IModelFamilyAdapter {
public:
    bool CanHandle(const std::string& arch) const override { return arch == "freemoe"; }
    ModelIdentity ReadIdentity(const std::string& arch) const override {
        ModelIdentity id; id.architecture = "freemoe"; id.model_name = "freemoe"; id.revision = "v0"; return id;
    }
    MoEConfig ReadMoEConfig(uint32_t layers, uint32_t experts, uint32_t topk, uint32_t hidden) const override {
        MoEConfig c; c.layer_count=layers; c.experts_per_layer=experts; c.routed_top_k=topk; c.hidden_size=hidden; return c;
    }
};

// Ingest adapter: generic catch-all for any external source archive that is
// not native FreeMoe. Used by the sidecar indexer to map tensor names during
// source-file intake (top-K routed sparse MoE or dense source models). Never
// surfaces in FreeMoe identities, checkpoints, or inference paths; the
// FreeMoe runtime only ever reports arch "freemoe".
class ExternalSourceAdapter : public IModelFamilyAdapter {
public:
    bool CanHandle(const std::string& arch) const override { return !arch.empty() && arch != "freemoe"; }
    ModelIdentity ReadIdentity(const std::string& arch) const override {
        ModelIdentity id; id.architecture = arch; id.model_name = arch; id.revision = "v0"; return id;
    }
    MoEConfig ReadMoEConfig(uint32_t layers, uint32_t experts, uint32_t topk, uint32_t hidden) const override {
        MoEConfig c; c.layer_count=layers; c.experts_per_layer=experts; c.routed_top_k=topk; c.hidden_size=hidden; return c;
    }
};

} } // namespaces
