/**
 * @file paged_moe.hpp
 * @brief End-to-end demand-paged sparse-MoE execution over row-wise-Q8 expert
 *        pages, sourced either from an .xb1 expert blob or from a GGUF through
 *        its .moefs sidecar expert dir.
 *
 * Loop: softmax router -> top-K selection -> per- (layer, expert, tensor)
 * chunk: RAM cache hit/miss -> storage ReadSync -> CRC32C verify -> RAM cache
 * insert (budget-enforced) -> optional VRAM residency (budget+LRU evict) and
 * staging upload -> dequantize to scratch -> quant GEMV expert FFN -> weighted
 * combine. Chunk ids are ((layer * num_experts) + expert) * 3 + tensor.
 */
#ifndef MOEFS_PAGED_MOE_HPP
#define MOEFS_PAGED_MOE_HPP
#include "moefs/cache/cache.hpp"
#include "moefs/common/crc.hpp"
#include "moefs/gpu/vulkan_residency.hpp"
#include "moefs/gpu/vulkan_upload.hpp"
#include "moefs/storage/storage_reader.hpp"
#include "moefs/quant/q8.hpp"
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace moefs { namespace prefetch { class IExpertPrefetcher; } }

namespace moefs { namespace moe {

struct PagedMoEConfig {
    int hidden = 0;
    int intermediate = 0;
    int num_experts = 0;
    int top_k = 2;
    int layers = 1;
};

/// Expert-FFN compute path.
enum class ComputeMode {
    Fp32Dequant, ///< GEMV over Q8 rows vs fp32 activations (dot_row_lie, i.e. float math with dequant scales in the multiply).
    Int8,        ///< pure int8: activations quantized per-vector; rows accumulate in int32; requant at boundaries.
};

// Expert blob layout v1 (fixed-width, little-endian):
//   0  magic[8]            "MOEFSXB1"
//   8  u32 version = 1
//   12 u32 num_experts
//   16 u32 hidden
//   20 u32 intermediate
//   24 u32 tensor_count_per_expert = 3 (gate, up, down)
//   28 u64 expert_dir_offset (= 56)
//   36 u64 file_bytes
//   44 u32 header_crc32c     (crc32c of bytes [0..44))
//   48 u32 reserved = 0
//   56 expert_dir: per expert, 3 entries {u64 offset, u64 bytes, u32 crc32c, u32 pad}
//   payloads: packed row-wise Q8 matrices (gate [I x H], up [I x H], down [H x I])
struct ExpertTensorDir {
    uint64_t offset = 0;
    uint64_t bytes = 0;
    uint32_t crc = 0;
    uint32_t pad = 0;
};

class ExpertBlobWriter {
public:
    /// expert_q8: num_experts * 3 packed row-wise Q8 matrices, ordered (gate, up, down).
    static bool write(const std::string& path, const PagedMoEConfig& cfg,
                      const std::vector<std::vector<uint8_t>>& expert_q8);
};

struct PagedMoEStats {
    uint64_t disk_bytes_read = 0;
    uint64_t chunk_fetches = 0;
    uint64_t cache_hits = 0;
    uint64_t ram_evictions = 0;
    uint64_t quant_gemv_rows = 0;
    uint64_t router_calls = 0;
    uint64_t gpu_allocs = 0;
    uint64_t gpu_evictions = 0;
    uint64_t vram_resident_bytes = 0;
    uint64_t runs_completed = 0;
    // prefetch diagnostics (chunk_fetches includes prefetch fetches: they are
    // real disk reads; prefetch_fetches duplicates the prefetch portion)
    uint64_t prefetch_events = 0;   // experts warmed (partially or fully)
    uint64_t prefetch_fetches = 0;  // chunk fetches issued by the prefetch hook
    uint64_t prefetch_bytes_read = 0; // bytes the prefetch hook itself read from disk
};

class PagedMoERunner {
public:
    explicit PagedMoERunner(const PagedMoEConfig& cfg);
    ~PagedMoERunner();
    PagedMoERunner(const PagedMoERunner&) = delete;
    PagedMoERunner& operator=(const PagedMoERunner&) = delete;

    /// io_mode: "buffered" or "unbuffered" (both go through the same paging path).
    bool Open(const std::string& blob_path, const std::string& io_mode = "buffered");
    /// Source mode: page expert weights straight out of a GGUF source through
    /// its .moefs sidecar expert dir (per-expert tensors and merged *_exps
    /// slices both supported). v1 requires the expert ggml dtype to be uniform
    /// F32 (type 0); other dtypes fail the open with an explicit error. Opening
    /// validates the sidecar end-to-end (structural CRCs, source fingerprint,
    /// source-slice chunk checksums) and hashes every expert slice once to
    /// build per-slice CRC anchors that verify each later page-in. Open cost:
    /// one full source read (the verify pass holds the whole source in RAM).
    bool OpenSource(const std::string& source_gguf, const std::string& sidecar_path,
                    const std::string& io_mode = "buffered");
    void Close();
    void SetRamBudget(uint64_t bytes);
    /// Router weights row-major [layers][num_experts][hidden]; overrides the seeded default.
    void SetRouterWeights(const std::vector<float>& w);
    /// Expert-FFN compute path selection (default Fp32Dequant).
    void SetComputeMode(ComputeMode m) { compute_mode_ = m; }
    ComputeMode compute_mode() const { return compute_mode_; }
    /// fp32 scale of the last quantized expert-input vector (Int8 mode diagnostics).
    float last_x_scale() const { return last_x_scale_; }

    /// Optional prefetch predictor. Contract: may warm the RAM cache, never
    /// changes outputs. After each RunLayer the runner reports the actual
    /// selection, asks for predictions of the next call of this layer, and
    /// warm-fetches at most SetPrefetchMaxExperts unseen experts (default
    /// cfg.top_k). Garbage/out-of-range predictions are ignored.
    void SetPrefetcher(prefetch::IExpertPrefetcher* pf) { prefetcher_ = pf; }
    void SetPrefetchMaxExperts(int n) { prefetch_max_experts_ = n < 0 ? 0 : n; }
    int prefetch_max_experts() const { return prefetch_max_experts_; }

    /// x_in: [hidden] input; out: [hidden] combined top-K output for this layer.
    /// Returns false on data/CRC error; leaves out untouched.
    bool RunLayer(const std::vector<float>& x_in, int layer, std::vector<float>& out);

    /// Optional GPU residency: expert chunks are pushed to device-local memory under
    /// the residency budget (LRU evict); compute still executes on CPU from the RAM state.
    bool EnableGpu(gpu::IVramResidencyManager* residency, gpu::IVulkanUploadManager* uploader,
                   uint32_t device_local_mem_type, uint32_t host_visible_mem_type);
    void DisableGpu();

    const PagedMoEStats& stats() const { return stats_; }
    const PagedMoEConfig& config() const { return cfg_; }
    uint64_t ram_used_bytes() const { return ram_ ? ram_->used_bytes() : 0; }
    bool chunk_resident(uint64_t chunk_id) const { return ram_ && ram_->find(chunk_id).has_value(); }

private:
    struct GpuBinding {
        uint64_t ram_chunk_id = 0;
        uint64_t allocation_id = 0;
    };

    bool fetch_chunk(int layer, int expert, int tensor, std::vector<uint8_t>& out_bytes);
    bool expert_resident(int layer, int expert) const; // all three gate/up/down chunks cached
    void run_prefetch(int layer, const std::vector<int>& selected);
    void publish_to_gpu_if_enabled(uint64_t chunk_id, const std::vector<uint8_t>& bytes);
    void note_gpu_use(uint64_t chunk_id);
    void refresh_gpu_stats();

    PagedMoEConfig cfg_;
    std::unique_ptr<cache::AdaptiveCache> ram_;
    std::map<uint64_t, std::vector<uint8_t>> ram_pages_;
    uint64_t ram_gen_ = 1;
    std::vector<ExpertTensorDir> dir_;      // [E * 3] ordered (gate, up, down) per expert
    // Source mode (.moefs expert dir consumed from a GGUF; v1 dtype F32 only)
    struct SourceSlice { uint64_t offset = 0; uint64_t bytes = 0; uint32_t crc = 0; };
    bool source_mode_ = false;
    std::vector<SourceSlice> src_dir_;      // [((layer*E)+expert)*3 + tensor]
    uint64_t last_fetch_raw_bytes_ = 0;     // raw on-disk bytes of the last successful fetch
    storage::IStorageReader* reader_raw_ = nullptr;
    std::unique_ptr<storage::IStorageReader> reader_;
    uint64_t file_bytes_ = 0;
    std::vector<float> router_w_;           // [L][E][H]
    bool router_custom_ = false;
    PagedMoEStats stats_;
    // GPU side
    gpu::IVramResidencyManager* residency_ = nullptr;
    gpu::IVulkanUploadManager* uploader_ = nullptr;
    uint32_t dev_local_mem_ = 0, host_visible_mem_ = 0;
    std::map<uint64_t, uint64_t> vram_alloc_for_chunk_;
    // compute mode
    ComputeMode compute_mode_ = ComputeMode::Fp32Dequant;
    float last_x_scale_ = 0.f;
    // prefetch (raw pointer; lifetime owned by the caller, like the GPU hooks)
    prefetch::IExpertPrefetcher* prefetcher_ = nullptr;
    int prefetch_max_experts_ = 0;
};

} } // namespaces
#endif // MOEFS_PAGED_MOE_HPP
