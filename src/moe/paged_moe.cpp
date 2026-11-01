#include "moefs/moe/paged_moe.hpp"
#include "moefs/index/sidecar.hpp"
#include "moefs/prefetch/prefetch.hpp"
#include "moefs/quant/q8.hpp"
#include "moefs/storage/unbuffered_reader.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>

namespace moefs { namespace moe {

static const uint64_t kHeaderSize = 56;
static const uint64_t kDirEntrySize = 24;
static const char kBlobMagic[8] = {'M', 'O', 'E', 'F', 'S', 'X', 'B', '1'};

// ---------------------------------------------------------------- writer ---

bool ExpertBlobWriter::write(const std::string& path, const PagedMoEConfig& cfg,
                             const std::vector<std::vector<uint8_t>>& expert_q8) {
    const int E = cfg.num_experts;
    const int H = cfg.hidden, I = cfg.intermediate;
    if (E <= 0 || H <= 0 || I <= 0) return false;
    if ((int)expert_q8.size() != E * 3) return false;

    std::vector<uint8_t> header(kHeaderSize, 0);
    std::memcpy(header.data(), kBlobMagic, 8);
    uint32_t version = 1;
    uint32_t dirs_per_expert = 3;
    uint64_t dir_offset = kHeaderSize;
    uint64_t payload_cursor = kHeaderSize + (uint64_t)E * 3 * kDirEntrySize;
    // expert directory entries
    std::vector<uint8_t> dir((size_t)E * 3 * kDirEntrySize, 0);
    uint8_t* dp = dir.data();
    uint64_t cursor = payload_cursor;
    for (int e = 0; e < E; e++) {
        for (int t = 0; t < 3; t++) {
            const auto& pl = expert_q8[(size_t)e * 3 + t];
            uint64_t off = cursor;
            uint64_t len = pl.size();
            uint32_t crc = common::crc32c(pl.data(), pl.size());
            std::memcpy(dp, &off, 8); dp += 8;
            std::memcpy(dp, &len, 8); dp += 8;
            std::memcpy(dp, &crc, 4); dp += 4;
            uint32_t pad = 0;
            std::memcpy(dp, &pad, 4); dp += 4;
            cursor += len;
        }
    }
    uint64_t total = cursor; // payload end == file end after all dir entries

    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    std::memcpy(header.data() + 8, &version, 4);
    uint32_t e32 = (uint32_t)E, h32 = (uint32_t)H, i32 = (uint32_t)I, tc = (uint32_t)cfg.layers;
    std::memcpy(header.data() + 12, &e32, 4);
    std::memcpy(header.data() + 16, &h32, 4);
    std::memcpy(header.data() + 20, &i32, 4);
    std::memcpy(header.data() + 24, &dirs_per_expert, 4);
    std::memcpy(header.data() + 28, &dir_offset, 8);
    std::memcpy(header.data() + 36, &total, 8);
    uint32_t hcrc = common::crc32c(header.data(), 44);
    std::memcpy(header.data() + 44, &hcrc, 4);

    f.write((const char*)header.data(), header.size());
    if (!f) return false;
    f.write((const char*)dir.data(), dir.size());
    if (!f) return false;
    for (const auto& pl : expert_q8) {
        f.write((const char*)pl.data(), (std::streamsize)pl.size());
        if (!f) return false;
    }
    return true;
}

// ---------------------------------------------------------------- runner ---

PagedMoERunner::PagedMoERunner(const PagedMoEConfig& cfg) : cfg_(cfg) {
    // Seeded default router weights (0.02 sigma) — test usually overrides these.
    std::mt19937 g(42);
    std::normal_distribution<float> d(0.f, 0.02f);
    router_w_.resize((size_t)cfg.layers * cfg.num_experts * cfg.hidden);
    for (auto& v : router_w_) v = d(g);
    prefetch_max_experts_ = std::max(0, std::min(cfg.top_k, cfg.num_experts));
}

PagedMoERunner::~PagedMoERunner() { Close(); }

void PagedMoERunner::SetRouterWeights(const std::vector<float>& w) {
    if (w.size() != router_w_.size()) return;
    router_w_ = w;
    router_custom_ = true;
}

void PagedMoERunner::SetRamBudget(uint64_t bytes) {
    ram_ = std::make_unique<cache::AdaptiveCache>(bytes);
    ram_pages_.clear();
    ram_gen_++;
}

bool PagedMoERunner::Open(const std::string& blob_path, const std::string& io_mode) {
    Close();
    if (io_mode == "unbuffered") {
        reader_ = std::make_unique<storage::UnbufferedOverlappedReader>();
    } else {
        reader_ = std::make_unique<storage::BufferedOverlappedReader>();
    }
    if (!reader_->Open(blob_path)) { std::fprintf(stderr, "[open] reader open failed\n"); reader_.reset(); return false; }

    constexpr uint64_t kHdr = kHeaderSize;
    auto res = reader_->ReadSync({0, kHdr, 0});
    if (res.error_code != 0 || res.data.size() != kHdr) { std::fprintf(stderr, "[open] header read failed: code=%d size=%llu\n", res.error_code, (unsigned long long)res.data.size()); Close(); return false; }
    const uint8_t* h = res.data.data();
    if (std::memcmp(h, kBlobMagic, 8) != 0) { std::fprintf(stderr, "[open] bad magic\n"); Close(); return false; }
    uint32_t version; std::memcpy(&version, h + 8, 4);
    uint32_t E; std::memcpy(&E, h + 12, 4);
    uint32_t H; std::memcpy(&H, h + 16, 4);
    uint32_t I; std::memcpy(&I, h + 20, 4);
    uint32_t tpe; std::memcpy(&tpe, h + 24, 4);
    uint64_t dir_off; std::memcpy(&dir_off, h + 28, 8);
    uint64_t fbytes; std::memcpy(&fbytes, h + 36, 8);
    uint32_t hcrc; std::memcpy(&hcrc, h + 44, 4);
    if (common::crc32c(h, 44) != hcrc) { std::fprintf(stderr, "[open] header crc mismatch: calc=%08x stored=%08x\n", common::crc32c(h, 44), hcrc); Close(); return false; }
    if (version != 1 || tpe != 3) { std::fprintf(stderr, "[open] bad version/tpe: v=%u tpe=%u\n", version, tpe); Close(); return false; }
    if ((int)E != cfg_.num_experts || (int)H != cfg_.hidden || (int)I != cfg_.intermediate) {
        std::fprintf(stderr, "[open] cfg mismatch: blob E=%u H=%u I=%u cfg %d/%d/%d\n", E, H, I, cfg_.num_experts, cfg_.hidden, cfg_.intermediate);
        Close(); return false;
    }
    file_bytes_ = fbytes;

    auto dres = reader_->ReadSync({dir_off, (uint64_t)E * 3 * kDirEntrySize, 0});
    if (dres.error_code != 0 || dres.data.size() != (uint64_t)E * 3 * kDirEntrySize) {
        std::fprintf(stderr, "[open] dir read failed: code=%d want=%llu got=%llu\n", dres.error_code,
                     (unsigned long long)((uint64_t)E * 3 * kDirEntrySize), (unsigned long long)dres.data.size());
        Close(); return false;
    }
    dir_.resize((size_t)E * 3);
    const uint8_t* dp = dres.data.data();
    for (size_t k = 0; k < dir_.size(); k++) {
        ExpertTensorDir d;
        std::memcpy(&d.offset, dp, 8); std::memcpy(&d.bytes, dp + 8, 8);
        std::memcpy(&d.crc, dp + 16, 4);
        dp += kDirEntrySize;
        if (d.bytes == 0 || d.offset + d.bytes > file_bytes_) {
            std::fprintf(stderr, "[open] dir[%zu] invalid: off=%llu len=%llu file=%llu\n", k,
                         (unsigned long long)d.offset, (unsigned long long)d.bytes, (unsigned long long)file_bytes_);
            Close(); return false;
        }
        dir_[k] = d;
    }
    if (!ram_) SetRamBudget(256ull * 1024 * 1024);
    return true;
}

bool PagedMoERunner::OpenSource(const std::string& source_gguf, const std::string& sidecar_path,
                                const std::string& io_mode) {
    Close();
    if (io_mode == "unbuffered") {
        reader_ = std::make_unique<storage::UnbufferedOverlappedReader>();
    } else {
        reader_ = std::make_unique<storage::BufferedOverlappedReader>();
    }
    if (!reader_->Open(source_gguf)) { std::fprintf(stderr, "[open-src] reader open failed\n"); reader_.reset(); return false; }

    // Sidecar structural validation + source pairing (fingerprint + stored
    // chunk checksums against the source bytes). Both are tool-tested paths.
    index::SidecarData sd;
    std::string err;
    if (!index::SidecarReader::read_full(sidecar_path, sd, &err)) {
        std::fprintf(stderr, "[open-src] sidecar invalid: %s\n", err.c_str()); Close(); return false;
    }
    if (sd.experts.empty()) { std::fprintf(stderr, "[open-src] sidecar has no expert dir\n"); Close(); return false; }
    if (!index::SidecarReader::verify(sidecar_path, source_gguf.c_str(), &err)) {
        std::fprintf(stderr, "[open-src] sidecar/source verification failed: %s\n", err.c_str()); Close(); return false;
    }

    // Prologue vs config.
    const index::ExpertDirPrologue& ep = sd.experts_prologue;
    if (ep.num_layers != (uint32_t)cfg_.layers || ep.num_experts != (uint32_t)cfg_.num_experts) {
        std::fprintf(stderr, "[open-src] prologue mismatch: layers=%u experts=%u vs cfg %d/%d\n",
                     ep.num_layers, ep.num_experts, cfg_.layers, cfg_.num_experts);
        Close(); return false;
    }
    if (ep.top_k != 0 && ep.top_k != (uint32_t)cfg_.top_k) {
        std::fprintf(stderr, "[open-src] prologue top_k=%u disagrees with cfg top_k=%d\n", ep.top_k, cfg_.top_k);
        Close(); return false;
    }

    // One uniform, supported ggml dtype across every expert record (v1: F32).
    uint32_t dtype = sd.experts[0].gguf_type;
    for (const auto& e : sd.experts)
        if (e.gguf_type != dtype) {
            std::fprintf(stderr, "[open-src] mixed expert dtypes\n"); Close(); return false;
        }
    if (dtype != 0) {
        std::fprintf(stderr, "[open-src] unsupported expert dtype %u (v1 supports ggml F32=0; other types need the dequant bridge)\n", dtype);
        Close(); return false;
    }

    std::map<uint64_t, const index::TensorRecord*> tmap;
    for (const auto& t : sd.tensors) tmap[t.tensor_id] = &t;
    std::error_code fs_ec;
    const uint64_t fsize = std::filesystem::file_size(source_gguf, fs_ec);
    if (fs_ec) { std::fprintf(stderr, "[open-src] cannot size source\n"); Close(); return false; }

    // Resolve every (layer, expert, kind) record to a source extent; validate
    // dims against the config. layout 0: own expert tensor (offset 0 appended),
    // layout 1: slice of a merged *_exps tensor at parent + byte_offset.
    src_dir_.assign((size_t)cfg_.layers * cfg_.num_experts * 3, SourceSlice{});
    for (const auto& e : sd.experts) {
        const int layer = (int)e.layer_id, expert = (int)e.expert_id, kind = (int)e.tensor_kind;
        if (layer >= cfg_.layers || expert >= cfg_.num_experts) {
            std::fprintf(stderr, "[open-src] expert record out of cfg range: l=%d e=%d\n", layer, expert);
            Close(); return false;
        }
        auto pit = tmap.find(e.parent_tensor_id);
        if (pit == tmap.end()) { std::fprintf(stderr, "[open-src] parent tensor missing\n"); Close(); return false; }
        const index::TensorRecord& par = *pit->second;
        if (par.gguf_type != dtype) {
            std::fprintf(stderr, "[open-src] parent dtype mismatch on '%s'\n", par.name.c_str()); Close(); return false;
        }
        const int rows = kind == 2 ? cfg_.hidden : cfg_.intermediate;
        const int cols = kind == 2 ? cfg_.intermediate : cfg_.hidden;
        if (e.layout == 1) {
            if (par.rank != 3 || par.dims[0] != (uint64_t)cols || par.dims[1] != (uint64_t)rows ||
                par.dims[2] != (uint64_t)cfg_.num_experts) {
                std::fprintf(stderr, "[open-src] merged slice dims mismatch on '%s'\n", par.name.c_str()); Close(); return false;
            }
        } else {
            if (par.rank != 2 || par.dims[0] != (uint64_t)cols || par.dims[1] != (uint64_t)rows) {
                std::fprintf(stderr, "[open-src] expert tensor dims mismatch on '%s'\n", par.name.c_str()); Close(); return false;
            }
        }
        if (e.logical_bytes != (uint64_t)rows * cols * 4) {
            std::fprintf(stderr, "[open-src] slice byte size mismatch on '%s'\n", par.name.c_str()); Close(); return false;
        }
        const uint64_t off = par.source_offset + e.byte_offset;
        if (off + e.logical_bytes > fsize) {
            std::fprintf(stderr, "[open-src] slice out of source bounds on '%s'\n", par.name.c_str()); Close(); return false;
        }
        const size_t slot = (size_t)((uint64_t)(layer * cfg_.num_experts + expert) * 3 + kind);
        if (src_dir_[slot].bytes != 0) {
            std::fprintf(stderr, "[open-src] duplicate slice: l=%d e=%d k=%d\n", layer, expert, kind); Close(); return false;
        }
        src_dir_[slot].offset = off;
        src_dir_[slot].bytes = e.logical_bytes;
    }
    for (const auto& s : src_dir_)
        if (s.bytes == 0) { std::fprintf(stderr, "[open-src] expert dir incomplete\n"); Close(); return false; }

    // Eager per-slice CRC anchors: one read+hash pass over the expert payloads.
    // Later page-ins verify against these anchors (the sidecar stores checksums
    // per parent tensor, not per merged-expert slice).
    for (size_t i = 0; i < src_dir_.size(); i++) {
        auto res = reader_->ReadSync({src_dir_[i].offset, src_dir_[i].bytes, i});
        if (res.error_code != 0 || res.data.size() != src_dir_[i].bytes) {
            std::fprintf(stderr, "[open-src] expert slice read failed at slot %zu\n", i); Close(); return false;
        }
        src_dir_[i].crc = common::crc32c(res.data.data(), res.data.size());
    }

    file_bytes_ = fsize;
    source_mode_ = true;
    if (!ram_) SetRamBudget(256ull * 1024 * 1024);
    return true;
}

void PagedMoERunner::Close() {
    if (reader_) { reader_->Close(); reader_.reset(); }
    reader_raw_ = nullptr;
    dir_.clear();
    ram_pages_.clear();
    vram_alloc_for_chunk_.clear();
    stats_ = PagedMoEStats{};
    ram_ = std::make_unique<cache::AdaptiveCache>(256ull * 1024 * 1024);
}

bool PagedMoERunner::EnableGpu(gpu::IVramResidencyManager* residency, gpu::IVulkanUploadManager* uploader,
                               uint32_t device_local_mem_type, uint32_t host_visible_mem_type) {
    residency_ = residency;
    uploader_ = uploader;
    dev_local_mem_ = device_local_mem_type;
    host_visible_mem_ = host_visible_mem_type;
    return residency && uploader;
}

void PagedMoERunner::DisableGpu() {
    residency_ = nullptr;
    uploader_ = nullptr;
    vram_alloc_for_chunk_.clear();
    stats_.vram_resident_bytes = 0;
    stats_.gpu_allocs = 0;
    stats_.gpu_evictions = 0;
}

void PagedMoERunner::refresh_gpu_stats() {
    if (!residency_) return;
    auto st = residency_->GetStats();
    stats_.vram_resident_bytes = st.resident_bytes;
    stats_.gpu_evictions = st.evictions;
}

void PagedMoERunner::publish_to_gpu_if_enabled(uint64_t chunk_id, const std::vector<uint8_t>& bytes) {
    if (!residency_ || !uploader_) return;
    if (vram_alloc_for_chunk_.count(chunk_id)) return;
    auto alloc = residency_->Allocate(bytes.size(), dev_local_mem_);
    if (!alloc.has_value()) return; // budget refuses oversized chunks silently (counted as miss)
    stats_.gpu_allocs++;
    vram_alloc_for_chunk_[chunk_id] = alloc->allocation_id;
    auto t = uploader_->Upload(bytes.data(), bytes.size(), alloc->buffer, host_visible_mem_);
    if (t.fence != VK_NULL_HANDLE) uploader_->Wait(t);
}

void PagedMoERunner::note_gpu_use(uint64_t chunk_id) {
    if (!residency_) return;
    auto it = vram_alloc_for_chunk_.find(chunk_id);
    if (it != vram_alloc_for_chunk_.end()) residency_->MarkUsed(it->second);
}

bool PagedMoERunner::fetch_chunk(int layer, int expert, int tensor, std::vector<uint8_t>& out_bytes) {
    uint64_t chunk_id = ((uint64_t)layer * cfg_.num_experts + expert) * 3 + tensor;
    if (ram_ && ram_->find(chunk_id).has_value()) {
        stats_.cache_hits++;
        note_gpu_use(chunk_id);
        out_bytes = ram_pages_[chunk_id];
        if (ram_) stats_.ram_evictions = ram_->evictions();
        return true;
    }
    if (source_mode_) {
        const int rows = tensor == 2 ? cfg_.hidden : cfg_.intermediate;
        const int cols = tensor == 2 ? cfg_.intermediate : cfg_.hidden;
        const SourceSlice& s = src_dir_[(size_t)chunk_id];
        auto res = reader_->ReadSync({s.offset, s.bytes, chunk_id});
        if (res.error_code != 0 || res.data.size() != s.bytes) return false;
        if (common::crc32c(res.data.data(), res.data.size()) != s.crc) return false;
        stats_.disk_bytes_read += s.bytes;
        stats_.chunk_fetches++;
        last_fetch_raw_bytes_ = s.bytes;
        // Working representation: the raw F32 slice row-wise quantized. RAM
        // budget, GPU publish and prefetch all operate on the converted page.
        std::vector<uint8_t> conv((size_t)rows * quant::row_bytes(cols));
        quant::quantize_rowwise(reinterpret_cast<const float*>(res.data.data()), rows, cols, conv);
        if (!ram_ || !ram_->insert(chunk_id, conv.size(), ram_gen_)) return false;
        stats_.ram_evictions = ram_->evictions();
        ram_pages_[chunk_id] = std::move(conv);
        publish_to_gpu_if_enabled(chunk_id, ram_pages_[chunk_id]);
        refresh_gpu_stats();
        out_bytes = ram_pages_[chunk_id];
        return true;
    }
    const auto& d = dir_[(size_t)expert * 3 + tensor];
    auto res = reader_->ReadSync({d.offset, d.bytes, chunk_id});
    if (res.error_code != 0 || res.data.size() != d.bytes) return false;
    if (common::crc32c(res.data.data(), res.data.size()) != d.crc) return false;
    stats_.disk_bytes_read += d.bytes;
    stats_.chunk_fetches++;
    last_fetch_raw_bytes_ = d.bytes;
    if (!ram_ || !ram_->insert(chunk_id, d.bytes, ram_gen_)) return false;
    stats_.ram_evictions = ram_->evictions();
    ram_pages_[chunk_id] = res.data;
    publish_to_gpu_if_enabled(chunk_id, res.data);
    refresh_gpu_stats();
    out_bytes = std::move(res.data);
    return true;
}

bool PagedMoERunner::RunLayer(const std::vector<float>& x_in, int layer, std::vector<float>& out) {
    const int H = cfg_.hidden, I = cfg_.intermediate, E = cfg_.num_experts, K = cfg_.top_k;
    if ((int)x_in.size() != H || layer < 0 || layer >= cfg_.layers) return false;
    stats_.runs_completed++;

    // Router: dot scores -> softmax -> top-K -> normalized weights (positive-sum).
    stats_.router_calls++;
    std::vector<float> scores(E);
    for (int e = 0; e < E; e++) {
        const float* rw = router_w_.data() + ((size_t)layer * E + e) * H;
        float s = 0.f;
        for (int hh = 0; hh < H; hh++) s += rw[hh] * x_in[hh];
        scores[e] = s;
    }
    std::vector<std::pair<float, int>> ranked(E);
    for (int e = 0; e < E; e++) ranked[e] = {scores[e], e};
    std::sort(ranked.begin(), ranked.end(), [](auto& a, auto& b) { return a.first > b.first; });

    int use_k = std::min(K, E);
    std::vector<float> wsel(use_k);
    float mx = ranked[0].first;
    float sum = 0.f;
    for (int k = 0; k < E; k++) { ranked[k].first = std::exp(ranked[k].first - mx); sum += ranked[k].first; }
    float wsum = 0.f;
    for (int k = 0; k < use_k; k++) { ranked[k].first /= sum; wsum += ranked[k].first; }
    for (int k = 0; k < use_k; k++) wsel[k] = ranked[k].first / (wsum > 0.f ? wsum : 1.f);

    // Demand paging for top-K experts (gate/up/down per expert).
    std::vector<std::vector<uint8_t>> chunks((size_t)use_k * 3);
    for (int k = 0; k < use_k; k++) {
        int e = ranked[k].second;
        for (int t = 0; t < 3; t++) {
            if (!fetch_chunk(layer, e, t, chunks[(size_t)k * 3 + t])) return false;
        }
    }

    // Expert FFN over quant rows: h = silu(gate*x) * (up*x); y = down*h.
    // Two paths: Fp32Dequant (dot_row fused dequant) and Int8 (per-vector
    // activation quant + int32 accumulation + requant at each GEMV boundary).
    out.assign(H, 0.f);
    std::vector<float> hvec(I);
    std::vector<float> yoe(H);
    if (compute_mode_ == ComputeMode::Int8) {
        std::vector<int8_t> xq((size_t)H);
        float xs = 0.f;
        quant::quantize_vector_i8(x_in.data(), H, xq.data(), &xs);
        last_x_scale_ = xs;
        std::vector<int8_t> hxq((size_t)I);
        for (int k = 0; k < use_k; k++) {
            const uint8_t* gate = chunks[(size_t)k * 3 + 0].data();
            const uint8_t* up = chunks[(size_t)k * 3 + 1].data();
            const uint8_t* down = chunks[(size_t)k * 3 + 2].data();
            std::vector<float> g(I), u(I);
            quant::gemv_i8_rowwise(gate, I, H, xq.data(), xs, g.data());
            quant::gemv_i8_rowwise(up, I, H, xq.data(), xs, u.data());
            stats_.quant_gemv_rows += 2;
            for (int i = 0; i < I; i++) {
                hvec[i] = (g[i] / (1.f + std::exp(-g[i]))) * u[i];
            }
            quant::quantize_vector_i8(hvec.data(), I, hxq.data(), &last_x_scale_);
            quant::gemv_i8_rowwise(down, H, I, hxq.data(), last_x_scale_, yoe.data());
            stats_.quant_gemv_rows++;
            for (int hh = 0; hh < H; hh++) out[hh] += wsel[k] * yoe[hh];
        }
    } else {
        for (int k = 0; k < use_k; k++) {
            const uint8_t* gate = chunks[(size_t)k * 3 + 0].data();
            const uint8_t* up = chunks[(size_t)k * 3 + 1].data();
            const uint8_t* down = chunks[(size_t)k * 3 + 2].data();
            for (int i = 0; i < I; i++) {
                float gi = quant::dot_row(gate + (size_t)i * quant::row_bytes(H), x_in.data(), H);
                float ui = quant::dot_row(up + (size_t)i * quant::row_bytes(H), x_in.data(), H);
                hvec[i] = (gi / (1.f + std::exp(-gi))) * ui;
                stats_.quant_gemv_rows += 2;
            }
            for (int hh = 0; hh < H; hh++) {
                yoe[hh] = quant::dot_row(down + (size_t)hh * quant::row_bytes(I), hvec.data(), I);
                stats_.quant_gemv_rows++;
            }
            for (int hh = 0; hh < H; hh++) out[hh] += wsel[k] * yoe[hh];
        }
    }
    // Prefetch hook (after compute: predictions must never touch this run's outputs).
    if (prefetcher_) {
        std::vector<int> chosen((size_t)use_k);
        for (int k = 0; k < use_k; k++) chosen[(size_t)k] = ranked[k].second;
        run_prefetch(layer, chosen);
    }
    return true;
}

bool PagedMoERunner::expert_resident(int layer, int expert) const {
    if (!ram_) return false;
    for (int t = 0; t < 3; t++) {
        uint64_t id = ((uint64_t)layer * cfg_.num_experts + expert) * 3 + t;
        if (!ram_->find(id).has_value()) return false;
    }
    return true;
}

void PagedMoERunner::run_prefetch(int layer, const std::vector<int>& selected) {
    prefetch::IExpertPrefetcher* pf = prefetcher_;
    if (!pf || !ram_ || prefetch_max_experts_ <= 0) return;

    // Observe what the router actually did (this anchors the next prediction).
    std::vector<uint32_t> actual((size_t)selected.size());
    for (size_t i = 0; i < selected.size(); i++) actual[i] = (uint32_t)selected[i];
    pf->ObserveActual((uint32_t)layer, actual);

    // Warm the predicted next selection of this layer, most confident first.
    std::vector<prefetch::ExpertPrediction> preds = pf->Predict((uint32_t)layer);
    std::sort(preds.begin(), preds.end(),
              [](const prefetch::ExpertPrediction& a, const prefetch::ExpertPrediction& b) {
                  return a.confidence > b.confidence;
              });
    const uint64_t kBase = (uint64_t)layer * (uint64_t)cfg_.num_experts;
    uint64_t warmed = 0;
    for (const auto& pr : preds) {
        if (warmed >= (uint64_t)prefetch_max_experts_) break;
        const uint32_t e = pr.expert_id;
        if (e >= (uint32_t)cfg_.num_experts) continue; // hostile predictor: ignore out-of-range ids
        bool is_selected = false;
        for (int s : selected) if (s == (int)e) { is_selected = true; break; }
        if (is_selected) continue; // chunks fetched on the demand path this run already
        warmed++;
        for (int t = 0; t < 3; t++) {
            uint64_t id = (kBase + e) * 3 + t;
            if (ram_->find(id).has_value()) {
                note_gpu_use(id);
                continue;
            }
            std::vector<uint8_t> scratch; // bytes go into the RAM cache inside fetch_chunk
            if (fetch_chunk(layer, (int)e, t, scratch)) {
                stats_.prefetch_fetches++;
                stats_.prefetch_bytes_read += last_fetch_raw_bytes_;
            }
            // fetch failure (CRC/refusal) never fails the layer: hint only.
        }
        stats_.prefetch_events++;
    }
}

} } // namespaces
