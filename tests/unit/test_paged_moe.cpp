#define _CRT_SECURE_NO_WARNINGS
#include "moefs/moe/paged_moe.hpp"
#include "moefs/quant/q8.hpp"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

using namespace moefs;

namespace {
std::string temp_blob_path() {
    std::filesystem::path p = std::filesystem::temp_directory_path() / "opencode_paged_moe_test.xb1";
    std::error_code ec;
    std::filesystem::create_directories(p.parent_path(), ec);
    return p.string();
}

moefs::moe::PagedMoEConfig demo_cfg() {
    moefs::moe::PagedMoEConfig c;
    c.hidden = 8; c.intermediate = 16; c.num_experts = 4; c.top_k = 2; c.layers = 2;
    return c;
}

// Deterministic expert weights: seeded uniform [-0.5, 0.5]; returns quantized packing.
void build_experts(const moefs::moe::PagedMoEConfig& cfg, uint32_t seed,
                   std::vector<std::vector<uint8_t>>& q8_packed,
                   std::vector<std::vector<float>>& final_float, // dequantized view of the same packing
                   std::vector<std::vector<float>>& source_float // original float before quantization
                   ) {
    const int H = cfg.hidden, I = cfg.intermediate, E = cfg.num_experts;
    q8_packed.assign((size_t)E * 3, {});
    final_float.assign((size_t)E * 3, {});
    source_float.assign((size_t)E * 3, {});
    for (int e = 0; e < E; e++) {
        for (int t = 0; t < 3; t++) {
            // same layout as gate/up/down: (I x H), (I x H), (H x I)
            int rows = t == 2 ? H : I;
            int cols = t == 2 ? I : H;
            std::vector<float> w((size_t)rows * cols);
            static thread_local std::mt19937 gen(seed);
            std::uniform_real_distribution<float> d(-0.5f, 0.5f);
            for (auto& v : w) v = d(gen);
            source_float[(size_t)e * 3 + t] = w;
            quant::quantize_rowwise(w.data(), rows, cols, q8_packed[(size_t)e * 3 + t]);
            quant::dequantize_rowwise(q8_packed[(size_t)e * 3 + t].data(), rows, cols,
                                      final_float[(size_t)e * 3 + t]);
        }
    }
    (void)0;
}

void set_router_weights(moe::PagedMoERunner& r, const moe::PagedMoEConfig& cfg, uint32_t seed) {
    std::mt19937 gen(seed);
    std::normal_distribution<float> d(0.f, 0.05f);
    std::vector<float> w((size_t)cfg.layers * cfg.num_experts * cfg.hidden);
    for (auto& v : w) v = d(gen);
    r.SetRouterWeights(w);
}

std::vector<float> make_x(const moefs::moe::PagedMoEConfig& cfg, int layer, int step) {
    std::mt19937 gen(1000u * step + 17u + layer);
    std::normal_distribution<float> d(0.f, 1.f);
    std::vector<float> x(cfg.hidden);
    for (auto& v : x) v = d(gen);
    return x;
}
} // namespace

int main() {
    const std::string blob = temp_blob_path();
    const moefs::moe::PagedMoEConfig cfg = demo_cfg();

    std::vector<std::vector<uint8_t>> q8;
    std::vector<std::vector<float>> deq_float, src_float;
    uint32_t seed = 77;
    build_experts(cfg, seed, q8, deq_float, src_float);

    const int H = cfg.hidden, I = cfg.intermediate, E = cfg.num_experts;
    // Per-row quantization guarantee: |w - q*s*scale| <= 0.5 * scale (symmetric, maxabs scale).
    for (int e = 0; e < E; e++) {
        for (int t = 0; t < 3; t++) {
            int rows = t == 2 ? H : I, cols = t == 2 ? I : H;
            const float* src = src_float[(size_t)e * 3 + t].data();
            const float* deq = deq_float[(size_t)e * 3 + t].data();
            for (int r = 0; r < rows; r++) {
                float mx = 0.f; // recompute scale source (maxabs) for the row bound
                for (int c = 0; c < cols; c++) mx = std::max(mx, std::fabs(src[(size_t)r * cols + c]));
                const float scale = mx > 0.f ? mx / 127.0f : 1e-8f;
                for (int c = 0; c < cols; c++) {
                    float diff = std::fabs(src[(size_t)r * cols + c] - deq[(size_t)r * cols + c]);
                    if (diff > 0.5f * scale + 1e-6f) {
                        std::printf("FAIL quant bound e=%d t=%d r=%d c=%d diff=%g>=%g\n",
                                    e, t, r, c, diff, 0.5f * scale);
                        return 1;
                    }
                }
            }
        }
    }
    std::printf("[PASS] row-wise Q8 error bound (0.5*scale) holds for all expert rows\n");

    // blob: write once, verify writer+loader metadata agree.
    if (!moe::ExpertBlobWriter::write(blob, cfg, q8)) { std::printf("FAIL blob write\n"); return 1; }

    moe::PagedMoERunner big(cfg);
    if (!big.Open(blob, "buffered")) { std::printf("FAIL open buffered\n"); return 1; }
    set_router_weights(big, cfg, 5);
    big.SetRamBudget(64ull * 1024 * 1024); // generous: warm-cache path

    moe::PagedMoERunner tight(cfg);
    if (!tight.Open(blob, "buffered")) { std::printf("FAIL open buffered/tight\n"); return 1; }
    set_router_weights(tight, cfg, 5);
    tight.SetRamBudget(200); // fits one 192 B chunk: every insert evicts the previous one

    std::vector<float> x = make_x(cfg, 0, 0);
    std::vector<float> o_big, o_tight, o_big2;
    if (!big.RunLayer(x, 0, o_big)) { std::printf("FAIL RunLayer big\n"); return 1; }
    if (!tight.RunLayer(x, 0, o_tight)) { std::printf("FAIL RunLayer tight\n"); return 1; }
    for (int i = 0; i < H; i++)
        if (o_big[i] != o_tight[i]) {
            std::printf("FAIL determinism under eviction at %d: %g vs %g\n", i, o_big[i], o_tight[i]);
            return 1;
        }
    std::printf("[PASS] identical outputs with 64 MiB vs 200 B RAM budget (eviction-pressure path)\n");

    // Hot-path: the same layer hit again reads nothing from disk.
    const auto before_hits = big.stats().cache_hits;
    const auto before_bytes = big.stats().disk_bytes_read;
    if (!big.RunLayer(x, 0, o_big2)) { std::printf("FAIL RunLayer big warm\n"); return 1; }
    if (big.stats().disk_bytes_read != before_bytes) {
        std::printf("FAIL warm run paged %llu extra bytes\n",
                    (unsigned long long)(big.stats().disk_bytes_read - before_bytes));
        return 1;
    }
    // top_k=2 with 3 chunks each and both experts already resident from the previous run.
    if (big.stats().cache_hits != before_hits + 6) {
        std::printf("FAIL warm-run expected 6 cache hits, got %llu -> %llu\n",
                    (unsigned long long)before_hits, (unsigned long long)big.stats().cache_hits);
        return 1;
    }
    bool same = true;
    for (int i = 0; i < H; i++) if (o_big[i] != o_big2[i]) same = false;
    if (!same) { std::printf("FAIL warm run differs\n"); return 1; }
    std::printf("[PASS] warm rerun fully served from cache (disk bytes unchanged, 6 hits)\n");

    // top_k honored: each cold RunLayer fetches exactly top_k*3 chunk ids for that layer.
    const auto layer0_fetches = big.stats().chunk_fetches;
    const std::vector<float> y0 = make_x(cfg, 1, 0);
    std::vector<float> o_x;
    if (!big.RunLayer(y0, 1, o_x)) { std::printf("FAIL RunLayer layer1\n"); return 1; }
    if (big.stats().chunk_fetches - layer0_fetches != 6) { // layer 1 is cold: top_k * 3 tensors
        std::printf("FAIL layer1 cold fetches = %llu wanted 6\n",
                    (unsigned long long)(big.stats().chunk_fetches - layer0_fetches));
        return 1;
    }
    const auto l1_bytes = big.stats().disk_bytes_read;
    const auto l1_hits_pre = big.stats().cache_hits;
    std::vector<float> o_x2;
    if (!big.RunLayer(y0, 1, o_x2)) { std::printf("FAIL RunLayer layer1 warm\n"); return 1; }
    if (big.stats().disk_bytes_read != l1_bytes || big.stats().cache_hits != l1_hits_pre + 6) {
        std::printf("FAIL layer1 warm rerun: disk=%llu->%llu hits=%llu\n",
                    (unsigned long long)l1_bytes, (unsigned long long)big.stats().disk_bytes_read,
                    (unsigned long long)big.stats().cache_hits);
        return 1;
    }
    std::printf("[PASS] cold layer fetches top_k*3 tensors; warm rerun fully cached\n");

    big.Close();
    tight.Close();

    // Cross-mode: unbuffered I/O must agree byte-wise with buffered path.
    moe::PagedMoERunner unb(cfg);
    if (!unb.Open(blob, "unbuffered")) { std::printf("FAIL open unbuffered\n"); return 1; }
    set_router_weights(unb, cfg, 5);
    unb.SetRamBudget(64ull * 1024 * 1024);
    std::vector<float> o_unb;
    if (!unb.RunLayer(x, 0, o_unb)) { std::printf("FAIL RunLayer unbuffered\n"); return 1; }
    for (int i = 0; i < H; i++)
        if (o_unb[i] != o_big[i]) { std::printf("FAIL unbuffered-vs-buffered at %d\n", i); return 1; }
    unb.Close();
    std::printf("[PASS] unbuffered paging equals buffered paging byte-for-byte\n");

    // Corruption rejection: flip one payload byte -> CRC check fails the layer.
    {
        std::error_code ec;
        FILE* f = std::fopen(blob.c_str(), "r+b");
        if (!f) { std::printf("FAIL reopen for corruption\n"); return 1; }
        // Corrupt the first byte of each payload (gate of every expert):
        // payloads are packed expert-major (gate@0, up@192, down@384) with
        // known strides for the deterministic test config.
        long payload_off = 56 + (long)(E * 3) * 24;
        int rows_gate = I, cols_gate = H;
        long gate_len = (long)rows_gate * (4 + cols_gate);
        int rows_down = H, cols_down = I;
        long down_len = (long)rows_down * (4 + cols_down);
        long expert_stride = gate_len * 2 + down_len;
        for (int e = 0; e < E; e++) {
            std::fseek(f, payload_off + (long)e * expert_stride + 10, SEEK_SET);
            unsigned char b; std::fread(&b, 1, 1, f);
            std::fseek(f, payload_off + (long)e * expert_stride + 10, SEEK_SET);
            b ^= 0x80u; std::fwrite(&b, 1, 1, f);
        }
        std::fclose(f);

        moe::PagedMoERunner bad(cfg);
        if (!bad.Open(blob, "buffered")) { std::printf("FAIL open corrupt\n"); return 1; }
        bad.SetRamBudget(64ull * 1024 * 1024);
        std::vector<float> ignore;
        if (bad.RunLayer(x, 0, ignore)) {
            std::printf("FAIL corrupted payload accepted\n");
            return 1;
        }
        bad.Close();
        std::printf("[PASS] corrupted payload rejected by CRC32C\n");
    }
    std::printf("\nPAGED_MOE: PASS\n");
    return 0;
}
