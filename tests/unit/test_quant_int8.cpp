#define _CRT_SECURE_NO_WARNINGS
#include "moefs/moe/paged_moe.hpp"
#include "moefs/quant/q8.hpp"
#include <cstdio>
#include <cstring>
#include <cmath>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

using namespace moefs;

namespace {
const char* temp_blob() {
    static std::string p = (std::filesystem::temp_directory_path() / "opencode_int8_test.xb1").string();
    std::error_code ec;
    std::filesystem::create_directories(std::filesystem::path(p).parent_path(), ec);
    return p.c_str();
}
} // namespace

int main() {
    // exact int8 GEMV vs reference: hard bound check
    const int cols = 64, rows = 32;
    std::mt19937 g(4242);
    std::uniform_real_distribution<float> d(-1.f, 1.f);
    std::vector<float> w((size_t)rows * cols);
    for (auto& v : w) v = d(g);
    std::vector<uint8_t> packed;
    quant::quantize_rowwise(w.data(), rows, cols, packed);

    std::vector<float> x(cols);
    for (auto& v : x) v = d(g);
    std::vector<int8_t> xq(cols);
    float xs = 0.f;
    quant::quantize_vector_i8(x.data(), cols, xq.data(), &xs);

    std::vector<float> y_i8(rows), y_ref(rows);
    quant::gemv_i8_rowwise(packed.data(), rows, cols, xq.data(), xs, y_i8.data());
    quant::gemv_rowwise(packed.data(), rows, cols, x.data(), y_ref.data());

    for (int r = 0; r < rows; r++) {
        const uint8_t* row = packed.data() + (size_t)r * quant::row_bytes(cols);
        float ws;
        std::memcpy(&ws, row, 4);
        const int8_t* wq = reinterpret_cast<const int8_t*>(row + 4);
        float bound = quant::gemv_i8_error_bound(cols, ws, xs, wq);
        float diff = std::fabs(y_i8[r] - y_ref[r]);
        if (diff > bound) {
            std::printf("FAIL int8 gemv bound row %d: diff=%g bound=%g\n", r, diff, bound);
            return 1;
        }
        if (!std::isfinite(y_i8[r]) || !std::isfinite(y_ref[r])) {
            std::printf("FAIL nonfinite int8 gemv row %d\n", r);
            return 1;
        }
    }
    std::printf("[PASS] int8 GEMV within hard quant bound on all %d rows\n", rows);

    // int8 does pure integer accumulation: recompute one row's acc from raw ints
    {
        const uint8_t* row = packed.data();
        float ws; std::memcpy(&ws, row, 4);
        int32_t acc = 0;
        for (int c = 0; c < cols; c++) {
            int8_t wq = (int8_t)row[4 + c];
            acc += (int32_t)wq * (int32_t)xq[c];
        }
        float expect = (float)acc * ws * xs;
        if (std::fabs(expect - y_i8[0]) > 1e-6f) {
            std::printf("FAIL int accumulation mismatch: %g vs %g\n", expect, y_i8[0]);
            return 1;
        }
        std::printf("[PASS] int8 row 0 matches pure-int32 accumulation exactly\n");
    }

    // runner int8 mode: deterministic + within loose bound vs fp32 mode
    moefs::moe::PagedMoEConfig cfg;
    cfg.hidden = 8; cfg.intermediate = 16; cfg.num_experts = 4; cfg.top_k = 2; cfg.layers = 2;
    const std::string blob = temp_blob();
    std::vector<std::vector<uint8_t>> q8s((size_t)cfg.num_experts * 3);
    std::mt19937 rg(31337);
    std::uniform_real_distribution<float> rw(-0.5f, 0.5f);
    for (size_t k = 0; k < q8s.size(); k++) {
        int rows2 = (k % 3 == 2) ? cfg.hidden : cfg.intermediate;
        int cols2 = (k % 3 == 2) ? cfg.intermediate : cfg.hidden;
        std::vector<float> w2((size_t)rows2 * cols2);
        for (auto& v : w2) v = rw(rg);
        quant::quantize_rowwise(w2.data(), rows2, cols2, q8s[k]);
    }
    if (!moe::ExpertBlobWriter::write(blob, cfg, q8s)) { std::printf("FAIL blob write\n"); return 1; }

    moe::PagedMoERunner fp32m(cfg), i8m(cfg);
    if (!fp32m.Open(blob) || !i8m.Open(blob)) { std::printf("FAIL open\n"); return 1; }
    {
        std::mt19937 rr(31415);
        std::normal_distribution<float> rd(0.f, 0.05f);
        std::vector<float> wvec((size_t)cfg.layers * cfg.num_experts * cfg.hidden);
        for (auto& v : wvec) v = rd(rr);
        fp32m.SetRouterWeights(wvec);
        i8m.SetRouterWeights(wvec);
    }
    fp32m.SetRamBudget(64ull * 1024 * 1024);
    i8m.SetRamBudget(64ull * 1024 * 1024);
    i8m.SetComputeMode(moe::ComputeMode::Int8);

    std::mt19937 ig(777);
    std::normal_distribution<float> xd(0.f, 1.f);
    std::vector<float> xin((size_t)cfg.hidden);
    for (auto& v : xin) v = xd(ig);

    std::vector<float> o_fp32, o_i8, o_i8x;
    if (!fp32m.RunLayer(xin, 0, o_fp32)) { std::printf("FAIL fp32 run\n"); return 1; }
    if (!i8m.RunLayer(xin, 0, o_i8)) { std::printf("FAIL int8 run\n"); return 1; }
    int plain_bad = 0;
    for (int i = 0; i < cfg.hidden; i++) {
        float diff = std::fabs(o_fp32[i] - o_i8[i]);
        if (diff > 0.5f) plain_bad++;
        if (!std::isfinite(o_i8[i])) plain_bad = 99;
    }
    if (plain_bad) { std::printf("FAIL int8 runner output far from fp32 (%d bad)\n", plain_bad); return 1; }

    // determinism: int8 twice -> bitwise identical; and under tight budget too
    if (!i8m.RunLayer(xin, 0, o_i8x)) { std::printf("FAIL int8 rerun\n"); return 1; }
    for (int i = 0; i < cfg.hidden; i++)
        if (o_i8[i] != o_i8x[i]) { std::printf("FAIL int8 nondeterministic rerun\n"); return 1; }
    moe::PagedMoERunner tight(cfg);
    if (!tight.Open(blob)) { std::printf("FAIL tight open\n"); return 1; }
    {
        std::mt19937 rr(31415);
        std::normal_distribution<float> rd(0.f, 0.05f);
        std::vector<float> wvec((size_t)cfg.layers * cfg.num_experts * cfg.hidden);
        for (auto& v : wvec) v = rd(rr);
        tight.SetRouterWeights(wvec);
    }
    tight.SetRamBudget(200);
    tight.SetComputeMode(moe::ComputeMode::Int8);
    std::vector<float> o_t;
    if (!tight.RunLayer(xin, 0, o_t)) { std::printf("FAIL tight int8 run\n"); return 1; }
    for (int i = 0; i < cfg.hidden; i++)
        if (o_t[i] != o_i8[i]) { std::printf("FAIL int8 differs under forced eviction\n"); return 1; }
    std::printf("[PASS] int8 runner deterministic (rerun + eviction-pressure identical)\n");
    std::printf("\nINT8_GEMM: PASS\n");
    return 0;
}
