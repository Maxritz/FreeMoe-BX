#define _CRT_SECURE_NO_WARNINGS
// Prefetch predictor tests:
//  - unit: first-order per-layer Markov transitions, sticky fallback, cold
//    silence, per-layer isolation, confidence values;
//  - integration: hooked into PagedMoERunner the prefetcher must never change
//    outputs (bitwise), must respect the per-run expert bound, must ignore
//    hostile predictions, and must beat plain LRU on demand-phase disk reads
//    under a trained alternation workload at equal eviction pressure.
#include "moefs/moe/paged_moe.hpp"
#include "moefs/prefetch/prefetch.hpp"
#include "moefs/quant/q8.hpp"
#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

using namespace moefs;

namespace {

int fail(const char* why) { std::printf("FAIL %s\n", why); std::fflush(stdout); return 1; }
int expect(bool cond, const char* why) { if (!cond) return fail(why); return 0; }

// Spy wrapper: records what the runner actually observed and delegates to a
// real HistoryPrefetcher so Predict stays authentic.
struct SpyPrefetcher : prefetch::IExpertPrefetcher {
    prefetch::HistoryPrefetcher inner;
    std::vector<std::vector<uint32_t>> seen;      // observed selection sets, in order
    std::vector<uint32_t> layers;
    std::vector<prefetch::ExpertPrediction> Predict(uint32_t layer) override { return inner.Predict(layer); }
    void ObserveActual(uint32_t layer, const std::vector<uint32_t>& e) override {
        seen.push_back(e);
        layers.push_back(layer);
        inner.ObserveActual(layer, e);
    }
};

// Adversarial predictor: out-of-range expert ids and a huge candidate list.
struct HostilePrefetcher : prefetch::IExpertPrefetcher {
    std::vector<prefetch::ExpertPrediction> Predict(uint32_t) override {
        std::vector<prefetch::ExpertPrediction> v;
        for (int i = 0; i < 100; i++) v.push_back({(uint32_t)(99999 + i), 1.0f});
        return v;
    }
    void ObserveActual(uint32_t, const std::vector<uint32_t>&) override {}
};

std::string temp_dir() {
    namespace fs = std::filesystem;
    fs::path base = fs::temp_directory_path() / "opencode_prefetch_test";
    std::error_code ec; fs::create_directories(base, ec);
    return base.string();
}

// Router weights engineered for unit vectors: x=(1,0,...) selects {0,1};
// x=(0,1,0,...) selects {2,3}. All other weight columns are zero.
std::vector<float> engineered_router(const moe::PagedMoEConfig& cfg) {
    std::vector<float> w((size_t)cfg.layers * cfg.num_experts * cfg.hidden, 0.f);
    const int H = cfg.hidden;
    // col 0
    w[(size_t)0 * H + 0] = 0.9f;   // e0 -> 0.9
    w[(size_t)1 * H + 0] = 0.8f;   // e1 -> 0.8
    w[(size_t)2 * H + 0] = -0.9f;  // e2
    w[(size_t)3 * H + 0] = -0.9f;  // e3
    // col 1
    w[(size_t)1 * H + 1] = -0.9f;  // e0 on x_b
    w[(size_t)0 * H + 1] = -0.9f;  // e1 on x_b
    w[(size_t)2 * H + 1] = 0.9f;   // e2 -> 0.9
    w[(size_t)3 * H + 1] = 0.8f;   // e3 -> 0.8
    return w;
}

std::vector<float> unit_x(int which, int H) {
    std::vector<float> x((size_t)H, 0.f);
    x[(size_t)which] = 1.f;
    return x;
}

} // namespace

int main() {
    // ---------------- unit: predictor ----------------
    {
        prefetch::HistoryPrefetcher pf;
        if (int r = expect(pf.Predict(0).empty(), "cold Predict must be empty")) return r;

        pf.ObserveActual(0, {1, 2});
        auto p = pf.Predict(0);
        if (int r = expect(p.size() == 2 && p[0].expert_id == 1 && p[1].expert_id == 2,
                           "single observation: sticky fallback returns the observed set")) return r;
        for (auto& q : p)
            if (int r = expect(q.confidence >= 0.f && q.confidence <= 1.f, "confidence out of range")) return r;
        if (int r = expect(p[0].confidence < 0.5f, "sticky fallback must be low-confidence")) return r;

        // alternation: a={1,2} b={5} — after re-observing {1,2}, the Markov
        // successor of {1,2} is {5} (transition count 1/1).
        pf.ObserveActual(0, {5});
        pf.ObserveActual(0, {1, 2});
        p = pf.Predict(0);
        if (int r = expect(p.size() == 1 && p[0].expert_id == 5,
                           "trained alternation predicts the successor set")) return r;
        if (int r = expect(p[0].confidence == 1.f, "unique successor confidence should be 1.0")) return r;
        // after {5}: successor {1,2}
        pf.ObserveActual(0, {5});
        p = pf.Predict(0);
        if (int r = expect(p.size() == 2 && p[0].expert_id == 1 && p[1].expert_id == 2,
                           "successor of {5} is the {1,2} set (sorted order)")) return r;

        // per-layer isolation
        if (int r = expect(pf.Predict(7).empty(), "unobserved layer predicts nothing")) return r;

        // heavier training dominates the higher count: a={9} b={3}
        prefetch::HistoryPrefetcher pf2;
        for (int i = 0; i < 5; i++) { pf2.ObserveActual(0, {9}); pf2.ObserveActual(0, {3}); }
        pf2.ObserveActual(0, {9});
        pf2.ObserveActual(0, {4});   // rare deviation
        pf2.ObserveActual(0, {9});
        auto p2 = pf2.Predict(0);    // anchor {9}: successors {3}(5) and {4}(1)
        if (int r = expect(p2[0].expert_id == 3 && p2[0].confidence < 1.f,
                           "frequent successor wins and carries reduced confidence")) return r;
        std::printf("[PASS] predictor: transitions, sticky fallback, isolation, confidence\n"); std::fflush(stdout);
    }

    // ---------------- integration ----------------
    const std::string blob = temp_dir() + "/prefetch_blob.xb1";
    moe::PagedMoEConfig cfg;
    cfg.hidden = 8; cfg.intermediate = 16; cfg.num_experts = 4; cfg.top_k = 2; cfg.layers = 1;

    {
        std::mt19937 g(1234);
        std::uniform_real_distribution<float> d(-0.5f, 0.5f);
        std::vector<std::vector<uint8_t>> q8((size_t)cfg.num_experts * 3);
        for (int e = 0; e < cfg.num_experts; e++)
            for (int t = 0; t < 3; t++) {
                int rows = t == 2 ? cfg.hidden : cfg.intermediate;
                int cols = t == 2 ? cfg.intermediate : cfg.hidden;
                std::vector<float> w((size_t)rows * cols);
                for (auto& v : w) v = d(g);
                quant::quantize_rowwise(w.data(), rows, cols, q8[(size_t)e * 3 + t]);
            }
        if (!moe::ExpertBlobWriter::write(blob, cfg, q8)) return fail("blob write");
    }

    const auto rw = engineered_router(cfg);
    const std::vector<float> xa = unit_x(0, cfg.hidden);
    const std::vector<float> xb = unit_x(1, cfg.hidden);
    const int ITERS = 12;
    const uint64_t SHARE_BUDGET = 1600; // < one full working set of both top-2 sets (2176)

    moe::PagedMoERunner with_pf(cfg), without_pf(cfg), tight_pf(cfg);
    SpyPrefetcher spy;
    HostilePrefetcher hostile;
    if (!with_pf.Open(blob) || !without_pf.Open(blob) || !tight_pf.Open(blob)) return fail("opens");
    with_pf.SetRouterWeights(rw);  without_pf.SetRouterWeights(rw);  tight_pf.SetRouterWeights(rw);
    with_pf.SetRamBudget(SHARE_BUDGET); without_pf.SetRamBudget(SHARE_BUDGET); tight_pf.SetRamBudget(200);
    with_pf.SetPrefetcher(&spy);

    std::vector<std::vector<float>> out_pf(ITERS), out_nopf(ITERS), out_tight;
    uint64_t disk_nodes = 0;
    for (int i = 0; i < ITERS; i++) {
        const std::vector<float>& x = (i % 2 == 0) ? xa : xb;
        if (!with_pf.RunLayer(x, 0, out_pf[(size_t)i])) return fail("pf run failed");
        if (!without_pf.RunLayer(x, 0, out_nopf[(size_t)i])) return fail("no-pf run failed");
        for (int h = 0; h < cfg.hidden; h++)
            if (out_pf[(size_t)i][(size_t)h] != out_nopf[(size_t)i][(size_t)h])
                return fail("prefetch changed outputs (bitwise)");
        disk_nodes += without_pf.stats().disk_bytes_read;
    }
    (void)disk_nodes; // kept for potential per-iteration diagnostics
    {
        std::vector<float> o; // tight-budget outputs match too
        for (int i = 0; i < ITERS; i++) {
            const std::vector<float>& x = (i % 2 == 0) ? xa : xb;
            if (!tight_pf.RunLayer(x, 0, o)) return fail("tight pf run failed");
            for (int h = 0; h < cfg.hidden; h++)
                if (o[(size_t)h] != out_pf[(size_t)i][(size_t)h]) return fail("tight pf mismatched outputs");
        }
    }

    // The runner observed exactly the alternating engineered sets.
    const std::vector<uint32_t> set_a = {0, 1}, set_b = {2, 3};
    if (int r = expect(spy.layers.size() == (size_t)ITERS, "spy missed observations")) return r;
    for (size_t i = 0; i < spy.seen.size(); i++) {
        std::vector<uint32_t> sorted(spy.seen[i]);
        std::sort(sorted.begin(), sorted.end());
        const bool is_a = sorted == set_a, is_b = sorted == set_b;
        if (!is_a && !is_b) {
            std::printf("FAIL observed set %zu = {%u,%u}\n", i, sorted[0], sorted[1]);
            return 1;
        }
    }
    if (int r = expect(with_pf.stats().prefetch_events > 0 && with_pf.stats().prefetch_fetches > 0,
                       "prefetcher never warmed anything")) return r;

    // Value: at equal budget, trained prefetch must not be worse on demand
    // reads than plain LRU; deterministic, so an exact inequality on totals is
    // safe. Note: raw disk_bytes_read includes the prefetcher's own warm reads
    // (those displace thrash); demand reads = total − prefetch bytes.
    const uint64_t demand_pf = with_pf.stats().disk_bytes_read - with_pf.stats().prefetch_bytes_read;
    std::printf("[measured] budget %llu B: demand-with-pf=%llu warm=%llu total=%llu vs without-pf=%llu\n",
                (unsigned long long)SHARE_BUDGET,
                (unsigned long long)demand_pf,
                (unsigned long long)with_pf.stats().prefetch_bytes_read,
                (unsigned long long)with_pf.stats().disk_bytes_read,
                (unsigned long long)without_pf.stats().disk_bytes_read);
    if (int r = expect(with_pf.stats().prefetch_bytes_read > 0, "prefetcher never warmed anything on disk")) return r;
    if (int r = expect(demand_pf < without_pf.stats().disk_bytes_read,
                       "trained prefetch must reduce demand-phase disk reads at equal budget")) return r;
    if (int r = expect(without_pf.stats().prefetch_events == 0, "no-prefetch runner leaked stats")) return r;
    std::printf("[PASS] integration: outputs bitwise invariant; observed sets = engineered alternation; demand reads %llu < thrash %llu\n",
                (unsigned long long)demand_pf,
                (unsigned long long)without_pf.stats().disk_bytes_read);

    // Hostile predictor: 100 out-of-range predictions must be ignored (bounded,
    // no crash, no output drift), and disable-by-null still fine.
    moe::PagedMoERunner hostile_run(cfg);
    if (!hostile_run.Open(blob)) return fail("hostile open");
    hostile_run.SetRouterWeights(rw);
    hostile_run.SetRamBudget(SHARE_BUDGET);
    hostile_run.SetPrefetcher(&hostile);
    hostile_run.SetPrefetchMaxExperts(1);
    for (int i = 0; i < 3; i++) {
        const std::vector<float>& x = (i % 2 == 0) ? xa : xb;
        std::vector<float> o;
        if (!hostile_run.RunLayer(x, 0, o)) return fail("hostile run failed");
        for (int h = 0; h < cfg.hidden; h++)
            if (o[(size_t)h] != out_nopf[(size_t)i][(size_t)h]) return fail("hostile predictor changed outputs");
    }
    if (int r = expect(hostile_run.stats().prefetch_fetches == 0, "hostile predictions must fetch nothing")) return r;
    if (int r = expect(hostile_run.stats().prefetch_events <= 3, "hostile warming must respect expert bound")) return r;

    // Bound = 0 disables warming entirely.
    with_pf.SetPrefetchMaxExperts(0);
    uint64_t ev_before = with_pf.stats().prefetch_events;
    for (int i = 0; i < 2; i++) {
        const std::vector<float>& x = (i % 2 == 0) ? xa : xb;
        std::vector<float> o;
        if (!with_pf.RunLayer(x, 0, o)) return fail("bounded run failed");
    }
    if (int r = expect(with_pf.stats().prefetch_events == ev_before, "bound 0 must disable warming")) return r;

    std::printf("\nPREFETCH: PASS\n");
    return 0;
}
