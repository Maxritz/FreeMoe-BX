#define _CRT_SECURE_NO_WARNINGS
// Paged consumption of sidecar expert entries: OpenSource bridges the paging
// loop to a .moefs expert dir over a synthetic MoE GGUF with controlled F32
// weights. The blob path is built from the exact floats overlaid into the
// GGUF, so source-mode paging must be bitwise identical to .xb1 blob paging —
// under buffered and unbuffered I/O and under eviction pressure. Also verifies
// the safety envelope: tampered sidecar rejected, prologue/config mismatch
// rejected, post-open source corruption fails the layer, dense source without
// an expert dir rejected.
#include "synth_gguf.hpp"
#include "moefs/index/sidecar.hpp"
#include "moefs/moe/paged_moe.hpp"
#include "moefs/gguf/gguf_reader.hpp"
#include "moefs/quant/q8.hpp"
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <string>
#include <vector>

using namespace moefs;

namespace {

const int H = 8, I = 16, E = 4, K = 2, L = 2;

moefs::moe::PagedMoEConfig cfg() {
    moefs::moe::PagedMoEConfig c;
    c.hidden = H; c.intermediate = I; c.num_experts = E; c.top_k = K; c.layers = L;
    return c;
}

int fail(const char* why) { std::printf("FAIL %s\n", why); return 1; }
int expect(bool cond, const char* why) { if (!cond) return fail(why); return 0; }

std::string expert_name(int layer, int expert, int kind, bool merged) {
    const std::string kind_str =
        (std::vector<std::string>{"ffn_gate", "ffn_up", "ffn_down"})[(size_t)kind] + (merged ? "_exps" : "");
    std::string name = "blk." + std::to_string(layer) + "." + kind_str;
    if (!merged) name += "." + std::to_string(expert);
    return name + ".weight";
}

// Deterministic per-matrix weights (order-independent seeding). The blob path
// shares one expert matrix set across layers (.xb1 dir is [E*3]), so the
// overlay is layer-uniform: layout differences stay, value differences do not.
void gen_matrix(int expert, int kind, int rows, int cols, std::vector<float>& w) {
    std::mt19937 gen((uint32_t)((unsigned)expert * 37u + (unsigned)kind * 7u + 555u));
    std::uniform_real_distribution<float> d(-0.5f, 0.5f);
    w.assign((size_t)rows * cols, 0.f);
    for (auto& v : w) v = d(gen);
}

void set_router(moe::PagedMoERunner& r) {
    std::mt19937 gen(5);
    std::normal_distribution<float> d(0.f, 0.05f);
    std::vector<float> w((size_t)L * E * H);
    for (auto& v : w) v = d(gen);
    r.SetRouterWeights(w);
}

std::vector<float> make_x(int layer, int step) {
    std::mt19937 gen(1000u * step + 17u + layer);
    std::normal_distribution<float> d(0.f, 1.f);
    std::vector<float> x(H);
    for (auto& v : x) v = d(gen);
    return x;
}

void flip_byte(const std::string& path, uint64_t offset) {
    std::fstream f(path, std::ios::binary | std::ios::in | std::ios::out);
    if (!f) { std::printf("FAIL flip open (share violation?) %s @%llu\n", path.c_str(), (unsigned long long)offset); return; }
    f.seekg(offset); char b = 0; f.read(&b, 1);
    f.seekp(offset); b ^= 0x5A; f.write(&b, 1);
}

} // namespace

int main() {
    namespace fs = std::filesystem;
    fs::path base = fs::temp_directory_path() / "opencode_paged_source_test";
    std::error_code ec; fs::create_directories(base, ec);
    const std::string gguf = (base / "synth_moe.gguf").string();
    const std::string sidecar = (base / "synth_moe.moefs").string();
    const std::string blob = (base / "synth_blob.xb1").string();
    std::string serr;

    // ---- synthetic MoE GGUF: layer 0 per-expert tensors, layer 1 merged ----
    std::vector<synthgguf::Spec> specs;
    specs.push_back({"dense_head.weight", {H, H}, 0});
    for (int e = 0; e < E; e++) {
        specs.push_back({expert_name(0, e, 0, false), {H, I}, 0}); // ne0=H (cols), ne1=I (rows)
        specs.push_back({expert_name(0, e, 1, false), {H, I}, 0});
        specs.push_back({expert_name(0, e, 2, false), {I, H}, 0}); // ne0=I (cols), ne1=H (rows)
    }
    specs.push_back({expert_name(1, 0, 0, true), {H, I, (uint64_t)E}, 0});
    specs.push_back({expert_name(1, 0, 1, true), {H, I, (uint64_t)E}, 0});
    specs.push_back({expert_name(1, 0, 2, true), {I, H, (uint64_t)E}, 0});
    specs.push_back({"blk.1.tail.weight", {H, H}, 0});
    std::vector<synthgguf::Kv> kvs = {
        synthgguf::Kv::str("general.architecture", "synthmoe"),
        synthgguf::Kv::u32("synthmoe.expert_count", E),
        synthgguf::Kv::u32("synthmoe.expert_used_count", K),
    };
    if (!synthgguf::write(gguf, kvs, specs, 7)) return fail("synth write");

    // ---- overlay controlled F32 weights over the expert payload regions ----
    gguf::GgufFile gf = gguf::GgufReader::open(gguf);
    std::map<std::string, const gguf::GgufTensorInfo*> tinfo;
    for (const auto& t : gf.tensors) tinfo[t.name] = &t;
    std::vector<std::vector<float>> w32((size_t)L * E * 3);
    std::fstream f(gguf, std::ios::binary | std::ios::in | std::ios::out);
    if (!f) return fail("overlay open");

    for (int e = 0; e < E; e++)
        for (int k = 0; k < 3; k++) {
            const int rows = k == 2 ? H : I, cols = k == 2 ? I : H;
            gen_matrix(e, k, rows, cols, w32[(size_t)e * 3 + k]);
            auto it = tinfo.find(expert_name(0, e, k, false));
            if (it == tinfo.end()) return fail("missing layer-0 expert tensor");
            const gguf::GgufTensorInfo& ti = *it->second;
            if (ti.type != 0 || ti.dims[0] != (uint64_t)cols || ti.dims[1] != (uint64_t)rows)
                return fail("layer-0 dims/type");
            uint64_t numel = 1; for (uint64_t d : ti.dims) numel *= d;
            if (numel != (uint64_t)rows * cols) return fail("layer-0 numel");
            f.seekp((long long)(gf.data_offset + ti.offset));
            f.write((const char*)w32[(size_t)e * 3 + k].data(), (std::streamsize)(numel * 4));
        }
    for (int k = 0; k < 3; k++) {
        const int rows = k == 2 ? H : I, cols = k == 2 ? I : H;
        auto it = tinfo.find(expert_name(1, 0, k, true));
        if (it == tinfo.end()) return fail("missing merged expert tensor");
        const gguf::GgufTensorInfo& ti = *it->second;
        if (ti.type != 0 || ti.dims[0] != (uint64_t)cols || ti.dims[1] != (uint64_t)rows || ti.dims[2] != (uint64_t)E)
            return fail("layer-1 merged dims/type");
        const uint64_t stride = (uint64_t)rows * cols * 4;
        for (int e = 0; e < E; e++) {
            gen_matrix(e, k, rows, cols, w32[(size_t)((E + e) * 3 + k)]);
            f.seekp((long long)(gf.data_offset + ti.offset + (uint64_t)e * stride));
            f.write((const char*)w32[(size_t)((E + e) * 3 + k)].data(), (std::streamsize)stride);
        }
    }
    f.close();
    std::printf("[PASS] controlled F32 weights overlaid into synthetic MoE GGUF\n");

    // ---- sidecar over the edited source, structural sanity ----
    if (!index::SidecarWriter::write(sidecar, gguf::GgufReader::open(gguf), gguf)) return fail("sidecar write");
    index::SidecarData sd;
    if (!index::SidecarReader::read_full(sidecar, sd, &serr)) {
        std::printf("FAIL read_full: %s\n", serr.c_str()); return 1;
    }
    if (int r = expect(sd.tensors.size() == 17 && sd.chunks.size() == 17 && sd.experts.size() == 24,
                       "tensor/chunk/expert record counts wrong")) return r;
    if (int r = expect(sd.experts_prologue.num_layers == 2 && sd.experts_prologue.num_experts == 4 &&
                       sd.experts_prologue.top_k == 2, "prologue wrong")) return r;
    if (!index::SidecarReader::verify(sidecar, gguf.c_str(), &serr)) {
        std::printf("FAIL sidecar verify: %s\n", serr.c_str()); return 1;
    }
    // merged layer-1 records: byte_offset == expert * slice stride, single dtype
    for (const auto& e : sd.experts)
        if (e.gguf_type != 0) return fail("expert record dtype not F32");
    for (const auto& e : sd.experts)
        if (e.layout == 1 && e.byte_offset != (uint64_t)e.expert_id * 512)
            return fail("merged byte_offset wrong");
    std::printf("[PASS] sidecar expert dir valid (24 records, prologue 2/4/2, verify ok)\n");

    // ---- blob built from the exact same floats -> the equivalence oracle ----
    // (.xb1 stores one [E*3] expert dir shared by all layers; layer-uniform
    // overlay above makes the source equivalent to exactly this packing.)
    std::vector<std::vector<uint8_t>> q8((size_t)E * 3);
    for (size_t i = 0; i < q8.size(); i++) {
        const int rows = (i % 3) == 2 ? H : I, cols = (i % 3) == 2 ? I : H;
        quant::quantize_rowwise(w32[i].data(), rows, cols, q8[i]);
    }
    if (!moe::ExpertBlobWriter::write(blob, cfg(), q8)) return fail("blob write");

    // ---- runners: A source buffered, T source tight budget, B blob oracle ----
    moe::PagedMoERunner A(cfg()), B(cfg()), T(cfg()), UNB(cfg());
    if (!A.OpenSource(gguf, sidecar, "buffered")) return fail("A OpenSource");
    if (!B.Open(blob, "buffered")) return fail("B Open");
    if (!T.OpenSource(gguf, sidecar, "buffered")) return fail("T OpenSource (tight)");
    A.SetRamBudget(64ull * 1024 * 1024);
    B.SetRamBudget(64ull * 1024 * 1024);
    T.SetRamBudget(400); // < one converted expert trio (544 B): forces page eviction
    set_router(A); set_router(B); set_router(T);
    if (int r = expect(A.stats().prefetch_events == 0 && A.stats().prefetch_fetches == 0,
                       "prefetch stats leaked without prefetcher")) return r;
    std::printf("[PASS] OpenSource accepted source+sidecar (buffered, tight, prefetch-free)\n");

    // ---- bitwise equality: source paging == blob paging, both budgets ----
    // Fixed per-layer input across steps so the routing (and therefore the
    // cold-fetch accounting) stays deterministic: 6 slices per layer, all 512 B.
    for (int step = 0; step < 5; step++)
        for (int layer = 0; layer < L; layer++) {
            std::vector<float> x = make_x(layer, 0), oa, ob, ot;
            if (!A.RunLayer(x, layer, oa)) return fail("A RunLayer");
            if (!B.RunLayer(x, layer, ob)) return fail("B RunLayer");
            if (!T.RunLayer(x, layer, ot)) return fail("T RunLayer");
            for (int i = 0; i < H; i++) {
                if (oa[i] != ob[i]) return fail("source paging != blob paging (bitwise)");
                if (ot[i] != ob[i]) return fail("tight-budget source paging != blob paging");
            }
        }
    std::printf("[measured] A: disk=%llu fetches=%llu hits=%llu evictions=%llu B: disk=%llu fetches=%llu hits=%llu\n",
                (unsigned long long)A.stats().disk_bytes_read, (unsigned long long)A.stats().chunk_fetches,
                (unsigned long long)A.stats().cache_hits, (unsigned long long)A.stats().ram_evictions,
                (unsigned long long)B.stats().disk_bytes_read, (unsigned long long)B.stats().chunk_fetches,
                (unsigned long long)B.stats().cache_hits);
    if (int r = expect(A.stats().disk_bytes_read == 6144, "expected exactly 6144 raw source bytes paged (2 layers x 6 x 512 B)")) return r;
    if (int r = expect(A.stats().chunk_fetches == 12, "expected exactly 12 chunk fetches")) return r;
    std::printf("[PASS] 2 layers x 5 warm steps: bitwise equal to blob paging under 64 MiB and 400 B budgets\n");

    // ---- alternate expert sets: different inputs still page identically ----
    for (int sel : {7, 11})
        for (int layer = 0; layer < L; layer++) {
            std::vector<float> x = make_x(layer, sel), oa, ob;
            if (!A.RunLayer(x, layer, oa)) return fail("A shake RunLayer");
            if (!B.RunLayer(x, layer, ob)) return fail("B shake RunLayer");
            for (int i = 0; i < H; i++)
                if (oa[i] != ob[i]) return fail("shake input: source paging != blob paging");
        }
    std::printf("[PASS] alternate top-K sets page identically\n");

    // ---- warm rerun: fully served from RAM (raw disk bytes unchanged, +6 hits) ----
    const uint64_t d_before = A.stats().disk_bytes_read;
    const uint64_t h_before = A.stats().cache_hits;
    std::vector<float> o5a, o5b;
    if (!A.RunLayer(make_x(1, 0), 1, o5a)) return fail("A warm rerun");
    if (!B.RunLayer(make_x(1, 0), 1, o5b)) return fail("B warm rerun");
    for (int i = 0; i < H; i++)
        if (o5a[i] != o5b[i]) return fail("warm rerun output differs");
    if (int r = expect(A.stats().disk_bytes_read == d_before, "warm rerun paged extra bytes")) return r;
    if (int r = expect(A.stats().cache_hits == h_before + 6, "warm rerun expected exactly 6 cache hits")) return r;
    std::printf("[PASS] warm rerun fully served from RAM (disk bytes flat, +6 hits)\n");

    // ---- unbuffered I/O equivalence in source mode ----
    if (!UNB.OpenSource(gguf, sidecar, "unbuffered")) return fail("UNB OpenSource (unbuffered)");
    UNB.SetRamBudget(64ull * 1024 * 1024);
    set_router(UNB);
    std::vector<float> ob0, ou;
    if (!B.RunLayer(make_x(0, 0), 0, ob0)) return fail("B rerun layer0");
    if (!UNB.RunLayer(make_x(0, 0), 0, ou)) return fail("UNB RunLayer");
    for (int i = 0; i < H; i++)
        if (ou[i] != ob0[i]) return fail("unbuffered source paging != buffered blob paging");
    std::printf("[PASS] unbuffered source paging equals buffered blob paging byte-for-byte\n");

    // ---- tampered sidecar rejected ----
    {
        const std::string sbad = (base / "bad_sidecar.moefs").string();
        fs::copy_file(sidecar, sbad, fs::copy_options::overwrite_existing);
        flip_byte(sbad, 20); // inside the header CRC window
        moe::PagedMoERunner badrun(cfg());
        if (badrun.OpenSource(gguf, sbad, "buffered")) return fail("tampered sidecar accepted");
        std::printf("[PASS] tampered sidecar rejected at open\n");
    }

    // ---- prologue/config mismatch rejected ----
    {
        moefs::moe::PagedMoEConfig kc = cfg();
        kc.top_k = 1;
        moe::PagedMoERunner kr(kc);
        if (kr.OpenSource(gguf, sidecar, "buffered")) return fail("top_k mismatch accepted");
        std::printf("[PASS] prologue top_k != cfg top_k rejected at open\n");
    }

    // ---- post-open source corruption fails the layer (CRC anchors) ----
    {
        moe::PagedMoERunner D(cfg());
        if (!D.OpenSource(gguf, sidecar, "buffered")) return fail("D OpenSource");
        D.SetRamBudget(64ull * 1024 * 1024);
        set_router(D);
        // flip the first byte of every layer-0 gate slice so any top-K hits it
        for (int e = 0; e < E; e++) {
            uint64_t parent_off = 0, rec_off = 0;
            for (const auto& er : sd.experts)
                if (er.layer_id == 0 && er.expert_id == (uint32_t)e && er.tensor_kind == 0) {
                    rec_off = er.byte_offset;
                    for (const auto& tr : sd.tensors)
                        if (tr.tensor_id == er.parent_tensor_id) parent_off = tr.source_offset;
                }
            flip_byte(gguf, parent_off + rec_off + 5);
        }
        std::vector<float> od;
        if (D.RunLayer(make_x(0, 0), 0, od)) return fail("post-open source corruption accepted");
        std::printf("[PASS] post-open source corruption rejected by slice CRC anchors\n");
    }

    // ---- dense source (no expert dir) rejected ----
    {
        const std::string dg = (base / "synth_dense.gguf").string();
        const std::string ds = (base / "synth_dense.moefs").string();
        std::vector<synthgguf::Spec> dspecs = {
            {"blk.0.attn_q.weight", {H, H}, 0},
            {"blk.0.ffn_down.weight", {I, H}, 0},
        };
        if (!synthgguf::write(dg, {}, dspecs, 3)) return fail("dense synth write");
        if (!index::SidecarWriter::write(ds, gguf::GgufReader::open(dg), dg)) return fail("dense sidecar write");
        index::SidecarData dd;
        if (!index::SidecarReader::read_full(ds, dd, &serr)) { std::printf("FAIL dense read: %s\n", serr.c_str()); return 1; }
        if (int r = expect(dd.experts.empty(), "dense GGUF must not produce experts")) return r;
        moe::PagedMoERunner drun(cfg());
        if (drun.OpenSource(dg, ds, "buffered")) return fail("dense source accepted");
        std::printf("[PASS] dense source (no expert dir) rejected at open\n");
    }

    std::printf("\nPAGED_SOURCE: PASS\n");
    return 0;
}
