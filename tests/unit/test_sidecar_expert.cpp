#define _CRT_SECURE_NO_WARNINGS
// Self-contained sidecar expert-dir test: builds synthetic GGUF files (no
// external model needed), writes sidecars, and validates the section
// directory, CRC32C integrity, expert records (per-expert + merged), chunk
// checksums and unknown-section tolerance.
#include "synth_gguf.hpp"
#include "moefs/index/sidecar.hpp"
#include "moefs/common/crc.hpp"
#include "moefs/gguf/gguf_reader.hpp"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace moefs;

namespace {

const uint64_t H = 16, I = 32, E = 2;   // expert dims for the synth gguf
const uint32_t F32 = 0;

struct Paths {
    std::string gguf, moefs, gguf_dense, moefs_dense;
};

Paths build_files() {
    namespace fs = std::filesystem;
    fs::path base = fs::temp_directory_path() / "opencode_sidecar_expert_test";
    std::error_code ec; fs::create_directories(base, ec);
    Paths p;
    p.gguf = (base / "synth_moe.gguf").string();
    p.moefs = (base / "synth_moe.moefs").string();
    p.gguf_dense = (base / "synth_dense.gguf").string();
    p.moefs_dense = (base / "synth_dense.moefs").string();
    return p;
}

void build_moe_gguf(const std::string& path) {
    std::vector<synthgguf::Spec> specs;
    specs.push_back({"dense_head.weight", {H, H}, F32});
    for (uint64_t e = 0; e < E; e++) {
        specs.push_back({"blk.0.ffn_gate." + std::to_string(e) + ".weight", {H, I}, F32});
        specs.push_back({"blk.0.ffn_up." + std::to_string(e) + ".weight", {H, I}, F32});
        specs.push_back({"blk.0.ffn_down." + std::to_string(e) + ".weight", {I, H}, F32});
    }
    specs.push_back({"blk.1.ffn_gate_exps.weight", {H, I, E}, F32});
    specs.push_back({"blk.1.ffn_up_exps.weight", {H, I, E}, F32});
    specs.push_back({"blk.1.ffn_down_exps.weight", {I, H, E}, F32});
    specs.push_back({"blk.1.tail.weight", {H, H}, F32});
    // 1 + 6 + 3 + 1 = 11 tensors
    std::vector<synthgguf::Kv> kvs = {
        synthgguf::Kv::str("general.architecture", "synthmoe"),
        synthgguf::Kv::u32("synthmoe.expert_count", (uint32_t)E),
        synthgguf::Kv::u32("synthmoe.expert_used_count", 2),
    };
    if (!synthgguf::write(path, kvs, specs, 7)) std::printf("FAIL synth gguf write\n");
}

int fail(const char* why) { std::printf("FAIL %s\n", why); return 1; }

int expect(bool cond, const char* why) { if (!cond) return fail(why); return 0; }

void flip_byte(const std::string& path, uint64_t offset) {
    std::fstream f(path, std::ios::binary | std::ios::in | std::ios::out);
    if (!f) return;
    f.seekg(offset);
    char b = 0; f.read(&b, 1);
    f.seekp(offset);
    b ^= 0xFF;
    f.write(&b, 1);
}

const index::SectionEntry* find_section(const std::vector<index::SectionEntry>& secs, uint32_t type) {
    for (auto& s : secs) if (s.type == type) return &s;
    return nullptr;
}

} // namespace

int main() {
    std::error_code sec; // for file_size calls
    std::string err;     // for reader messages
    Paths p = build_files();
    build_moe_gguf(p.gguf);

    // ---- mixed MoE gguf: writer + full read ----
    if (!index::SidecarWriter::write(p.moefs, gguf::GgufReader::open(p.gguf), p.gguf))
        return fail("main sidecar write");
    index::SidecarData d;
    if (!index::SidecarReader::read_full(p.moefs, d, &err)) {
        std::printf("FAIL read_full: %s\n", err.c_str());
        return 1;
    }
    const uint64_t scsize = std::filesystem::file_size(p.moefs, sec);
    if (int r = expect(d.header.file_bytes == scsize, "header file_bytes != sidecar file size")) return r;
    if (int r = expect(d.header.section_count == 3 && d.sections.size() == 3, "expected 3 sections (tensor, expert, chunk)")) return r;
    if (int r = expect(find_section(d.sections, index::SECTION_EXPERT_DIR) != nullptr, "expert dir section missing")) return r;
    if (int r = expect(d.tensors.size() == 11, "tensor count mismatch")) return r;

    index::TensorRecord* tr_g1 = nullptr;    // blk.0.ffn_gate.1.weight
    index::TensorRecord* tr_dense = nullptr; // dense_head.weight
    for (auto& t : d.tensors) {
        if (t.name == "blk.0.ffn_gate.1.weight") tr_g1 = &t;
        if (t.name == "dense_head.weight") tr_dense = &t;
    }
    if (int r = expect(tr_g1 && tr_g1->expert_id == 1 && tr_g1->layer_id == 0, "per-expert tensor lacking expert mapping")) return r;
    if (int r = expect(tr_dense && tr_dense->expert_id == 0xFFFFFFFF, "dense tensor mapped as expert")) return r;
    if (int r = expect(tr_g1->payload_length == H * I * 4, "ffn tensor payload bytes wrong")) return r;

    // ---- expert dir semantics ----
    if (int r = expect(d.experts.size() == 12, "expert record count != 12")) return r;
    const index::ExpertDirPrologue& ep = d.experts_prologue;
    if (int r = expect(ep.num_layers == 2 && ep.num_experts == 2 && ep.top_k == 2,
                       "expert prologue wrong (layers/experts/top_k)")) return r;

    int per_expert = 0, merged = 0;
    for (auto& e : d.experts) {
        if (e.layer_id == 0) {
            per_expert++;
            if (e.layout != 0 || e.byte_offset != 0) return fail("layer0 expert must be layout 0 / offset 0");
            if (e.logical_bytes != H * I * 4) return fail("layer0 expert logical bytes wrong");
            if (e.gguf_type != F32) return fail("expert gguf_type mismatch");
        } else {
            merged++;
            if (e.layout != 1) return fail("layer1 expert must be a merged slice");
            uint64_t stride = H * I * 4;
            if (e.expert_id >= E) return fail("merged slice expert id out of range");
            if (e.byte_offset != e.expert_id * stride) return fail("merged slice offset wrong");
            if (e.logical_bytes != stride) return fail("merged slice logical bytes wrong");
        }
    }
    if (int r = expect(per_expert == 6 && merged == 6, "expert per-expert/merged split wrong")) return r;

    // unique (layer, expert, kind)
    std::vector<uint64_t> keys;
    for (auto& e : d.experts)
        keys.push_back(((uint64_t)e.layer_id << 40) | ((uint64_t)e.expert_id << 16) | (uint64_t)e.tensor_kind);
    std::sort(keys.begin(), keys.end());
    if (int r = expect(std::adjacent_find(keys.begin(), keys.end()) == keys.end(), "duplicate expert record")) return r;

    // ---- chunk dir: real checksums ----
    if (int r = expect(d.chunks.size() == 11, "chunk count != tensor count")) return r;
    for (auto& c : d.chunks)
        if (c.checksum == 0) return fail("chunk checksum not computed");

    // ---- verify (fingerprint + source slice CRCs) ----
    if (!index::SidecarReader::verify(p.moefs, p.gguf.c_str(), &err)) {
        std::printf("FAIL sidecar verify: %s\n", err.c_str());
        return 1;
    }
    std::printf("[PASS] sidecar round-trip + expert dir + verify on synthetic MoE gguf\n");

    // ---- deterministic rewrite for corruption tests ----
    if (!index::SidecarWriter::write(p.moefs, gguf::GgufReader::open(p.gguf), p.gguf))
        return fail("sidecar rewrite");
    index::SidecarHeader h;
    std::vector<index::SectionEntry> secs;
    std::vector<index::TensorRecord> tens;
    if (!index::SidecarReader::read(p.moefs, h, secs, tens)) return fail("legacy read after rewrite");
    const index::SectionEntry* esec = find_section(secs, index::SECTION_EXPERT_DIR);
    const index::SectionEntry* csec = find_section(secs, index::SECTION_CHUNK_DIR);
    if (!esec || !csec) return fail("sections vanished after rewrite");

    // ---- corruption 1: header flip rejected ----
    flip_byte(p.moefs, 20); // header flags byte (inside the CRC window)
    if (index::SidecarReader::read_full(p.moefs, d, &err)) return fail("header flip accepted");
    if (err.find("header CRC32C") == std::string::npos)
        return fail("header flip error lacks CRC explanation");
    if (!index::SidecarWriter::write(p.moefs, gguf::GgufReader::open(p.gguf), p.gguf))
        return fail("sidecar restore after header flip");
    std::printf("[PASS] header CRC32C rejects bitflip\n");

    // ---- corruption 2: expert body flip rejected ----
    flip_byte(p.moefs, esec->offset + 20);
    if (index::SidecarReader::read_full(p.moefs, d, &err)) return fail("expert body flip accepted");
    if (err.find("expert dir") == std::string::npos) return fail("expert body flip error unattributed");
    flip_byte(p.moefs, esec->offset + 20); // restore
    if (!index::SidecarReader::read_full(p.moefs, d, &err)) {
        std::printf("FAIL restored sidecar unreadable: %s\n", err.c_str());
        return 1;
    }
    std::printf("[PASS] expert section flip rejected by CRC32C\n");

    // ---- chunk checksum tamper + CRC self-consistency: verify() must reach the source slice ----
    {
        auto write_u32_at = [&](uint64_t off, uint32_t v) {
            std::fstream f(p.moefs, std::ios::binary | std::ios::in | std::ios::out);
            f.seekp(off);
            f.write((char*)&v, 4);
        };
        const uint64_t dir_off = h.directory_offset;
        const uint64_t sum_off = csec->offset + 8 * 6;      // chunk 0 checksum field
        uint32_t old_crc = 0;
        {
            std::ifstream rf(p.moefs, std::ios::binary);
            rf.seekg(dir_off + 2 * 48 + 40);
            rf.read((char*)&old_crc, 4);
        }
        flip_byte(p.moefs, sum_off);
        // recompute chunk-body CRC after the tamper
        uint32_t body_crc = 0;
        {
            std::ifstream rf(p.moefs, std::ios::binary);
            std::vector<uint8_t> body((size_t)csec->length);
            rf.seekg(csec->offset);
            rf.read((char*)body.data(), (std::streamsize)body.size());
            body_crc = moefs::common::crc32c(body.data(), body.size());
        }
        write_u32_at(dir_off + 2 * 48 + 40, body_crc); // re-validate the (now wrong) body
        if (!index::SidecarReader::read_full(p.moefs, d, &err)) return fail("surgical tamper broke read_full");
        std::string verr;
        if (index::SidecarReader::verify(p.moefs, p.gguf.c_str(), &verr))
            return fail("verify accepted tampered chunk checksum");
        if (verr.find("chunk checksum") == std::string::npos)
            return fail("chunk checksum error lacks explanation");
        // restore: flip back and put the original (correct) body CRC in the directory
        flip_byte(p.moefs, sum_off);
        write_u32_at(dir_off + 2 * 48 + 40, old_crc);
        std::string verr2;
        if (!index::SidecarReader::verify(p.moefs, p.gguf.c_str(), &verr2)) {
            std::printf("FAIL restored verify: %s\n", verr2.c_str());
            return 1;
        }
        std::printf("[PASS] chunk checksum mismatch detected against source\n");
    }

    // ---- source bytes tampered ----
    {
        std::string tam = p.gguf + ".tam";
        std::filesystem::copy_file(p.gguf, tam, std::filesystem::copy_options::overwrite_existing);
        flip_byte(tam, 200);
        if (index::SidecarReader::verify(p.moefs, tam.c_str(), &err))
            return fail("verify accepted tampered source");
        if (err.find("fingerprint") == std::string::npos)
            return fail("tamper error lacks fingerprint explanation");
        std::filesystem::remove(tam, sec);
        std::printf("[PASS] tampered source rejected (fingerprint mismatch)\n");
    }

    // ---- unknown section type tolerated ----
    {
        // directory entry order in this layout: [tensor, expert, chunk]
        const uint64_t dir_off = h.directory_offset;
        if (int r = expect(dir_off == 128, "directory offset != 128")) return r;
        flip_byte(p.moefs, dir_off + 2 * 48 + 3); // high byte of entry 2 'type' -> unknown type
        if (!index::SidecarReader::read_full(p.moefs, d, &err)) {
            std::printf("FAIL unknown section type rejected: %s\n", err.c_str());
            return 1;
        }
        if (int r = expect(d.chunks.empty() && d.tensors.size() == 11 && d.experts.size() == 12,
                           "unknown section type skipped: rest parsed")) return r;
        if (int r = expect(d.sections.size() == 3 && d.sections[2].type != index::SECTION_CHUNK_DIR,
                           "unknown section type not represented in table")) return r;
        if (!index::SidecarWriter::write(p.moefs, gguf::GgufReader::open(p.gguf), p.gguf))
            return fail("sidecar restore after unknown-type test");
        std::printf("[PASS] unknown section type skipped by directory length\n");
    }

    // ---- dense-only gguf: no expert dir ----
    {
        std::vector<synthgguf::Spec> specs = {
            {"blk.0.attn_q.weight", {H, H}, F32},
            {"blk.0.ffn_down.weight", {I, H}, F32},
        };
        if (!synthgguf::write(p.gguf_dense, {}, specs, 3)) return fail("dense synth write");
        if (!index::SidecarWriter::write(p.moefs_dense, gguf::GgufReader::open(p.gguf_dense), p.gguf_dense))
            return fail("dense sidecar write");
        index::SidecarData dd;
        if (!index::SidecarReader::read_full(p.moefs_dense, dd, &err)) return fail("dense sidecar read");
        if (int r = expect(dd.sections.size() == 2 && find_section(dd.sections, index::SECTION_EXPERT_DIR) == nullptr,
                           "dense GGUF must not emit expert dir")) return r;
        if (int r = expect(dd.experts.empty() && dd.tensors.size() == 2, "dense sidecar contents wrong")) return r;
        if (int r = expect(dd.tensors[1].expert_id == 0xFFFFFFFF, "dense ffn_down misclassified as expert")) return r;
        if (!index::SidecarReader::verify(p.moefs_dense, p.gguf_dense.c_str(), &err)) {
            std::printf("FAIL dense verify: %s\n", err.c_str());
            return 1;
        }
        std::printf("[PASS] dense GGUF: no expert dir; verify ok\n");
    }

    std::printf("\nSIDECAR_EXPERT: PASS\n");
    return 0;
}
