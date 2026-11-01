/**
 * @file synth_gguf.hpp
 * @brief Minimal deterministic GGUF writer for self-contained sidecar/paging tests.
 *
 * Emits exactly the subset the moefs GGUF reader parses: magic, version 3,
 * kv entries (string/u32), tensor infos (name, dims, type, offset), data section
 * aligned to 32 bytes with deterministic per-tensor fill patterns.
 */
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <vector>

namespace synthgguf {

struct Kv {
    std::string key;
    bool is_string = false;
    std::string sval;
    uint32_t uval = 0;
    static Kv str(const std::string& k, const std::string& v) { Kv k2; k2.key = k; k2.is_string = true; k2.sval = v; return k2; }
    static Kv u32(const std::string& k, uint32_t v) { Kv k2; k2.key = k; k2.uval = v; return k2; }
};

struct Spec {
    std::string name;
    std::vector<uint64_t> dims; // ggml order: dims[0] is the fastest-varying axis
    uint32_t type = 0;          // 0 = F32; anything else uses 1 byte per element
};

inline uint64_t type_size(uint32_t t) { return t == 0 ? 4 : 1; }

inline bool write(const std::string& path, const std::vector<Kv>& kvs,
                  const std::vector<Spec>& specs, uint8_t fill_seed) {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    auto wr32 = [&](uint32_t v) { std::fwrite(&v, 4, 1, f); };
    auto wr64 = [&](uint64_t v) { std::fwrite(&v, 8, 1, f); };
    auto wr_str = [&](const std::string& s) { uint64_t n = s.size(); std::fwrite(&n, 8, 1, f); std::fwrite(s.data(), s.size(), 1, f); };

    std::fwrite("GGUF", 4, 1, f);
    wr32(3);                          // version
    wr64((uint64_t)specs.size());     // tensor count
    wr64((uint64_t)kvs.size());       // kv count

    for (auto& kv : kvs) {
        wr_str(kv.key);
        if (kv.is_string) { wr32(8 /*GGUF_TYPE_STRING*/); wr_str(kv.sval); }
        else { wr32(4 /*GGUF_TYPE_UINT32*/); wr32(kv.uval); }
    }
    for (auto& sp : specs) {
        wr_str(sp.name);
        wr32((uint32_t)sp.dims.size());
        for (uint64_t d : sp.dims) wr64(d);
        wr32(sp.type);
        wr64(0); // offset placeholder, patched below once sizes are known
    }
    const uint64_t data_off = (std::ftell(f) + 31) / 32 * 32;

    std::vector<uint64_t> tensor_offsets(specs.size(), 0);
    uint64_t off = 0, pos = 24;
    for (auto& kv : kvs) {
        pos += 8 + kv.key.size();
        pos += kv.is_string ? 4 + 8 + kv.sval.size() : 8;
    }
    for (size_t i = 0; i < specs.size(); i++) {
        uint64_t numel = 1;
        for (uint64_t d : specs[i].dims) numel *= d;
        tensor_offsets[i] = off;
        off += numel * type_size(specs[i].type);
        const uint64_t info_end = pos + 8 + specs[i].name.size() + 4 + 8 * specs[i].dims.size() + 4;
        std::fseek(f, (long)(info_end), SEEK_SET);
        std::fwrite(&tensor_offsets[i], 8, 1, f);
        pos = info_end + 8;
    }
    std::fseek(f, (long)data_off, SEEK_SET);
    for (size_t i = 0; i < specs.size(); i++) {
        uint64_t numel = 1;
        for (uint64_t d : specs[i].dims) numel *= d;
        const uint64_t bytes = numel * type_size(specs[i].type);
        std::vector<uint8_t> data(bytes);
        for (uint64_t b = 0; b < bytes; b++)
            data[b] = (uint8_t)(fill_seed * 131u + b * 7u + (uint8_t)i);
        std::fwrite(data.data(), data.size(), 1, f);
    }
    std::fclose(f);
    return true;
}

} // namespace synthgguf
