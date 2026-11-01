#include "moefs/gguf/gguf_reader.hpp"
#include <cstring>
#include <algorithm>

namespace moefs { namespace gguf {

static uint8_t rd_u8(std::ifstream& f){ uint8_t v; f.read((char*)&v,1); return v;}
static uint16_t rd_u16(std::ifstream& f){ uint16_t v; f.read((char*)&v,2); return v;}
static uint32_t rd_u32(std::ifstream& f){ uint32_t v; f.read((char*)&v,4); return v;}
static uint64_t rd_u64(std::ifstream& f){ uint64_t v; f.read((char*)&v,8); return v;}
static std::string rd_str(std::ifstream& f){ uint64_t len=rd_u64(f); std::string s(len,'\0'); f.read(s.data(), len); return s;}

static void skip_value(std::ifstream& f, uint32_t type) {
    switch (type) {
        case GGUF_TYPE_UINT8: case GGUF_TYPE_INT8: case GGUF_TYPE_BOOL: f.seekg(1, std::ios::cur); break;
        case GGUF_TYPE_UINT16: case GGUF_TYPE_INT16: f.seekg(2, std::ios::cur); break;
        case GGUF_TYPE_UINT32: case GGUF_TYPE_INT32: case GGUF_TYPE_FLOAT32: f.seekg(4, std::ios::cur); break;
        case GGUF_TYPE_UINT64: case GGUF_TYPE_INT64: case GGUF_TYPE_FLOAT64: f.seekg(8, std::ios::cur); break;
        case GGUF_TYPE_STRING: { uint64_t l = rd_u64(f); f.seekg(l, std::ios::cur); break; }
        case GGUF_TYPE_ARRAY: {
            uint32_t et = rd_u32(f);
            uint64_t n = rd_u64(f);
            for (uint64_t i = 0; i < n; i++) skip_value(f, et);
            break;
        }
        default: throw std::runtime_error("unknown gguf value type");
    }
}

static std::string read_string_value(std::ifstream& f, uint32_t type) {
    if (type == GGUF_TYPE_STRING) return rd_str(f);
    // for others, skip and return placeholder
    uint64_t pos = f.tellg();
    skip_value(f, type);
    return "<non-string>";
}

GgufFile GgufReader::open(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open gguf");
    char magic[4]; f.read(magic, 4);
    if (std::memcmp(magic, "GGUF", 4) != 0) throw std::runtime_error("bad gguf magic");
    GgufFile gf;
    gf.version = rd_u32(f);
    gf.tensor_count = rd_u64(f);
    gf.kv_count = rd_u64(f);

    for (uint64_t i = 0; i < gf.kv_count; i++) {
        std::string key = rd_str(f);
        uint32_t type = rd_u32(f);
        if (type == GGUF_TYPE_STRING) {
            std::string val = rd_str(f);
            gf.string_kv[key] = val;
        } else if (type == GGUF_TYPE_UINT32) {
            uint32_t val = rd_u32(f);
            gf.string_kv[key] = std::to_string(val);
            if (key == "general.alignment") gf.alignment = val;
        } else if (type == GGUF_TYPE_UINT64) {
            uint64_t val = rd_u64(f);
            gf.string_kv[key] = std::to_string(val);
        } else {
            skip_value(f, type);
            gf.string_kv[key] = "";
        }
    }

    // alignment from metadata
    auto it = gf.string_kv.find("general.alignment");
    if (it == gf.string_kv.end()) gf.alignment = 32;
    else { try { gf.alignment = std::stoul(it->second); } catch(...) { gf.alignment = 32; } }

    for (uint64_t i = 0; i < gf.tensor_count; i++) {
        GgufTensorInfo ti;
        ti.name = rd_str(f);
        ti.n_dims = rd_u32(f);
        ti.dims.resize(ti.n_dims);
        for (uint32_t d = 0; d < ti.n_dims; d++) ti.dims[d] = rd_u64(f);
        ti.type = rd_u32(f);
        ti.offset = rd_u64(f);
        gf.tensors.push_back(ti);
    }

    // data_offset = aligned position after tensor infos
    uint64_t pos = f.tellg();
    uint64_t align = gf.alignment;
    gf.data_offset = (pos + align - 1) / align * align;

    f.seekg(0, std::ios::end);
    gf.file_size = f.tellg();

    // validate tensor ranges
    for (auto& t : gf.tensors) {
        // compute payload size from dims and type (approx: product of dims * type size)
        // For v0, just check offset < file_size; deeper validation requires type-size table.
        if (t.offset > gf.file_size) throw std::runtime_error("tensor offset out of bounds: " + t.name);
    }
    return gf;
}

} } // namespaces
