#include "moefs/index/sidecar.hpp"
#include "moefs/common/crc.hpp"
#include "moefs/common/sha256.hpp"
#include <fstream>
#include <cstring>
#include <vector>

namespace moefs { namespace index {

static void wr_u8(std::ofstream& f, uint8_t v){ f.write((char*)&v,1);}
static void wr_u16(std::ofstream& f, uint16_t v){ f.write((char*)&v,2);}
static void wr_u32(std::ofstream& f, uint32_t v){ f.write((char*)&v,4);}
static void wr_u64(std::ofstream& f, uint64_t v){ f.write((char*)&v,8);}
static void wr_str(std::ofstream& f, const std::string& s){ wr_u64(f, s.size()); f.write(s.data(), s.size()); }

void SidecarWriter::write(const std::string& path, const gguf::GgufFile& gf, const std::string& source_path) {
    // compute source size and fingerprint
    std::ifstream src(source_path, std::ios::binary | std::ios::ate);
    uint64_t src_size = src.tellg();
    src.seekg(0);
    std::vector<uint8_t> buf(src_size);
    src.read((char*)buf.data(), src_size);
    auto sha = common::sha256(buf.data(), buf.size());

    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    SidecarHeader h;
    h.source_size = src_size;
    for (int i = 0; i < 32; i++) h.source_fingerprint[i] = sha.digest[i];
    h.section_count = 1; // tensor directory section
    const uint64_t HEADER_SIZE = 128;
    h.header_bytes = HEADER_SIZE;
    h.directory_offset = HEADER_SIZE;
    // tensor directory size estimate
    uint64_t dir_size = 0;
    for (auto& t : gf.tensors) {
        dir_size += 8 + t.name.size() + 4 + t.n_dims*8 + 4 + 8 + 8; // name + dims + type + offset + len
    }
    h.file_bytes = HEADER_SIZE + dir_size;

    // write header (zero crc first)
    // serialize header manually
    f.write(h.magic, 8);
    wr_u16(f, h.format_major);
    wr_u16(f, h.format_minor);
    wr_u32(f, h.header_bytes);
    wr_u32(f, h.byte_order);
    wr_u32(f, h.flags);
    wr_u64(f, h.source_size);
    f.write((char*)h.source_fingerprint, 32);
    f.write((char*)h.model_id, 16);
    wr_u32(f, h.section_count);
    wr_u64(f, h.directory_offset);
    wr_u64(f, h.file_bytes);
    // crc placeholder (compute after)
    uint64_t crc_pos = f.tellp();
    wr_u32(f, 0);
    // pad to HEADER_SIZE
    while ((uint64_t)f.tellp() < HEADER_SIZE) wr_u8(f, 0);

    // tensor directory
    for (auto& t : gf.tensors) {
        wr_str(f, t.name);
        wr_u32(f, t.n_dims);
        for (uint32_t d = 0; d < t.n_dims; d++) wr_u64(f, t.dims[d]);
        wr_u32(f, t.type);
        wr_u64(f, t.offset);
        // payload length: product of dims * type size (F32=4, F16=2)
        uint64_t numel = 1;
        for (uint32_t d = 0; d < t.n_dims; d++) numel *= t.dims[d];
        uint64_t tsz = 0;
        if (t.type == 0) tsz = 4;       // F32
        else if (t.type == 1) tsz = 2;  // F16
        else if (t.type == 2) tsz = 1;  // Q4_0 (approx, block-based)
        wr_u64(f, numel * (tsz ? tsz : 1));
    }

    // compute header crc over first HEADER_SIZE-4 bytes
    f.flush();
    // read back header bytes to compute crc
    std::ifstream rf(path, std::ios::binary);
    std::vector<uint8_t> hdr(HEADER_SIZE - 4);
    rf.read((char*)hdr.data(), HEADER_SIZE - 4);
    uint32_t crc = common::crc32(hdr.data(), hdr.size());
    // patch crc at crc_pos
    f.close();
    std::fstream pf(path, std::ios::binary | std::ios::in | std::ios::out);
    pf.seekp(crc_pos);
    pf.write((char*)&crc, 4);
    pf.close();
}

bool SidecarReader::read(const std::string& path, SidecarHeader& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    f.read(out.magic, 8);
    if (std::memcmp(out.magic, "MOEFSIDX", 8) != 0) return false;
    // read rest
    // (simplified: read fields in order)
    // Use fread-like
    auto rd16 = [&f](){ uint16_t v; f.read((char*)&v,2); return v; };
    auto rd32 = [&f](){ uint32_t v; f.read((char*)&v,4); return v; };
    auto rd64 = [&f](){ uint64_t v; f.read((char*)&v,8); return v; };
    out.format_major = rd16();
    out.format_minor = rd16();
    out.header_bytes = rd32();
    out.byte_order = rd32();
    out.flags = rd32();
    out.source_size = rd64();
    f.read((char*)out.source_fingerprint, 32);
    f.read((char*)out.model_id, 16);
    out.section_count = rd32();
    out.directory_offset = rd64();
    out.file_bytes = rd64();
    out.header_crc32c = rd32();
    return (bool)f;
}

bool SidecarReader::verify(const std::string& path, const std::string& source_path) {
    SidecarHeader h;
    if (!read(path, h)) return false;
    std::ifstream src(source_path, std::ios::binary | std::ios::ate);
    uint64_t src_size = src.tellg();
    if (src_size != h.source_size) return false;
    src.seekg(0);
    std::vector<uint8_t> buf(src_size);
    src.read((char*)buf.data(), src_size);
    auto sha = common::sha256(buf.data(), buf.size());
    for (int i = 0; i < 32; i++) if (sha.digest[i] != h.source_fingerprint[i]) return false;
    return true;
}

} } // namespaces
