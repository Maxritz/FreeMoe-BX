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

static uint8_t rd_u8(std::ifstream& f){ uint8_t v; f.read((char*)&v,1); return v;}
static uint16_t rd_u16(std::ifstream& f){ uint16_t v; f.read((char*)&v,2); return v;}
static uint32_t rd_u32(std::ifstream& f){ uint32_t v; f.read((char*)&v,4); return v;}
static uint64_t rd_u64(std::ifstream& f){ uint64_t v; f.read((char*)&v,8); return v;}
static std::string rd_str(std::ifstream& f){ uint64_t len=rd_u64(f); std::string s(len,'\0'); f.read(s.data(), len); return s;}

// type size helper
static uint64_t type_size(uint32_t t) {
    switch (t) {
        case 0: return 4; // F32
        case 1: return 2; // F16
        default: return 1;
    }
}

void SidecarWriter::write(const std::string& path, const gguf::GgufFile& gf, const std::string& source_path) {
    std::ifstream src(source_path, std::ios::binary | std::ios::ate);
    uint64_t src_size = src.tellg();
    src.seekg(0);
    std::vector<uint8_t> buf(src_size);
    src.read((char*)buf.data(), src_size);
    auto sha = common::sha256(buf.data(), buf.size());

    const uint64_t HEADER_SIZE = 128;
    // Build tensor records
    std::vector<TensorRecord> records;
    uint64_t id = 1;
    for (auto& t : gf.tensors) {
        TensorRecord tr;
        tr.tensor_id = id++;
        tr.name = t.name;
        tr.layer_id = 0; // v0: not parsed
        tr.expert_id = 0xFFFFFFFF;
        tr.gguf_type = t.type;
        tr.rank = t.n_dims;
        tr.dims = t.dims;
        tr.source_offset = gf.data_offset + t.offset;
        uint64_t numel = 1;
        for (uint32_t d = 0; d < t.n_dims; d++) numel *= t.dims[d];
        tr.payload_length = numel * type_size(t.type);
        tr.first_chunk = 0;
        tr.chunk_count = 0;
        records.push_back(tr);
    }

    // Serialize tensor directory to a buffer
    std::vector<uint8_t> dirbuf;
    // We'll write to a temp ofstream-like vector via a stringstream approach using a memory stream.
    // Simpler: write to file directly with offsets.
    std::ofstream f(path, std::ios::binary | std::ios::trunc);

    SidecarHeader h;
    h.source_size = src_size;
    for (int i = 0; i < 32; i++) h.source_fingerprint[i] = sha.digest[i];
    h.section_count = 2; // tensor dir + chunk dir
    h.header_bytes = HEADER_SIZE;
    h.directory_offset = HEADER_SIZE;

    // Compute directory size
    uint64_t dir_size = 0;
    for (auto& tr : records) {
        dir_size += 8 + 8 + tr.name.size() + 4 + 4 + 4 + tr.rank*8 + 8 + 8 + 8 + 8; // approx
    }
    h.file_bytes = HEADER_SIZE + dir_size;

    // Write header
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
    uint64_t crc_pos = f.tellp();
    wr_u32(f, 0);
    while ((uint64_t)f.tellp() < HEADER_SIZE) wr_u8(f, 0);

    // Write tensor directory section
    // section entry
    wr_u32(f, SECTION_TENSOR_DIR);
    wr_u32(f, 1); // version
    wr_u64(f, HEADER_SIZE); // offset
    // We'll write records now; track start
    uint64_t sec_start = f.tellp();
    wr_u64(f, 0); // length placeholder
    wr_u64(f, records.size()); // record count
    wr_u32(f, 0); // checksum placeholder

    // Write records
    uint64_t rec_start = f.tellp();
    for (auto& tr : records) {
        wr_u64(f, tr.tensor_id);
        wr_str(f, tr.name);
        wr_u32(f, tr.layer_id);
        wr_u32(f, tr.expert_id);
        wr_u32(f, tr.gguf_type);
        wr_u32(f, tr.rank);
        for (uint64_t d : tr.dims) wr_u64(f, d);
        wr_u64(f, tr.source_offset);
        wr_u64(f, tr.payload_length);
        wr_u64(f, tr.first_chunk);
        wr_u64(f, tr.chunk_count);
    }
    uint64_t sec_end = f.tellp();

    // Chunk directory section
    wr_u32(f, SECTION_CHUNK_DIR);
    wr_u32(f, 1);
    wr_u64(f, sec_end);
    wr_u64(f, 0); // length placeholder
    wr_u64(f, records.size()); // one chunk per tensor
    wr_u32(f, 0);
    for (auto& tr : records) {
        wr_u64(f, tr.tensor_id); // chunk_id = tensor_id for v0
        wr_u64(f, tr.tensor_id); // parent_tensor_id
        wr_u64(f, 0); // tensor_relative_offset
        wr_u64(f, tr.source_offset);
        wr_u64(f, tr.payload_length); // stored_bytes
        wr_u64(f, tr.payload_length); // logical_bytes
        wr_u32(f, 0); // checksum placeholder
        wr_u32(f, 0); // flags
    }
    f.flush();

    // patch header crc
    f.close();
    std::ifstream rf(path, std::ios::binary);
    std::vector<uint8_t> hdr(HEADER_SIZE - 4);
    rf.read((char*)hdr.data(), HEADER_SIZE - 4);
    uint32_t crc = common::crc32(hdr.data(), hdr.size());
    std::fstream pf(path, std::ios::binary | std::ios::in | std::ios::out);
    pf.seekp(crc_pos);
    pf.write((char*)&crc, 4);
    pf.close();
}

bool SidecarReader::read(const std::string& path, SidecarHeader& out, std::vector<SectionEntry>& sections, std::vector<TensorRecord>& tensors) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    f.read(out.magic, 8);
    if (std::memcmp(out.magic, "MOEFSIDX", 8) != 0) return false;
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
    std::vector<SectionEntry> secs;
    std::vector<TensorRecord> tens;
    if (!read(path, h, secs, tens)) return false;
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
