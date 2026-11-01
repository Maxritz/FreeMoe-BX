#include "moefs/index/sidecar.hpp"
#include "moefs/common/crc.hpp"
#include "moefs/common/sha256.hpp"
#include <algorithm>
#include <cstring>
#include <fstream>
#include <vector>

namespace moefs { namespace index {

static void wr_u8(std::ofstream& f, uint8_t v){ f.write((char*)&v,1);}
static void wr_u16(std::ofstream& f, uint16_t v){ f.write((char*)&v,2);}
static void wr_u32(std::ofstream& f, uint32_t v){ f.write((char*)&v,4);}
static void wr_u64(std::ofstream& f, uint64_t v){ f.write((char*)&v,8);}
static void wr_str(std::ofstream& f, const std::string& s){ wr_u64(f, s.size()); f.write(s.data(), s.size()); }

static void push_u32(std::vector<uint8_t>& b, uint32_t v){ uint8_t p[4]; std::memcpy(p,&v,4); b.insert(b.end(),p,p+4); }
static void push_u64(std::vector<uint8_t>& b, uint64_t v){ uint8_t p[8]; std::memcpy(p,&v,8); b.insert(b.end(),p,p+8); }
static void push_str(std::vector<uint8_t>& b, const std::string& s){ push_u64(b,s.size()); b.insert(b.end(),s.begin(),s.end()); }

// Canonical ggml tensor payload sizes, taken from the vendored ggml-common.h
// block-static_asserts (F/B/I types are per element; K-quants per 256-element
// super-block; 4/5/8-quants per 32-element block). Unlisted type ids (IQ*, TQ*,
// MX*, NV*) fall back to 1 byte/element: writer and reader share this table,
// so bounds and checksum validation stay self-consistent either way.
static bool tensor_bytes(uint32_t type, uint64_t numel, uint64_t& out_bytes) {
    uint64_t elems = 0, bytes = 0;
    switch (type) {
        case 0:  out_bytes = numel * 4; return true;  // F32
        case 1:  out_bytes = numel * 2; return true;  // F16
        case 2:  elems = 32;  bytes = 18;  break;     // Q4_0
        case 3:  elems = 32;  bytes = 20;  break;     // Q4_1
        case 6:  elems = 32;  bytes = 22;  break;     // Q5_0
        case 7:  elems = 32;  bytes = 24;  break;     // Q5_1
        case 8:  elems = 32;  bytes = 34;  break;     // Q8_0
        case 9:  elems = 32;  bytes = 36;  break;     // Q8_1
        case 10: elems = 256; bytes = 84;  break;     // Q2_K
        case 11: elems = 256; bytes = 110; break;     // Q3_K
        case 12: elems = 256; bytes = 144; break;     // Q4_K
        case 13: elems = 256; bytes = 176; break;     // Q5_K
        case 14: elems = 256; bytes = 210; break;     // Q6_K
        case 15: elems = 256; bytes = 292; break;     // Q8_K
        case 24: out_bytes = numel * 1; return true;  // I8
        case 25: out_bytes = numel * 2; return true;  // I16
        case 26: out_bytes = numel * 4; return true;  // I32
        case 27: out_bytes = numel * 8; return true;  // I64
        case 28: out_bytes = numel * 8; return true;  // F64
        case 30: out_bytes = numel * 2; return true;  // BF16
        default: out_bytes = numel * 1; return true;  // unlisted type ids
    }
    out_bytes = ((numel + elems - 1) / elems) * bytes;
    return true;
}

static bool all_digits(const std::string& s) {
    return !s.empty() && std::all_of(s.begin(), s.end(), [](unsigned char c){ return c >= '0' && c <= '9'; });
}

namespace {

struct NameParse {
    bool is_expert = false;
    bool merged = false;      // true: slice of a *_exps tensor
    bool has_layer = false;   // blk.<n> prefix present
    uint32_t layer_id = 0;
    uint32_t expert_id = 0;
    int tensor_kind = -1;     // 0 gate, 1 up, 2 down
};

// Routed-FFN expert detection over GGUF tensor names, per the sidecar format doc:
//   per-expert:  blk.<L>.ffn_gate.<E>.weight   (also ffn_up / ffn_down)
//   merged:      blk.<L>.ffn_gate_exps.weight  (also ffn_up_exps / ffn_down_exps)
// Router plates (ffn_gate_inp / ffn_gate.shexp style) numerically index experts only
// when a digit token directly follows the kind token; anything else is not an expert.
NameParse parse_expert_name(const std::string& name) {
    NameParse p;
    std::vector<std::string> tok;
    std::string cur;
    for (char c : name) {
        if (c == '.') { tok.push_back(cur); cur.clear(); }
        else cur += c;
    }
    tok.push_back(cur);
    if (tok.size() >= 2 && tok[0] == "blk" && all_digits(tok[1])) {
        p.has_layer = true;
        p.layer_id = (uint32_t)std::stoul(tok[1]);
    } else {
        return p; // experts are always layer-scoped in practice
    }
    for (size_t i = 1; i + 1 < tok.size(); i++) {
        const std::string& t = tok[i];
        int kind = -1;
        if (t == "ffn_gate") kind = 0;
        else if (t == "ffn_up") kind = 1;
        else if (t == "ffn_down") kind = 2;
        else if (t == "ffn_gate_exps") { p.is_expert = true; p.merged = true; p.tensor_kind = 0; break; }
        else if (t == "ffn_up_exps") { p.is_expert = true; p.merged = true; p.tensor_kind = 1; break; }
        else if (t == "ffn_down_exps") { p.is_expert = true; p.merged = true; p.tensor_kind = 2; break; }
        if (kind >= 0) {
            const std::string& next = tok[i + 1];
            if (all_digits(next)) {
                p.is_expert = true; p.tensor_kind = kind; p.expert_id = (uint32_t)std::stoul(next);
            }
            break; // first FFN kind token decides
        }
    }
    return p;
}

bool ends_with(const std::string& s, const std::string& suf) {
    return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

} // namespace

// ---------------------------------------------------------------- writer ---

bool SidecarWriter::write(const std::string& path, const gguf::GgufFile& gf, const std::string& source_path) {
    std::ifstream src(source_path, std::ios::binary | std::ios::ate);
    if (!src) return false;
    const int64_t s64 = src.tellg();
    if (s64 < 0) return false;
    const uint64_t src_size = (uint64_t)s64;
    src.seekg(0);
    std::vector<uint8_t> buf(src_size);
    if (src_size) src.read((char*)buf.data(), (std::streamsize)src_size);
    if (!src && src_size) return false;
    const auto sha = common::sha256(buf.data(), buf.size());

    constexpr uint64_t HEADER_SIZE = 128;
    constexpr uint64_t DIR_ENTRY_SIZE = 48;

    // Tensor records + expert scan (one name pass feeds both).
    std::vector<TensorRecord> records;
    records.reserve(gf.tensors.size());
    { uint64_t id = 1;
      for (auto& t : gf.tensors) {
        TensorRecord tr;
        tr.tensor_id = id++;
        tr.name = t.name;
        NameParse np = parse_expert_name(t.name);
        if (np.has_layer) tr.layer_id = np.layer_id;
        tr.expert_id = np.is_expert ? np.expert_id : 0xFFFFFFFFu;
        tr.gguf_type = t.type;
        tr.rank = t.n_dims;
        tr.dims = t.dims;
        tr.source_offset = gf.data_offset + t.offset;
        uint64_t numel = 1;
        for (uint32_t d = 0; d < t.n_dims; d++) numel *= t.dims[d];
        tensor_bytes(t.type, numel, tr.payload_length);
        tr.first_chunk = 0;
        tr.chunk_count = 0;
        records.push_back(tr);
      } }

    // Expert directory records.
    std::vector<ExpertRecord> experts;
    ExpertDirPrologue ep;
    for (auto& tr : records) {
        NameParse np = parse_expert_name(tr.name);
        if (!np.is_expert) continue;
        uint64_t numel = 1;
        for (uint32_t d = 0; d < tr.rank; d++) numel *= tr.dims[d];
        uint64_t count = 1;
        uint64_t slice_bytes = tr.payload_length; // per-expert named tensors own the full payload
        if (np.merged) {
            count = tr.dims.back();
            if (tr.rank < 2 || numel % count != 0) continue; // malformed merged tensor: skip
            // Expert slice bytes via the same type table; exact for unblocked
            // types and for block-aligned quant slices (ggml requires
            // ne0 % blck_size == 0, so expert slices never split a quant block).
            tensor_bytes(tr.gguf_type, numel / count, slice_bytes);
        }
        for (uint64_t e = 0; e < count; e++) {
            ExpertRecord er;
            er.layer_id = np.layer_id;
            er.expert_id = np.merged ? (uint32_t)e : np.expert_id;
            er.tensor_kind = (uint32_t)np.tensor_kind;
            er.layout = np.merged ? 1u : 0u;
            er.parent_tensor_id = tr.tensor_id;
            er.byte_offset = np.merged ? e * slice_bytes : 0;
            er.logical_bytes = slice_bytes;
            er.gguf_type = tr.gguf_type;
            er.flags = 0;
            experts.push_back(er);
        }
    }
    if (!experts.empty()) {
        uint32_t ml = 0, me = 0;
        for (auto& e : experts) { ml = std::max(ml, e.layer_id); me = std::max(me, e.expert_id); }
        ep.num_layers = ml + 1;
        ep.num_experts = me + 1;
        for (auto& [k, v] : gf.string_kv) {
            if (ends_with(k, ".expert_used_count")) {
                try { ep.top_k = (uint32_t)std::stoul(v); } catch (...) {}
            }
        }
    }

    // Chunk records: v0 = one chunk per tensor, chunk_id == tensor_id.
    // Checksum is CRC32C of the actual source slice (source is already in memory).
    std::vector<ChunkRecord> chunks;
    chunks.reserve(records.size());
    for (auto& tr : records) {
        ChunkRecord cr;
        cr.chunk_id = tr.tensor_id;
        cr.parent_tensor_id = tr.tensor_id;
        cr.tensor_relative_offset = 0;
        cr.source_offset = tr.source_offset;
        cr.stored_bytes = tr.payload_length;
        cr.logical_bytes = tr.payload_length;
        if (tr.source_offset + tr.payload_length <= src_size && tr.payload_length) {
            cr.checksum = common::crc32c(buf.data() + tr.source_offset, (size_t)tr.payload_length);
        }
        cr.flags = 0;
        chunks.push_back(cr);
    }

    // Serialize section bodies in memory (exact sizes known before any write).
    std::vector<uint8_t> tensor_body, chunk_body, expert_body;
    bool has_experts = !experts.empty();
    for (auto& tr : records) {
        push_u64(tensor_body, tr.tensor_id);
        push_str(tensor_body, tr.name);
        push_u32(tensor_body, tr.layer_id);
        push_u32(tensor_body, tr.expert_id);
        push_u32(tensor_body, tr.gguf_type);
        push_u32(tensor_body, tr.rank);
        for (uint64_t d : tr.dims) push_u64(tensor_body, d);
        push_u64(tensor_body, tr.source_offset);
        push_u64(tensor_body, tr.payload_length);
        push_u64(tensor_body, tr.first_chunk);
        push_u64(tensor_body, tr.chunk_count);
    }
    for (auto& cr : chunks) {
        push_u64(chunk_body, cr.chunk_id);
        push_u64(chunk_body, cr.parent_tensor_id);
        push_u64(chunk_body, cr.tensor_relative_offset);
        push_u64(chunk_body, cr.source_offset);
        push_u64(chunk_body, cr.stored_bytes);
        push_u64(chunk_body, cr.logical_bytes);
        push_u32(chunk_body, cr.checksum);
        push_u32(chunk_body, cr.flags);
    }
    if (has_experts) {
        push_u32(expert_body, ep.num_layers);
        push_u32(expert_body, ep.num_experts);
        push_u32(expert_body, ep.top_k);
        push_u32(expert_body, ep.flags);
        for (auto& er : experts) {
            push_u32(expert_body, er.layer_id);
            push_u32(expert_body, er.expert_id);
            push_u32(expert_body, er.tensor_kind);
            push_u32(expert_body, er.layout);
            push_u64(expert_body, er.parent_tensor_id);
            push_u64(expert_body, er.byte_offset);
            push_u64(expert_body, er.logical_bytes);
            push_u32(expert_body, er.gguf_type);
            push_u32(expert_body, er.flags);
        }
    }

    // Section directory + bodies.
    const uint32_t section_count = has_experts ? 3u : 2u;
    const uint64_t dir_size = (uint64_t)section_count * DIR_ENTRY_SIZE;
    const uint64_t body_start = HEADER_SIZE + dir_size;
    const uint64_t body_end = body_start + tensor_body.size() + chunk_body.size() + expert_body.size();

    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;

    // Header (crc32c over [0..124) is patched after the fact; padding [104..128) stays zero).
    f.write("MOEFSIDX", 8);
    wr_u16(f, 1); // major
    wr_u16(f, 1); // minor
    wr_u32(f, (uint32_t)HEADER_SIZE);
    wr_u32(f, 0x01020304); // little-endian marker
    wr_u32(f, 0); // flags
    wr_u64(f, src_size);
    f.write((char*)sha.digest, 32);
    uint8_t zeros16[16] = {0};
    f.write((char*)zeros16, 16); // model_id
    wr_u32(f, section_count);
    wr_u64(f, HEADER_SIZE); // directory_offset
    wr_u64(f, body_end);    // file_bytes = exact end of file
    const int64_t crc_pos = (int64_t)f.tellp();
    wr_u32(f, 0);
    while ((uint64_t)f.tellp() < HEADER_SIZE) wr_u8(f, 0);

    // Section directory.
    auto wr_dir_entry = [&](uint32_t type, uint64_t offset, uint64_t length, uint64_t count, uint32_t crc) {
        wr_u32(f, type);
        wr_u32(f, 1); // section version
        wr_u32(f, 0); // flags
        wr_u32(f, 0); // reserved
        wr_u64(f, offset);
        wr_u64(f, length);
        wr_u64(f, count);
        wr_u32(f, crc);
        wr_u32(f, 0); // reserved2
    };

    uint64_t off = body_start;
    uint64_t tensor_off = off;
    off += tensor_body.size();
    uint64_t chunk_off = off;
    off += chunk_body.size();
    uint64_t expert_off = off;
    off += expert_body.size();

    uint32_t tensor_crc = common::crc32c(tensor_body.data(), tensor_body.size());
    uint32_t chunk_crc = common::crc32c(chunk_body.data(), chunk_body.size());
    uint32_t expert_crc = has_experts ? common::crc32c(expert_body.data(), expert_body.size()) : 0;

    wr_dir_entry(SECTION_TENSOR_DIR, tensor_off, tensor_body.size(), records.size(), tensor_crc);
    if (has_experts)
        wr_dir_entry(SECTION_EXPERT_DIR, expert_off, expert_body.size(), experts.size(), expert_crc);
    wr_dir_entry(SECTION_CHUNK_DIR, chunk_off, chunk_body.size(), chunks.size(), chunk_crc);

    // Bodies.
    f.write((const char*)tensor_body.data(), (std::streamsize)tensor_body.size());
    f.write((const char*)chunk_body.data(), (std::streamsize)chunk_body.size());
    if (has_experts)
        f.write((const char*)expert_body.data(), (std::streamsize)expert_body.size());
    if (!f) return false;
    f.flush();
    f.close();

    // Patch header crc32c: over bytes [0..124) with the crc field zeroed.
    {
        std::ifstream rf(path, std::ios::binary);
        if (!rf) return false;
        std::vector<uint8_t> hdr(HEADER_SIZE - 4);
        rf.read((char*)hdr.data(), (std::streamsize)hdr.size());
        rf.close();
        std::memset(hdr.data() + crc_pos, 0, 4); // crc field position inside the window
        uint32_t crc = common::crc32c(hdr.data(), hdr.size());
        std::fstream pf(path, std::ios::binary | std::ios::in | std::ios::out);
        if (!pf) return false;
        pf.seekp(crc_pos);
        pf.write((char*)&crc, 4);
        pf.close();
    }
    return true;
}

// ---------------------------------------------------------------- reader ---

namespace {

struct DirEntryRaw {
    uint32_t type = 0, version = 0, flags = 0, reserved = 0, crc = 0, reserved2 = 0;
    uint64_t offset = 0, length = 0, record_count = 0;
};

std::string read_err_suffix(const char* what, uint64_t pos) {
    return std::string(what) + " (at file offset " + std::to_string(pos) + ")";
}

bool parse_body(const uint8_t* p, uint64_t len, uint64_t count,
                std::vector<TensorRecord>& out, std::string* err) {
    uint64_t pos = 0;
    for (uint64_t i = 0; i < count; i++) {
        auto need = [&](uint64_t n) -> bool {
            if (pos + n > len) { if (err) *err = read_err_suffix("tensor dir truncated", 0); return false; }
            return true;
        };
        if (!need(8)) return false;
        TensorRecord tr;
        std::memcpy(&tr.tensor_id, p + pos, 8); pos += 8;
        if (!need(8)) return false;
        uint64_t name_len; std::memcpy(&name_len, p + pos, 8); pos += 8;
        if (name_len > 8192) { if (err) *err = "implausible tensor name length"; return false; }
        if (!need(name_len)) return false;
        tr.name.assign((const char*)p + pos, (size_t)name_len); pos += name_len;
        if (!need(16 + 4)) return false;
        std::memcpy(&tr.layer_id, p + pos, 4);        pos += 4;
        std::memcpy(&tr.expert_id, p + pos, 4);       pos += 4;
        std::memcpy(&tr.gguf_type, p + pos, 4);       pos += 4;
        std::memcpy(&tr.rank, p + pos, 4);            pos += 4;
        if (tr.rank > 8) { if (err) *err = "implausible tensor rank"; return false; }
        if (!need(8 * tr.rank)) return false;
        tr.dims.resize(tr.rank);
        for (uint32_t d = 0; d < tr.rank; d++) { std::memcpy(&tr.dims[d], p + pos, 8); pos += 8; }
        if (!need(32)) return false;
        std::memcpy(&tr.source_offset, p + pos, 8);   pos += 8;
        std::memcpy(&tr.payload_length, p + pos, 8);  pos += 8;
        std::memcpy(&tr.first_chunk, p + pos, 8);     pos += 8;
        std::memcpy(&tr.chunk_count, p + pos, 8);     pos += 8;
        out.push_back(std::move(tr));
    }
    if (pos != len) { if (err) *err = "tensor dir length mismatch"; return false; }
    return true;
}

bool parse_body(const uint8_t* p, uint64_t len, uint64_t count,
                std::vector<ChunkRecord>& out, std::string* err) {
    uint64_t pos = 0;
    for (uint64_t i = 0; i < count; i++) {
        if (pos + 52 > len) { if (err) *err = "chunk dir truncated"; return false; }
        ChunkRecord cr;
        std::memcpy(&cr.chunk_id, p + pos, 8);              pos += 8;
        std::memcpy(&cr.parent_tensor_id, p + pos, 8);      pos += 8;
        std::memcpy(&cr.tensor_relative_offset, p + pos, 8);pos += 8;
        std::memcpy(&cr.source_offset, p + pos, 8);         pos += 8;
        std::memcpy(&cr.stored_bytes, p + pos, 8);          pos += 8;
        std::memcpy(&cr.logical_bytes, p + pos, 8);         pos += 8;
        std::memcpy(&cr.checksum, p + pos, 4);              pos += 4;
        std::memcpy(&cr.flags, p + pos, 4);                 pos += 4;
        out.push_back(cr);
    }
    if (pos != len) { if (err) *err = "chunk dir length mismatch"; return false; }
    return true;
}

bool parse_body(const uint8_t* p, uint64_t len, uint64_t count,
                std::vector<ExpertRecord>& out, ExpertDirPrologue& ep, std::string* err) {
    if (len < 16) { if (err) *err = "expert dir too small for prologue"; return false; }
    std::memcpy(&ep.num_layers, p, 4);
    std::memcpy(&ep.num_experts, p + 4, 4);
    std::memcpy(&ep.top_k, p + 8, 4);
    std::memcpy(&ep.flags, p + 12, 4);
    uint64_t pos = 16;
    for (uint64_t i = 0; i < count; i++) {
        if (pos + 48 > len) { if (err) *err = "expert dir truncated"; return false; }
        ExpertRecord er;
        std::memcpy(&er.layer_id, p + pos, 4);      pos += 4;
        std::memcpy(&er.expert_id, p + pos, 4);     pos += 4;
        std::memcpy(&er.tensor_kind, p + pos, 4);   pos += 4;
        std::memcpy(&er.layout, p + pos, 4);        pos += 4;
        std::memcpy(&er.parent_tensor_id, p + pos, 8); pos += 8;
        std::memcpy(&er.byte_offset, p + pos, 8);   pos += 8;
        std::memcpy(&er.logical_bytes, p + pos, 8); pos += 8;
        std::memcpy(&er.gguf_type, p + pos, 4);     pos += 4;
        std::memcpy(&er.flags, p + pos, 4);         pos += 4;
        out.push_back(er);
    }
    if (pos != len) { if (err) *err = "expert dir length mismatch"; return false; }
    return true;
}

bool read_header(const uint8_t* data, uint64_t size, SidecarHeader& h, std::string* err) {
    if (size < 128) { if (err) *err = "file smaller than header"; return false; }
    if (std::memcmp(data, "MOEFSIDX", 8) != 0) { if (err) *err = "bad sidecar magic"; return false; }
    std::memcpy(&h.format_major, data + 8, 2);
    std::memcpy(&h.format_minor, data + 10, 2);
    std::memcpy(&h.header_bytes, data + 12, 4);
    std::memcpy(&h.byte_order, data + 16, 4);
    std::memcpy(&h.flags, data + 20, 4);
    std::memcpy(&h.source_size, data + 24, 8);
    std::memcpy(h.source_fingerprint, data + 32, 32);
    std::memcpy(h.model_id, data + 64, 16);
    std::memcpy(&h.section_count, data + 80, 4);
    std::memcpy(&h.directory_offset, data + 84, 8);
    std::memcpy(&h.file_bytes, data + 92, 8);
    std::memcpy(&h.header_crc32c, data + 100, 4);
    if (h.format_major != 1 || h.format_minor < 1) {
        if (err) *err = "unsupported sidecar format (regenerate with moefs-index)";
        return false;
    }
    if (h.header_bytes != 128) { if (err) *err = "unexpected header size"; return false; }
    if (h.byte_order != 0x01020304) { if (err) *err = "unsupported byte order"; return false; }
    // CRC32C over [0..124) with the stored crc field zeroed.
    std::vector<uint8_t> probe(data, data + 124);
    std::memset(probe.data() + 100, 0, 4);
    if (common::crc32c(probe.data(), probe.size()) != h.header_crc32c) {
        if (err) *err = "header CRC32C mismatch";
        return false;
    }
    return true;
}

bool load_all(const std::string& path, SidecarData& out, std::string* err) {
    out = SidecarData{}; // never accumulate across calls
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { if (err) *err = "cannot open sidecar"; return false; }
    const int64_t s64 = f.tellg();
    if (s64 < 0) { if (err) *err = "cannot size sidecar"; return false; }
    const uint64_t fsize = (uint64_t)s64;
    f.seekg(0);
    std::vector<uint8_t> data(fsize);
    if (fsize) f.read((char*)data.data(), (std::streamsize)fsize);
    if (!f && fsize) { if (err) *err = "short sidecar read"; return false; }

    if (!read_header(data.data(), fsize, out.header, err)) return false;
    const uint64_t hsz = out.header.header_bytes;
    if (out.header.directory_offset != hsz) { if (err) *err = "directory must follow the header"; return false; }
    if (out.header.file_bytes != fsize) { if (err) *err = "file_bytes does not match file size"; return false; }

    const uint64_t dcount = out.header.section_count;
    if (dcount > 4096) { if (err) *err = "implausible section count"; return false; }
    if (hsz + dcount * 48 > fsize) { if (err) *err = "directory overruns file"; return false; }

    std::vector<DirEntryRaw> dir(dcount);
    for (uint64_t i = 0; i < dcount; i++) {
        const uint8_t* e = data.data() + hsz + i * 48;
        DirEntryRaw d;
        std::memcpy(&d.type, e, 4);
        std::memcpy(&d.version, e + 4, 4);
        std::memcpy(&d.flags, e + 8, 4);
        std::memcpy(&d.reserved, e + 12, 4);
        std::memcpy(&d.offset, e + 16, 8);
        std::memcpy(&d.length, e + 24, 8);
        std::memcpy(&d.record_count, e + 32, 8);
        std::memcpy(&d.crc, e + 40, 4);
        std::memcpy(&d.reserved2, e + 44, 4);
        dir[i] = d;
        SectionEntry se;
        se.type = d.type; se.version = d.version; se.offset = d.offset;
        se.length = d.length; se.record_count = d.record_count; se.checksum = d.crc;
        out.sections.push_back(se);
        if (d.version != 1) { if (err) *err = "unsupported section version"; return false; }
        if (d.offset < hsz + dcount * 48 || d.offset + d.length > fsize) {
            if (err) *err = "section body out of bounds";
            return false;
        }
        // Body CRC32C (covers the exact declared body region).
        if (common::crc32c(data.data() + d.offset, (size_t)d.length) != d.crc) {
            const char* name = d.type == SECTION_TENSOR_DIR ? "tensor dir"
                             : d.type == SECTION_EXPERT_DIR ? "expert dir"
                             : d.type == SECTION_CHUNK_DIR ? "chunk dir"
                             : d.type == SECTION_STRING_TABLE ? "string table" : "unknown section";
            if (err) *err = std::string(name) + " body CRC32C mismatch";
            return false;
        }
    }

    for (auto& d : dir) {
        const uint8_t* body = data.data() + d.offset;
        std::string se_err;
        switch (d.type) {
            case SECTION_TENSOR_DIR:
                if (!parse_body(body, d.length, d.record_count, out.tensors, &se_err)) {
                    if (err) *err = "tensor dir: " + se_err; return false;
                }
                break;
            case SECTION_CHUNK_DIR:
                if (!parse_body(body, d.length, d.record_count, out.chunks, &se_err)) {
                    if (err) *err = "chunk dir: " + se_err; return false;
                }
                break;
            case SECTION_EXPERT_DIR:
                if (!parse_body(body, d.length, d.record_count, out.experts, out.experts_prologue, &se_err)) {
                    if (err) *err = "expert dir: " + se_err; return false;
                }
                break;
            default:
                break; // unknown section type: skipped by length
        }
    }

    // Cross-record validations.
    {
        std::vector<uint64_t> tids;
        tids.reserve(out.tensors.size());
        for (auto& t : out.tensors) {
            if (t.tensor_id == 0) { if (err) *err = "zero tensor id"; return false; }
            tids.push_back(t.tensor_id);
            if (t.source_offset + t.payload_length > out.header.source_size) {
                if (err) *err = "tensor payload out of source bounds: " + t.name;
                return false;
            }
        }
        std::sort(tids.begin(), tids.end());
        if (std::adjacent_find(tids.begin(), tids.end()) != tids.end()) {
            if (err) *err = "duplicate tensor id"; return false;
        }
        auto find_tensor = [&](uint64_t id) -> const TensorRecord* {
            for (auto& t : out.tensors) if (t.tensor_id == id) return &t;
            return nullptr;
        };
        std::vector<uint64_t> cids;
        for (auto& c : out.chunks) {
            if (!c.stored_bytes) { if (err) *err = "empty chunk record"; return false; }
            cids.push_back(c.chunk_id);
            const TensorRecord* par = find_tensor(c.parent_tensor_id);
            if (!par) { if (err) *err = "chunk parent tensor missing"; return false; }
            if (c.source_offset + c.stored_bytes > out.header.source_size) {
                if (err) *err = "chunk payload out of source bounds"; return false;
            }
        }
        std::sort(cids.begin(), cids.end());
        if (std::adjacent_find(cids.begin(), cids.end()) != cids.end()) {
            if (err) *err = "duplicate chunk id"; return false;
        }
        if (!out.experts.empty()) {
            std::vector<uint64_t> keys;
            for (auto& e : out.experts) {
                const TensorRecord* par = find_tensor(e.parent_tensor_id);
                if (!par) { if (err) *err = "expert parent tensor missing"; return false; }
                if (e.tensor_kind > 2) { if (err) *err = "bad expert tensor_kind"; return false; }
                if (e.layout > 1) { if (err) *err = "bad expert layout"; return false; }
                if (e.byte_offset + e.logical_bytes > par->payload_length) {
                    if (err) *err = "expert slice out of parent payload bounds"; return false;
                }
                keys.push_back(((uint64_t)e.layer_id << 40) | ((uint64_t)e.expert_id << 16) |
                               ((uint64_t)e.tensor_kind << 8) | e.layout);
            }
            std::sort(keys.begin(), keys.end());
            if (std::adjacent_find(keys.begin(), keys.end()) != keys.end()) {
                if (err) *err = "duplicate expert record"; return false;
            }
        }
        if (!out.experts.empty() && out.experts_prologue.top_k > out.experts_prologue.num_experts) {
            if (out.experts_prologue.num_experts > 0) {
                if (err) *err = "top_k larger than expert count"; return false;
            }
        }
    }
    return true;
}

} // namespace

bool SidecarReader::read_full(const std::string& path, SidecarData& out, std::string* err) {
    return load_all(path, out, err);
}

bool SidecarReader::read(const std::string& path, SidecarHeader& out,
                         std::vector<SectionEntry>& sections, std::vector<TensorRecord>& tensors) {
    SidecarData data;
    std::string err;
    if (!load_all(path, data, &err)) return false;
    out = data.header;
    sections = std::move(data.sections);
    tensors = std::move(data.tensors);
    return true;
}

bool SidecarReader::verify(const std::string& path, const std::string& source_path, std::string* err) {
    SidecarData data;
    if (!load_all(path, data, err)) return false;

    std::ifstream src(source_path, std::ios::binary | std::ios::ate);
    if (!src) { if (err) *err = "cannot open source model"; return false; }
    const int64_t s64 = src.tellg();
    const uint64_t src_size = s64 > 0 ? (uint64_t)s64 : 0;
    if (src_size != data.header.source_size) {
        if (err) *err = "source size different from fingerprinted size";
        return false;
    }
    src.seekg(0);
    std::vector<uint8_t> buf(src_size);
    if (src_size) src.read((char*)buf.data(), (std::streamsize)src_size);
    if (!src && src_size) { if (err) *err = "short source read"; return false; }
    auto sha = common::sha256(buf.data(), buf.size());
    if (std::memcmp(sha.digest, data.header.source_fingerprint, 32) != 0) {
        if (err) *err = "source fingerprint different from sidecar record";
        return false;
    }
    // Chunk checksums: CRC32C over each source slice.
    for (auto& c : data.chunks) {
        if (c.source_offset + c.stored_bytes > src_size) {
            if (err) *err = "chunk payload out of source bounds"; return false;
        }
        uint32_t crc = common::crc32c(buf.data() + c.source_offset, (size_t)c.stored_bytes);
        if (crc != c.checksum) {
            if (err) *err = "chunk checksum mismatch (source bytes changed?)";
            return false;
        }
    }
    return true;
}

} } // namespaces
