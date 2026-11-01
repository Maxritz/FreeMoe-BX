/**
 * @file sidecar.hpp
 * @brief MOEFSIDX sidecar index: section directory, tensor/chunk/expert dirs.
 *
 * Format v1.1 (little-endian, fixed-width where noted):
 *   - 128-byte header (ends with CRC32C over bytes [0..124) with the crc field
 *     zeroed; reserved zero padding at [104..128)).
 *   - Section directory at header.directory_offset: section_count fixed 48-byte
 *     entries {u32 type, u32 version, u32 flags, u32 reserved, u64 offset,
 *     u64 length, u64 record_count, u32 crc32c, u32 reserved2}. Each crc32c
 *     covers the section body bytes at [offset .. offset+length).
 *   - Section bodies follow the directory back-to-back in directory order.
 *
 * Sections:
 *   SECTION_TENSOR_DIR  v1: per tensor — u64 tensor_id, u64 name_len + name,
 *     u32 layer_id, u32 expert_id (0xFFFFFFFF = none), u32 gguf_type, u32 rank,
 *     dims[u64 x rank], u64 source_offset, u64 payload_length, u64 first_chunk,
 *     u64 chunk_count.
 *   SECTION_CHUNK_DIR   v1: one chunk per tensor — 6x u64 + 2x u32;
 *     chunk_id == parent_tensor_id == tensor id (v0 scheme);
 *     checksum = CRC32C of the source payload slice.
 *   SECTION_EXPERT_DIR  v1: prologue {u32 num_layers, u32 num_experts,
 *     u32 top_k (0 = unknown from source kv), u32 flags} then 48-byte records
 *     {u32 layer_id, u32 expert_id, u32 tensor_kind (0 gate, 1 up, 2 down),
 *     u32 layout (0 = own expert tensor, 1 = slice of a merged experts tensor),
 *     u64 parent_tensor_id, u64 byte_offset, u64 logical_bytes, u32 gguf_type,
 *     u32 reserved}. Emitted only when routed FFN expert tensors are detected
 *     in the source GGUF (ffn_gate/ffn_up/ffn_down, per-expert token or
 *     *_exps merged last-dim count).
 *   SECTION_STRING_TABLE is reserved and never emitted yet.
 *
 * Readers require version 1 sections and skip unknown section types by
 * directory length. Sidecars are fully regenerable indexes (no user data);
 * old-format files fail with a regeneration error.
 */
#pragma once
#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>
#include <fstream>
#include "moefs/gguf/gguf_reader.hpp"

namespace moefs { namespace index {

// Section types
enum SectionType : uint32_t {
    SECTION_TENSOR_DIR = 1,
    SECTION_EXPERT_DIR = 2,
    SECTION_CHUNK_DIR = 3,
    SECTION_STRING_TABLE = 4,
};

struct SectionEntry {
    uint32_t type = 0;
    uint32_t version = 1;
    uint64_t offset = 0;
    uint64_t length = 0;
    uint64_t record_count = 0;
    uint32_t checksum = 0;
};

struct TensorRecord {
    uint64_t tensor_id = 0;
    std::string name;
    uint32_t layer_id = 0;
    uint32_t expert_id = 0; // 0xFFFFFFFF = none
    uint32_t gguf_type = 0;
    uint32_t rank = 0;
    std::vector<uint64_t> dims;
    uint64_t source_offset = 0;
    uint64_t payload_length = 0;
    uint64_t first_chunk = 0;
    uint64_t chunk_count = 0;
};

struct ExpertRecord {
    uint32_t layer_id = 0;
    uint32_t expert_id = 0;
    uint32_t tensor_kind = 0; // 0 gate, 1 up, 2 down
    uint32_t layout = 0;      // 0 own expert tensor, 1 slice of merged experts tensor
    uint64_t parent_tensor_id = 0;
    uint64_t byte_offset = 0;     // byte offset of this expert slice inside the parent payload
    uint64_t logical_bytes = 0;   // byte length of this expert slice in source representation
    uint32_t gguf_type = 0;
    uint32_t flags = 0;
};

struct ExpertDirPrologue {
    uint32_t num_layers = 0;  // distinct layer ids + 1 (0 when no experts)
    uint32_t num_experts = 0; // distinct expert ids + 1
    uint32_t top_k = 0;       // routed-experts-per-token from source kv, 0 = unknown
    uint32_t flags = 0;
};

struct ChunkRecord {
    uint64_t chunk_id = 0;
    uint64_t parent_tensor_id = 0;
    uint64_t tensor_relative_offset = 0;
    uint64_t source_offset = 0;
    uint64_t stored_bytes = 0;
    uint64_t logical_bytes = 0;
    uint32_t checksum = 0;
    uint32_t flags = 0;
};

struct SidecarHeader {
    char magic[8] = {'M','O','E','F','S','I','D','X'};
    uint16_t format_major = 1;
    uint16_t format_minor = 1;
    uint32_t header_bytes = 0;
    uint32_t byte_order = 0x01020304;
    uint32_t flags = 0;
    uint64_t source_size = 0;
    uint8_t source_fingerprint[32] = {0};
    uint8_t model_id[16] = {0};
    uint32_t section_count = 0;
    uint64_t directory_offset = 0;
    uint64_t file_bytes = 0;
    uint32_t header_crc32c = 0;
};

struct SidecarData {
    SidecarHeader header;
    std::vector<SectionEntry> sections;
    std::vector<TensorRecord> tensors;
    std::vector<ExpertRecord> experts;
    ExpertDirPrologue experts_prologue;
    std::vector<ChunkRecord> chunks;
};

class SidecarWriter {
public:
    /// Writes a v1.1 sidecar for the given parsed GGUF. Requires the source file
    /// to be unreadable-corrupt free; hashes it for the fingerprint.
    static bool write(const std::string& path, const gguf::GgufFile& gf, const std::string& source_path);
};

class SidecarReader {
public:
    /// Full parse + validation. On false, *err (when provided) carries the reason.
    static bool read_full(const std::string& path, SidecarData& out, std::string* err = nullptr);
    /// Legacy delegate: parse + validate; fills header/sections/tensors only.
    static bool read(const std::string& path, SidecarHeader& out, std::vector<SectionEntry>& sections, std::vector<TensorRecord>& tensors);
    /// Hash the source and check the sidecar end-to-end (format, CRCs, sections).
    static bool verify(const std::string& path, const std::string& source_path, std::string* err = nullptr);
};

} } // namespaces
