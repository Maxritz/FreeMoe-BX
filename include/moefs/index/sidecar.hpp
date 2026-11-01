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
    uint64_t first_tensor = 0;
    uint32_t tensor_count = 0;
    uint64_t logical_bytes = 0;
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
    uint16_t format_minor = 0;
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

class SidecarWriter {
public:
    static void write(const std::string& path, const gguf::GgufFile& gf, const std::string& source_path);
};

class SidecarReader {
public:
    static bool read(const std::string& path, SidecarHeader& out, std::vector<SectionEntry>& sections, std::vector<TensorRecord>& tensors);
    static bool verify(const std::string& path, const std::string& source_path);
};

} } // namespaces