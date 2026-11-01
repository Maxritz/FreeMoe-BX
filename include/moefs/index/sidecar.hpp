/**
 * @file sidecar.hpp
 * @brief MoEFS sidecar index (MOEFSIDX) format: header, writer, reader, verifier.
 */
#pragma once
#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>
#include <fstream>
#include "moefs/gguf/gguf_reader.hpp"

namespace moefs { namespace index {

struct SidecarHeader {
    char magic[8] = {'M','O','E','F','S','I','D','X'};
    uint16_t format_major = 1;
    uint16_t format_minor = 0;
    uint32_t header_bytes = 0;
    uint32_t byte_order = 0x01020304; // little-endian marker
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
    static bool read(const std::string& path, SidecarHeader& out);
    static bool verify(const std::string& path, const std::string& source_path);
};

} } // namespaces