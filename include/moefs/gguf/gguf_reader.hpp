/**
 * @file gguf_reader.hpp
 * @brief GGUF file parser (header, metadata, tensor directory).
 */
#pragma once
#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>
#include <map>
#include <fstream>
#include <stdexcept>

namespace moefs { namespace gguf {

enum GgufType : uint32_t {
    GGUF_TYPE_UINT8 = 0, GGUF_TYPE_INT8 = 1, GGUF_TYPE_UINT16 = 2, GGUF_TYPE_INT16 = 3,
    GGUF_TYPE_UINT32 = 4, GGUF_TYPE_INT32 = 5, GGUF_TYPE_FLOAT32 = 6, GGUF_TYPE_BOOL = 7,
    GGUF_TYPE_STRING = 8, GGUF_TYPE_ARRAY = 9, GGUF_TYPE_UINT64 = 10, GGUF_TYPE_INT64 = 11,
    GGUF_TYPE_FLOAT64 = 12
};

struct GgufTensorInfo {
    std::string name;
    uint32_t n_dims = 0;
    std::vector<uint64_t> dims;
    uint32_t type = 0; // ggml type
    uint64_t offset = 0;
};

struct GgufFile {
    uint32_t version = 0;
    uint64_t tensor_count = 0;
    uint64_t kv_count = 0;
    uint32_t alignment = 32;
    std::map<std::string, std::string> string_kv; // simplified: store string values
    std::vector<GgufTensorInfo> tensors;
    uint64_t data_offset = 0;
    uint64_t file_size = 0;
};

class GgufReader {
public:
    static GgufFile open(const std::string& path);
};

} } // namespaces