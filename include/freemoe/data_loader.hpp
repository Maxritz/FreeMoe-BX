/**
 * @file data_loader.hpp
 * @brief Utilities for loading/saving flat binary token-ID files for FreeMoe training.
 * @details Token IDs are stored as uint32 arrays, produced by scripts/tokenize_gigatoken.py.
 */
#pragma once
#include <cstdint>
#include <cstddef>
#include <vector>
#include <string>
#include <fstream>

namespace freemoe { namespace data {

// Load a flat binary file of uint32 token IDs.
inline std::vector<uint32_t> load_token_ids(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return {};
    std::size_t sz = (std::size_t)f.tellg();
    f.seekg(0);
    std::vector<uint32_t> ids(sz / sizeof(uint32_t));
    f.read(reinterpret_cast<char*>(ids.data()), ids.size() * sizeof(uint32_t));
    return ids;
}

// Save token IDs to binary file.
inline void save_token_ids(const std::string& path, const std::vector<uint32_t>& ids) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(ids.data()), ids.size() * sizeof(uint32_t));
}

} } // namespaces