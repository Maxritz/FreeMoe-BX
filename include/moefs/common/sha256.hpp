#pragma once
#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>

namespace moefs { namespace common {

// SHA-256 (FIPS 180-4)
struct Sha256 {
    uint8_t digest[32];
};
Sha256 sha256(const uint8_t* data, size_t len);
std::string sha256_hex(const uint8_t* data, size_t len);

} } // namespaces