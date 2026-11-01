#include "moefs/common/crc.hpp"

namespace moefs { namespace common {

uint32_t crc32(const uint8_t* data, size_t len) {
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; i++) {
        c ^= data[i];
        for (int k = 0; k < 8; k++) c = (c >> 1) ^ (0xEDB88320u & (-(int)(c & 1)));
    }
    return c ^ 0xFFFFFFFFu;
}

// CRC32C (Castagnoli) polynomial 0x82608EDB
uint32_t crc32c(const uint8_t* data, size_t len) {
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; i++) {
        c ^= data[i];
        for (int k = 0; k < 8; k++) c = (c >> 1) ^ (0x82608EDB & (-(int)(c & 1)));
    }
    return c ^ 0xFFFFFFFFu;
}

} } // namespaces
