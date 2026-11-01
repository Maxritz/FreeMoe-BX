#pragma once
#include <cstdint>
#include <cstddef>
#include <vector>

namespace moefs { namespace common {

uint32_t crc32c(const uint8_t* data, size_t len);
uint32_t crc32(const uint8_t* data, size_t len);

} } // namespaces