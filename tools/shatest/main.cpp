#include "moefs/common/sha256.hpp"
#include <iostream>
int main() {
    const char* s = "abc";
    std::cout << moefs::common::sha256_hex((const uint8_t*)s, 3) << "\n";
    // expected: ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad
    return 0;
}