#include "moefs/gguf/gguf_reader.hpp"
#include <cassert>
#include <iostream>

int main() {
    auto gf = moefs::gguf::GgufReader::open("C:/Users/rr/acrux-500m.gguf");
    assert(gf.tensors.size() == 290);
    assert(gf.kv_count == 27);
    assert(gf.file_size > 0);
    assert(gf.data_offset > 0);
    std::cout << "gguf tests passed: " << gf.tensors.size() << " tensors\n";
    return 0;
}