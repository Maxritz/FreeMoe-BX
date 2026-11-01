#include "moefs/gguf/gguf_reader.hpp"
#include "moefs/index/sidecar.hpp"
#include <cassert>
#include <iostream>

int main() {
    auto gf = moefs::gguf::GgufReader::open("C:/Users/rr/acrux-500m.gguf");
    const char* src = "C:/Users/rr/acrux-500m.gguf";
    const char* out = "C:/tmp/test_sidecar.moefs";
    moefs::index::SidecarWriter::write(out, gf, src);
    bool ok = moefs::index::SidecarReader::verify(out, src);
    assert(ok);
    std::cout << "sidecar round-trip OK\n";
    return 0;
}