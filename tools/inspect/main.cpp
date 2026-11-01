#include "moefs/gguf/gguf_reader.hpp"
#include "moefs/index/sidecar.hpp"
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    std::string model, index;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--model" && i+1 < argc) model = argv[++i];
        else if (a == "--index" && i+1 < argc) index = argv[++i];
    }
    if (model.empty()) { std::cerr << "usage: moefs-inspect --model model.gguf [--index model.moefs]\n"; return 1; }
    auto gf = moefs::gguf::GgufReader::open(model);
    std::cout << "GGUF version: " << gf.version << "\n";
    std::cout << "tensors: " << gf.tensors.size() << " kv: " << gf.kv_count << "\n";
    std::cout << "data_offset: " << gf.data_offset << " file_size: " << gf.file_size << "\n";
    std::cout << "\nKV metadata:\n";
    for (auto& [k,v] : gf.string_kv) std::cout << "  " << k << " = " << v << "\n";
    std::cout << "\nTensors (first 20):\n";
    for (size_t i = 0; i < gf.tensors.size() && i < 20; i++) {
        auto& t = gf.tensors[i];
        std::cout << "  " << t.name << " type=" << t.type << " dims=[";
        for (size_t d = 0; d < t.dims.size(); d++) { if (d) std::cout << ","; std::cout << t.dims[d]; }
        std::cout << "] offset=" << t.offset << "\n";
    }
    if (!index.empty()) {
        moefs::index::SidecarHeader h;
        std::vector<moefs::index::SectionEntry> secs;
        std::vector<moefs::index::TensorRecord> tens;
        if (moefs::index::SidecarReader::read(index, h, secs, tens)) {
            std::cout << "\nSidecar: sections=" << h.section_count << " source_size=" << h.source_size << "\n";
        }
    }
    return 0;
}
