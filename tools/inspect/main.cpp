#include "moefs/gguf/gguf_reader.hpp"
#include "moefs/index/sidecar.hpp"
#include <iostream>
#include <string>

static const char* section_name(uint32_t type) {
    switch (type) {
        case moefs::index::SECTION_TENSOR_DIR: return "tensor_dir";
        case moefs::index::SECTION_EXPERT_DIR: return "expert_dir";
        case moefs::index::SECTION_CHUNK_DIR: return "chunk_dir";
        case moefs::index::SECTION_STRING_TABLE: return "string_table";
        default: return "unknown";
    }
}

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
        moefs::index::SidecarData data;
        std::string err;
        if (moefs::index::SidecarReader::read_full(index, data, &err)) {
            std::cout << "\nSidecar: format=" << data.header.format_major << "." << data.header.format_minor
                      << " file_bytes=" << data.header.file_bytes
                      << " source_size=" << data.header.source_size << "\n";
            std::cout << "Sections:\n";
            for (auto& s : data.sections) {
                std::cout << "  " << section_name(s.type) << " v" << s.version
                          << " records=" << s.record_count
                          << " bytes=" << s.length
                          << " crc=0x" << std::hex << s.checksum << std::dec << "\n";
            }
            if (!data.experts.empty()) {
                auto& ep = data.experts_prologue;
                std::cout << "Expert map: layers=" << ep.num_layers
                          << " experts=" << ep.num_experts
                          << " top_k=" << (ep.top_k ? std::to_string(ep.top_k) : "unknown")
                          << " records=" << data.experts.size() << "\n";
                for (size_t i = 0; i < data.experts.size() && i < 8; i++) {
                    auto& e = data.experts[i];
                    std::cout << "  layer=" << e.layer_id << " expert=" << e.expert_id
                              << " kind=" << (e.tensor_kind == 0 ? "gate" : e.tensor_kind == 1 ? "up" : "down")
                              << " layout=" << (e.layout == 0 ? "own" : "merged-slice")
                              << " parent=" << e.parent_tensor_id
                              << " bytes=" << e.logical_bytes << "\n";
                }
                if (data.experts.size() > 8) std::cout << "  ...\n";
            } else {
                std::cout << "Expert map: none (no routed FFN expert tensors detected)\n";
            }
        } else {
            std::cout << "\nSidecar parse failed: " << err << "\n";
        }
    }
    return 0;
}
