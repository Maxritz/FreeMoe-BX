#include "moefs/gguf/gguf_reader.hpp"
#include "moefs/index/sidecar.hpp"
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    std::string input, output;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--input" && i+1 < argc) input = argv[++i];
        else if (a == "--output" && i+1 < argc) output = argv[++i];
    }
    if (input.empty() || output.empty()) {
        std::cerr << "usage: moefs-index --input model.gguf --output model.moefs\n";
        return 1;
    }
    auto gf = moefs::gguf::GgufReader::open(input);
    std::cout << "tensors: " << gf.tensors.size() << " kv: " << gf.kv_count << "\n";
    if (!moefs::index::SidecarWriter::write(output, gf, input)) {
        std::cerr << "sidecar write failed\n";
        std::remove(output.c_str());
        return 1;
    }
    // Report what actually landed in the index.
    moefs::index::SidecarData data;
    std::string err;
    if (moefs::index::SidecarReader::read_full(output, data, &err)) {
        bool has_expert_section = false;
        for (auto& s : data.sections)
            if (s.type == moefs::index::SECTION_EXPERT_DIR) has_expert_section = true;
        std::cout << "wrote " << output << " (sections=" << data.sections.size()
                  << ", tensors=" << data.tensors.size()
                  << ", experts=" << (has_expert_section ? std::to_string(data.experts.size()) : "none")
                  << ", bytes=" << data.header.file_bytes << ")\n";
    } else {
        std::cerr << "wrote " << output << " but re-parse failed: " << err << "\n";
        return 1;
    }
    return 0;
}
