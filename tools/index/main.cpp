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
    moefs::index::SidecarWriter::write(output, gf, input);
    std::cout << "wrote " << output << "\n";
    return 0;
}