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
    if (model.empty() || index.empty()) {
        std::cerr << "usage: moefs-verify --model model.gguf --index model.moefs\n";
        return 1;
    }
    std::string err;
    bool ok = moefs::index::SidecarReader::verify(index, model, &err);
    std::cout << (ok ? "VERIFY OK" : "VERIFY FAIL") << "\n";
    if (!ok && !err.empty()) std::cout << "reason: " << err << "\n";
    return ok ? 0 : 1;
}