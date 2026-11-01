#include "moefs/gguf/gguf_reader.hpp"
#include "moefs/storage/storage_reader.hpp"
#include "moefs/storage/unbuffered_reader.hpp"
#include <iostream>
#include <string>
#include <chrono>

int main(int argc, char** argv) {
    std::string model; std::string mode = "buffered";
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--model" && i+1 < argc) model = argv[++i];
        else if (a == "--io" && i+1 < argc) mode = argv[++i];
    }
    if (model.empty() || (mode != "buffered" && mode != "unbuffered")) {
        std::cerr << "usage: moefs-bench --model model.gguf [--io buffered|unbuffered]\n"; return 1;
    }
    auto gf = moefs::gguf::GgufReader::open(model);
    moefs::storage::BufferedOverlappedReader br;
    moefs::storage::UnbufferedOverlappedReader ur;
    bool use_unbuffered = (mode == "unbuffered");
    moefs::storage::IStorageReader& r = use_unbuffered
        ? static_cast<moefs::storage::IStorageReader&>(ur)
        : static_cast<moefs::storage::IStorageReader&>(br);
    if (!r.Open(model)) { std::cerr << "open failed\n"; return 1; }
    auto t0 = std::chrono::high_resolution_clock::now();
    uint64_t total = 0;
    for (auto& t : gf.tensors) {
        moefs::storage::ReadRequest req{t.offset, 1024, 0};
        auto res = r.ReadSync(req);
        total += res.bytes_read;
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::cout << "io=" << mode << " tensors=" << gf.tensors.size()
              << " bytes=" << total << " time=" << ms << "ms\n";
    r.Close();
    return 0;
}
