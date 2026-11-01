#include "moefs/storage/storage_reader.hpp"
#include <iostream>
int main() {
    moefs::storage::BufferedOverlappedReader r;
    if (!r.Open("C:\\Users\\rr\\acrux-500m.gguf")) { std::cerr << "open fail\n"; return 1; }
    moefs::storage::ReadRequest req{0, 64, 0};
    auto res = r.ReadSync(req);
    std::cout << "bytes=" << res.bytes_read << " err=" << res.error_code << "\n";
    r.Close();
    return 0;
}