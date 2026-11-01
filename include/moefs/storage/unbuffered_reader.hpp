#pragma once
#include "moefs/storage/storage_reader.hpp"

namespace moefs { namespace storage {

class UnbufferedOverlappedReader : public IStorageReader {
public:
    UnbufferedOverlappedReader();
    ~UnbufferedOverlappedReader();
    bool Open(const std::string& path) override;
    ReadResult ReadSync(const ReadRequest& req) override;
    void Close() override;
private:
    void* handle_ = nullptr;
    uint32_t alignment_ = 4096;
};

} } // namespaces