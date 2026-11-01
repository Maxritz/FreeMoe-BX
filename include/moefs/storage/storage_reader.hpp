/**
 * @file storage_reader.hpp
 * @brief Windows storage abstraction: buffered overlapped I/O via IOCP.
 */
#pragma once
#include <cstdint>
#include <string>
#include <functional>
#include <vector>

namespace moefs { namespace storage {

struct ReadRequest { uint64_t offset; uint64_t length; uint64_t chunk_id; };
struct ReadResult { uint64_t chunk_id; uint64_t bytes_read; int32_t error_code; std::vector<uint8_t> data; };

class IStorageReader {
public:
    virtual ~IStorageReader() = default;
    virtual bool Open(const std::string& path) = 0;
    virtual ReadResult ReadSync(const ReadRequest& req) = 0;
    virtual void Close() = 0;
};

// Buffered overlapped reader using Windows overlapped I/O + IOCP
class BufferedOverlappedReader : public IStorageReader {
public:
    BufferedOverlappedReader();
    ~BufferedOverlappedReader();
    bool Open(const std::string& path) override;
    ReadResult ReadSync(const ReadRequest& req) override;
    void Close() override;
private:
    void* handle_ = nullptr; // HANDLE
    void* iocp_ = nullptr;
};

} } // namespaces