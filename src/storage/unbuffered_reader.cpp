#include "moefs/storage/unbuffered_reader.hpp"
#include <windows.h>
#include <vector>
#include <string>
#include <cstring>

namespace moefs { namespace storage {

UnbufferedOverlappedReader::UnbufferedOverlappedReader() {}
UnbufferedOverlappedReader::~UnbufferedOverlappedReader() { Close(); }

bool UnbufferedOverlappedReader::Open(const std::string& path) {
    int wlen = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    std::vector<wchar_t> wbuf(wlen);
    MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wbuf.data(), wlen);
    HANDLE h = CreateFileW(wbuf.data(), GENERIC_READ,
                           FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                           OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;
    handle_ = h;
    return true;
}

ReadResult UnbufferedOverlappedReader::ReadSync(const ReadRequest& req) {
    ReadResult res{};
    res.chunk_id = req.chunk_id;
    if (!handle_) { res.error_code = -1; return res; }
    // align offset and length up
    uint64_t aligned_off = (req.offset / alignment_) * alignment_;
    uint64_t pad_before = req.offset - aligned_off;
    uint64_t aligned_len = ((req.length + pad_before + alignment_ - 1) / alignment_) * alignment_;
    if (aligned_len == 0) aligned_len = alignment_;
    std::vector<uint8_t> buf(aligned_len);
    OVERLAPPED ov{};
    ov.hEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    ov.Offset = (DWORD)(aligned_off & 0xFFFFFFFF);
    ov.OffsetHigh = (DWORD)(aligned_off >> 32);
    DWORD bytes = 0;
    BOOL ok = ReadFile((HANDLE)handle_, buf.data(), (DWORD)aligned_len, &bytes, &ov);
    if (!ok && GetLastError() == ERROR_IO_PENDING) {
        GetOverlappedResult((HANDLE)handle_, &ov, &bytes, TRUE);
    }
    CloseHandle(ov.hEvent);
    // extract requested subrange
    uint64_t avail = bytes;
    uint64_t start = pad_before;
    uint64_t take = req.length;
    if (start + take > avail) take = (avail > start) ? (avail - start) : 0;
    std::vector<uint8_t> out(take);
    if (take > 0) std::memcpy(out.data(), buf.data() + start, take);
    res.data = std::move(out);
    res.bytes_read = take;
    res.error_code = 0;
    return res;
}

void UnbufferedOverlappedReader::Close() {
    if (handle_) { CloseHandle((HANDLE)handle_); handle_ = nullptr; }
}

} } // namespaces