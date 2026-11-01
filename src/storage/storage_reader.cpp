#include "moefs/storage/storage_reader.hpp"
#include <windows.h>
#include <vector>
#include <string>

namespace moefs { namespace storage {

BufferedOverlappedReader::BufferedOverlappedReader() {}
BufferedOverlappedReader::~BufferedOverlappedReader() { Close(); }

bool BufferedOverlappedReader::Open(const std::string& path) {
    int wlen = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    std::vector<wchar_t> wbuf(wlen);
    MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wbuf.data(), wlen);
    HANDLE h = CreateFileW(wbuf.data(), GENERIC_READ,
                           FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                           OPEN_EXISTING, FILE_FLAG_OVERLAPPED, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;
    handle_ = h;
    HANDLE iocp = CreateIoCompletionPort(h, nullptr, 0, 0);
    if (!iocp) { CloseHandle(h); handle_ = nullptr; return false; }
    iocp_ = iocp;
    return true;
}

ReadResult BufferedOverlappedReader::ReadSync(const ReadRequest& req) {
    ReadResult res{};
    res.chunk_id = req.chunk_id;
    if (!handle_) { res.error_code = -1; return res; }
    std::vector<uint8_t> buf(req.length);
    OVERLAPPED ov{};
    ov.hEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    ov.Offset = (DWORD)(req.offset & 0xFFFFFFFF);
    ov.OffsetHigh = (DWORD)(req.offset >> 32);
    DWORD bytes = 0;
    BOOL ok = ReadFile((HANDLE)handle_, buf.data(), (DWORD)req.length, &bytes, &ov);
    if (!ok) {
        DWORD err = GetLastError();
        if (err != ERROR_IO_PENDING) {
            CloseHandle(ov.hEvent);
            res.error_code = (int32_t)err;
            return res;
        }
        // wait for completion
        if (!GetOverlappedResult((HANDLE)handle_, &ov, &bytes, TRUE)) {
            CloseHandle(ov.hEvent);
            res.error_code = (int32_t)GetLastError();
            return res;
        }
    } else {
        // synchronous completion; bytes already set
    }
    CloseHandle(ov.hEvent);
    if (bytes > buf.size()) bytes = (DWORD)buf.size();
    buf.resize(bytes);
    res.data = std::move(buf);
    res.bytes_read = bytes;
    res.error_code = 0;
    return res;
}

void BufferedOverlappedReader::Close() {
    if (iocp_) { CloseHandle((HANDLE)iocp_); iocp_ = nullptr; }
    if (handle_) { CloseHandle((HANDLE)handle_); handle_ = nullptr; }
}

} } // namespaces
