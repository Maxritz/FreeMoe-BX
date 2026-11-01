#include "moefs/quant/q8.hpp"
#include <cmath>
#include <cstring>

namespace moefs { namespace quant {

static const float kZeroScale = 1e-8f;

void quantize_rowwise(const float* w, int rows, int cols, std::vector<uint8_t>& out) {
    out.resize(rows * row_bytes(cols));
    uint8_t* p = out.data();
    for (int r = 0; r < rows; r++) {
        const float* wr = w + (size_t)r * cols;
        float mx = 0.f;
        for (int c = 0; c < cols; c++) mx = std::max(mx, std::fabs(wr[c]));
        float scale = mx / 127.0f;
        if (scale <= 0.f) scale = kZeroScale;
        std::memcpy(p, &scale, 4);
        int8_t* q = reinterpret_cast<int8_t*>(p + 4);
        for (int c = 0; c < cols; c++) {
            float v = wr[c] / scale;
            int qi = (int)std::lroundf(v);
            if (qi > 127) qi = 127;
            if (qi < -127) qi = -127;
            q[c] = (int8_t)qi;
        }
        p += row_bytes(cols);
    }
}

void dequantize_rowwise(const uint8_t* blob, int rows, int cols, std::vector<float>& out) {
    out.assign((size_t)rows * cols, 0.f);
    const uint8_t* p = blob;
    for (int r = 0; r < rows; r++) {
        float scale = 0.f;
        std::memcpy(&scale, p, 4);
        const int8_t* q = reinterpret_cast<const int8_t*>(p + 4);
        float* o = out.data() + (size_t)r * cols;
        for (int c = 0; c < cols; c++) o[c] = (float)q[c] * scale;
        p += row_bytes(cols);
    }
}

float dot_row(const uint8_t* row_q8, const float* x, int cols) {
    float scale = 0.f;
    std::memcpy(&scale, row_q8, 4);
    const int8_t* q = reinterpret_cast<const int8_t*>(row_q8 + 4);
    float acc = 0.f;
    for (int c = 0; c < cols; c++) acc += (float)q[c] * x[c];
    return acc * scale;
}

void gemv_rowwise(const uint8_t* blob, int rows, int cols, const float* x, float* out) {
    const uint8_t* p = blob;
    for (int r = 0; r < rows; r++) {
        out[r] = dot_row(p, x, cols);
        p += row_bytes(cols);
    }
}

void quantize_vector_i8(const float* x, int n, int8_t* out_q, float* out_scale) {
    float mx = 0.f;
    for (int i = 0; i < n; i++) mx = std::max(mx, std::fabs(x[i]));
    float s = mx / 127.0f;
    if (s <= 0.f) s = kZeroScale;
    *out_scale = s;
    for (int i = 0; i < n; i++) {
        float v = x[i] / s;
        int qi = (int)std::lroundf(v);
        if (qi > 127) qi = 127;
        if (qi < -127) qi = -127;
        out_q[i] = (int8_t)qi;
    }
}

void gemv_i8_rowwise(const uint8_t* blob, int rows, int cols, const int8_t* xq,
                     float x_scale, float* out) {
    const uint8_t* p = blob;
    float init_x = x_scale;
    for (int r = 0; r < rows; r++) {
        float w_scale = 0.f;
        std::memcpy(&w_scale, p, 4);
        const int8_t* w = reinterpret_cast<const int8_t*>(p + 4);
        int32_t acc = 0;
        for (int c = 0; c < cols; c++) acc += (int32_t)w[c] * (int32_t)xq[c];
        out[r] = (float)acc * w_scale * init_x;
        p += row_bytes(cols);
    }
}

float gemv_i8_error_bound(int cols, float w_scale, float x_scale, const int8_t* wq) {
    float sum = 0.f;
    for (int c = 0; c < cols; c++) sum += (float)std::abs(wq[c]);
    return w_scale * x_scale * sum;
}

} } // namespaces
