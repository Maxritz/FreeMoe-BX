/**
 * @file q8.hpp
 * @brief Row-wise symmetric int8 quantization for expert FFN weights.
 *
 * Storage layout (row-major, per row): float32 scale, then int8_t q[cols].
 * Dequantized value = q * scale. Row-wise scales keep per-output-channel
 * dynamic range; alignment is naturally 4 bytes because the scale leads.
 */
#pragma once
#include <cstdint>
#include <cstddef>
#include <vector>

namespace moefs { namespace quant {

inline size_t row_bytes(int cols) { return sizeof(float) + (size_t)cols; }

/// Quantize a row-major [rows x cols] float matrix into packed row-wise Q8.
void quantize_rowwise(const float* w, int rows, int cols, std::vector<uint8_t>& out);

/// Dequantize packed row-wise Q8 back to float (exact inverse of quantize_rowwise modulo Q8 error).
void dequantize_rowwise(const uint8_t* blob, int rows, int cols, std::vector<float>& out);

/// Dot product of one packed Q8 row (scale + int8 weights) against a float vector.
/// Returns scale * sum(q_j * x_j). x must have `cols` elements.
float dot_row(const uint8_t* row_q8, const float* x, int cols);

/// Fused GEMV for a packed Q8 matrix [rows x cols] against a float vector.
void gemv_rowwise(const uint8_t* blob, int rows, int cols, const float* x, float* out);

} } // namespaces
