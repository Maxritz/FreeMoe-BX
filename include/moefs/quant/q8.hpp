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

// ----- pure int8 GEMV: int8 weights x int8 activations -> int32 accumulator -----

/// Symmetric per-vector activation quantization (absmax/127). q values in [-127,127].
void quantize_vector_i8(const float* x, int n, int8_t* out_q, float* out_scale);

/// Integer GEMV: per row, acc_i32 = sum(w_i8 * x_i8); out[r] = acc * w_scale(r) * x_scale.
/// w rows use the same packed layout as above (fp32 scale then int8 weights).
/// This is the strict int8 path: arithmetic in int only until the final multiply.
void gemv_i8_rowwise(const uint8_t* blob, int rows, int cols, const int8_t* xq,
                     float x_scale, float* out);

/// Deterministic error bound for gemv_i8 vs the float dot(w, x):
/// |err| <= w_scale * x_scale * sum(|q_w|), because each activation quantization
/// round-off is exactly <= 0.5 * x_scale. wq points at the row's int8 weights.
float gemv_i8_error_bound(int cols, float w_scale, float x_scale, const int8_t* wq);

} } // namespaces
