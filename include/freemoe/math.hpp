#pragma once
#include <cstddef>
#include <vector>

namespace freemoe {
namespace math {

// GEMM: C[m,n] = A[m,k] * B[k,n] (row-major)
void gemm(const float* A, const float* B, float* C,
          std::size_t m, std::size_t n, std::size_t k);

// Returns true if AVX2 available at compile time
bool has_avx2();

} // namespace math
} // namespace freemoe