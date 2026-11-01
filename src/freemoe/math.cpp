#include "freemoe/math.hpp"

#if defined(__AVX2__)
#include <immintrin.h>
#define FM_SIMD 1
#else
#define FM_SIMD 0
#endif

namespace freemoe { namespace math {

bool has_avx2() { return FM_SIMD == 1; }

void gemm(const float* A, const float* B, float* C,
          std::size_t m, std::size_t n, std::size_t k) {
#if FM_SIMD
    for (std::size_t i = 0; i < m; i++) {
        for (std::size_t j = 0; j < n; j++) {
            __m256 acc = _mm256_setzero_ps();
            std::size_t kk = 0;
            for (; kk + 8 <= k; kk += 8) {
                __m256 va = _mm256_loadu_ps(A + i*k + kk);
                // gather B column j: B[kk*n + j], B[(kk+1)*n+j], ...
                // B is row-major [k,n], so column j is strided by n. Use scalar gather fallback.
                float bvals[8];
                for (int t = 0; t < 8; t++) bvals[t] = B[(kk+t)*n + j];
                __m256 vb = _mm256_loadu_ps(bvals);
                acc = _mm256_fmadd_ps(va, vb, acc);
            }
            float tmp[8]; _mm256_storeu_ps(tmp, acc);
            float s = tmp[0]+tmp[1]+tmp[2]+tmp[3]+tmp[4]+tmp[5]+tmp[6]+tmp[7];
            for (; kk < k; kk++) s += A[i*k+kk] * B[kk*n + j];
            C[i*n + j] = s;
        }
    }
#else
    for (std::size_t i = 0; i < m; i++)
        for (std::size_t j = 0; j < n; j++) {
            float s = 0;
            for (std::size_t kk = 0; kk < k; kk++) s += A[i*k+kk] * B[kk*n + j];
            C[i*n + j] = s;
        }
#endif
}

} } // namespaces