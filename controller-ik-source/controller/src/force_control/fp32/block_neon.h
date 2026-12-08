#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct {
  uint64_t optimized;
  uint64_t fallback;
  uint64_t repacks;
} FqNeonStats;
/* One cache per QDLDL workspace. Concurrent use of distinct caches is safe.
 * Invalidate after every numeric factorization, including rho updates. */
void* fq_neon_create(void);
void fq_neon_destroy(void* cache);
void fq_neon_invalidate(void* cache);
/* Returns 1 if solved; 0 leaves x unchanged for original QDLDL fallback. */
int fq_neon_solve(void* cache, long long n, const long long* p,
                  const long long* i, const float* l,
                  const float* inverse_diagonal, float* x);
FqNeonStats fq_neon_stats(const void* cache);
#ifdef __cplusplus
}
#endif
