#ifndef OPS_H
#define OPS_H

#include <stdint.h>

/*
 * Freestanding transformer math kernels (no libm / libc dependency).
 * Targets AArch64 bare-metal with NEON/FP enabled (CPACR_EL1.FPEN = 3).
 */

static inline float k_sqrtf(float x) {
    if (x <= 0.0f) return 0.0f;
    float r;
    __asm__ volatile("fsqrt %s0, %s1" : "=w"(r) : "w"(x));
    return r;
}

static inline float k_expf(float x) {
    /* Clamp for numerical safety, then 2^(x / ln2) style Taylor approximation */
    if (x < -80.0f) return 0.0f;
    if (x >  80.0f) x = 80.0f;
    /* Reduce x into [-0.5, 0.5] via repeated halving: exp(x) = exp(x/2^k)^(2^k) */
    int k = 0;
    float y = x;
    while (y > 0.5f || y < -0.5f) {
        y *= 0.5f;
        k++;
    }
    /* 6th-order Taylor series on [-0.5, 0.5] */
    float term = 1.0f;
    float sum  = 1.0f;
    for (int i = 1; i <= 6; i++) {
        term *= y / (float)i;
        sum  += term;
    }
    while (k-- > 0) {
        sum *= sum;
    }
    return sum;
}

static inline void ops_rmsnorm(float *out, const float *x, const float *weight,
                               uint32_t n, float eps) {
    float ss = 0.0f;
    for (uint32_t i = 0; i < n; i++) {
        ss += x[i] * x[i];
    }
    float inv = 1.0f / k_sqrtf(ss / (float)n + eps);
    for (uint32_t i = 0; i < n; i++) {
        out[i] = x[i] * inv * weight[i];
    }
}

static inline void ops_softmax(float *x, uint32_t n) {
    if (n == 0) return;
    float maxv = x[0];
    for (uint32_t i = 1; i < n; i++) {
        if (x[i] > maxv) maxv = x[i];
    }
    float sum = 0.0f;
    for (uint32_t i = 0; i < n; i++) {
        x[i] = k_expf(x[i] - maxv);
        sum += x[i];
    }
    float inv = 1.0f / sum;
    for (uint32_t i = 0; i < n; i++) {
        x[i] *= inv;
    }
}

static inline float ops_silu(float x) {
    return x / (1.0f + k_expf(-x));
}

static inline void ops_swiglu(float *out, const float *gate, const float *up, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) {
        out[i] = ops_silu(gate[i]) * up[i];
    }
}

#endif /* OPS_H */
