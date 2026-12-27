#ifndef MOE_H
#define MOE_H

#include <stdint.h>

/*
 * Minimal Mixture-of-Experts (MoE) top-K router for Neutrino-2
 * (24 layers x 128 experts per layer, biased by `router_bias` [24, 128]).
 */

#define MOE_NUM_EXPERTS 128u

static inline void moe_topk(const float *scores, uint32_t n, uint32_t k,
                            uint32_t *out_idx, float *out_val) {
    for (uint32_t j = 0; j < k; j++) {
        out_idx[j] = 0;
        out_val[j] = -1e30f;
    }
    for (uint32_t i = 0; i < n; i++) {
        float v = scores[i];
        if (v > out_val[k - 1]) {
            uint32_t pos = k - 1;
            while (pos > 0 && v > out_val[pos - 1]) {
                out_val[pos] = out_val[pos - 1];
                out_idx[pos] = out_idx[pos - 1];
                pos--;
            }
            out_val[pos] = v;
            out_idx[pos] = i;
        }
    }
}

#endif /* MOE_H */
