#ifndef FERMION_H
#define FERMION_H

#include <stdint.h>
#include "virtio_blk.h"
#include "embed.h"

/*
 * Neutrino-2 (FV51MAC1) rotation & codebook primitives:
 *   - embed.sg:      <f4 [2304]     (per-channel scale)
 *   - embed.Q:       <f4 [9, 9]     (block rotation matrix)
 *   - exp_lut_i8:    |i1 [1024, 4]  (expert quantization codebook)
 *   - vocab_lut_i8:  |i1 [1024, 4]  (vocab quantization codebook)
 */

static inline int fermion_apply_q9(float *vec, const float q[81], uint32_t dim) {
    float tmp[9];
    for (uint32_t b = 0; b + 9u <= dim; b += 9u) {
        for (int r = 0; r < 9; r++) {
            float acc = 0.0f;
            for (int c = 0; c < 9; c++) {
                acc += q[r * 9 + c] * vec[b + (uint32_t)c];
            }
            tmp[r] = acc;
        }
        for (int r = 0; r < 9; r++) {
            vec[b + (uint32_t)r] = tmp[r];
        }
    }
    return 0;
}

static inline int fermion_read_lut_sample(uint64_t lut_off, int8_t out4[4]) {
    static uint8_t sec[512] __attribute__((aligned(16)));
    if (virtio_blk_read_sector(lut_off / 512, sec) != 0) return -1;
    uint32_t in_sec = (uint32_t)(lut_off % 512);
    for (int i = 0; i < 4; i++) out4[i] = (int8_t)sec[in_sec + (uint32_t)i];
    return 0;
}

/* Decode 4 weights from a 1024-entry int8 codebook (exp_lut_i8 / vocab_lut_i8). */
static inline int fermion_decode_lut4(uint64_t lut_off, uint32_t code_idx,
                                      float scale, float out4[4]) {
    static uint8_t sec[512] __attribute__((aligned(16)));
    uint64_t abs_off = lut_off + (uint64_t)(code_idx & 1023u) * 4ULL;
    if (virtio_blk_read_sector(abs_off / 512, sec) != 0) return -1;
    uint32_t in_sec = (uint32_t)(abs_off % 512);
    for (int i = 0; i < 4; i++) {
        out4[i] = (float)((int8_t)sec[in_sec + (uint32_t)i]) * scale;
    }
    return 0;
}

#endif /* FERMION_H */
