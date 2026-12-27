#ifndef HEAD_H
#define HEAD_H

#include <stdint.h>
#include "virtio_blk.h"

/*
 * Streaming readout for Neutrino-2's `head.t0_w` (<f2 [58, 2304]) and
 * `head.inv_perm` (<u4 [200058]) directly off the 4.5 GB FV51MAC1 disk.
 */

static inline float fp16_to_f32(uint16_t h) {
    float out;
    __asm__ volatile("fmov s0, %w1\n\tfcvt %s0, h0" : "=w"(out) : "r"(h) : "s0");
    return out;
}

static inline int head_read_f16_row(uint64_t base_off, uint32_t row, uint32_t dim, float *out) {
    static uint8_t sec[512] __attribute__((aligned(16)));
    uint64_t abs_off = base_off + (uint64_t)row * 2304ULL * 2ULL;
    uint32_t bytes = dim * 2u;
    uint32_t copied = 0;
    uint16_t raw[128];
    if (dim > 128) return -1;
    while (copied < bytes) {
        uint64_t cur = abs_off + copied;
        if (virtio_blk_read_sector(cur / 512, sec) != 0) return -2;
        uint32_t in_sec = (uint32_t)(cur % 512);
        uint32_t chunk = 512u - in_sec;
        uint32_t rem = bytes - copied;
        if (chunk > rem) chunk = rem;
        uint8_t *dst = (uint8_t *)raw + copied;
        for (uint32_t i = 0; i < chunk; i++) dst[i] = sec[in_sec + i];
        copied += chunk;
    }
    for (uint32_t i = 0; i < dim; i++) {
        out[i] = fp16_to_f32(raw[i]);
    }
    return 0;
}

static inline int head_inv_perm_lookup(uint64_t inv_perm_off, uint32_t row, uint32_t *out_tok) {
    static uint8_t sec[512] __attribute__((aligned(16)));
    uint64_t abs_off = inv_perm_off + (uint64_t)row * 4ULL;
    if (virtio_blk_read_sector(abs_off / 512, sec) != 0) return -1;
    *out_tok = *(const uint32_t *)(sec + (abs_off % 512));
    return 0;
}

#endif /* HEAD_H */
