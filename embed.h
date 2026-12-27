#ifndef EMBED_H
#define EMBED_H

#include <stdint.h>
#include "virtio_blk.h"
#include "ops.h"

/*
 * Streaming lookup and dequant for Neutrino-2's tiered embedding table
 * (`embed.tier_of_tok`, `embed.row_of_tok`, `embed.t0_w`, `embed.sg`, `embed.Q`).
 */

typedef struct {
    uint64_t tier_off;
    uint64_t row_off;
    uint64_t t0_w_off;
    uint64_t sg_off;
    uint64_t norm_off;
} embed_index_t;

static inline int embed_read_f32_row(uint64_t base_off, uint32_t row, uint32_t dim, float *out) {
    static uint8_t sec[512] __attribute__((aligned(16)));
    uint64_t abs_off = base_off + (uint64_t)row * (uint64_t)dim * 4ULL;
    uint32_t copied = 0;
    while (copied < dim * 4u) {
        uint64_t cur = abs_off + copied;
        if (virtio_blk_read_sector(cur / 512, sec) != 0) return -1;
        uint32_t in_sec = (uint32_t)(cur % 512);
        uint32_t chunk = 512u - in_sec;
        uint32_t rem = dim * 4u - copied;
        if (chunk > rem) chunk = rem;
        uint8_t *dst = (uint8_t *)out + copied;
        for (uint32_t i = 0; i < chunk; i++) dst[i] = sec[in_sec + i];
        copied += chunk;
    }
    return 0;
}

static inline int embed_dequant_t0(const embed_index_t *idx, uint32_t row,
                                   uint32_t dim, float *out) {
    if (embed_read_f32_row(idx->t0_w_off, row, dim, out) != 0) return -1;
    if (idx->norm_off != 0) {
        static float nw[256];
        uint32_t nd = dim < 256 ? dim : 256;
        if (embed_read_f32_row(idx->norm_off, 0, nd, nw) == 0) {
            ops_rmsnorm(out, out, nw, nd, 1e-5f);
        }
    }
    return 0;
}

static inline int embed_read_tok_meta(const embed_index_t *idx, uint32_t tok_id,
                                      uint8_t *out_tier, uint32_t *out_row) {
    static uint8_t sec[512] __attribute__((aligned(16)));
    uint64_t t_abs = idx->tier_off + (uint64_t)tok_id;
    if (virtio_blk_read_sector(t_abs / 512, sec) != 0) return -1;
    *out_tier = sec[t_abs % 512];

    uint64_t r_abs = idx->row_off + (uint64_t)tok_id * 4ULL;
    if (virtio_blk_read_sector(r_abs / 512, sec) != 0) return -2;
    uint64_t roff = r_abs % 512;
    *out_row = *(const uint32_t *)(sec + roff);
    return 0;
}

#endif /* EMBED_H */
