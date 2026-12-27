#ifndef EMBED_H
#define EMBED_H

#include <stdint.h>
#include "virtio_blk.h"

/*
 * Streaming lookup for Neutrino-2's tiered embedding table
 * (`embed.tier_of_tok` |u1 [200058] and `embed.row_of_tok` <u4 [200058]).
 */

typedef struct {
    uint64_t tier_off;
    uint64_t row_off;
} embed_index_t;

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
