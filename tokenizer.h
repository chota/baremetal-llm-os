#ifndef TOKENIZER_H
#define TOKENIZER_H

#include <stdint.h>
#include "neutrino.h"

/*
 * Zero-copy Neutrino-2 vocabulary table view (vocab_ids + tok_to_sub).
 * Points straight into mapped .weights bytes in RAM.
 */

typedef struct {
    const int32_t *vocab_ids;
    uint32_t       vocab_count;
    const int32_t *tok_to_sub;
    uint32_t       sub_count;
} tokenizer_view_t;

static inline int tokenizer_mount(const void *model_base, tokenizer_view_t *out) {
    uint64_t off = 0, nb = 0;
    if (neutrino_find_tensor(model_base, "vocab_ids", &off, &nb) != 0) {
        return -1;
    }
    out->vocab_ids   = (const int32_t *)((const uint8_t *)model_base + off);
    out->vocab_count = (uint32_t)(nb / sizeof(int32_t));

    if (neutrino_find_tensor(model_base, "tok_to_sub", &off, &nb) == 0) {
        out->tok_to_sub = (const int32_t *)((const uint8_t *)model_base + off);
        out->sub_count  = (uint32_t)(nb / sizeof(int32_t));
    } else {
        out->tok_to_sub = (const int32_t *)0;
        out->sub_count  = 0;
    }
    return 0;
}

#endif /* TOKENIZER_H */
