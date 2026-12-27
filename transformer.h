#ifndef TRANSFORMER_H
#define TRANSFORMER_H

#include <stdint.h>
#include "arena.h"
#include "nf4.h"
#include "ops.h"

/*
 * Freestanding AArch64 transformer forward-pass building block.
 * Designed for zero-copy Neutrino-2 weights (custom nf4_centroids) and
 * NightRun-style pre-allocated KV cache in arena.h.
 */

typedef struct {
    uint32_t hidden_size;
    uint32_t intermediate_size;
    uint32_t num_layers;
    uint32_t num_heads;
    uint32_t num_kv_heads;
    uint32_t vocab_size;
    uint32_t max_seq_len;
} tf_config_t;

typedef struct {
    float *k_cache; /* [num_layers, max_seq_len, kv_dim] */
    float *v_cache; /* [num_layers, max_seq_len, kv_dim] */
    float *x;       /* [hidden_size] */
    float *xb;      /* [hidden_size] */
    float *gate;    /* [intermediate_size] */
    float *up;      /* [intermediate_size] */
    float *logits;  /* [vocab_size] */
} tf_state_t;

static inline int tf_alloc_state(arena_t *a, const tf_config_t *cfg, tf_state_t *st) {
    uint64_t kv_dim = (uint64_t)(cfg->hidden_size / cfg->num_heads) * cfg->num_kv_heads;
    uint64_t kv_bytes = (uint64_t)cfg->num_layers * cfg->max_seq_len * kv_dim * sizeof(float);
    st->k_cache = (float *)arena_alloc(a, kv_bytes, 16);
    st->v_cache = (float *)arena_alloc(a, kv_bytes, 16);
    st->x       = (float *)arena_alloc(a, (uint64_t)cfg->hidden_size * sizeof(float), 16);
    st->xb      = (float *)arena_alloc(a, (uint64_t)cfg->hidden_size * sizeof(float), 16);
    st->gate    = (float *)arena_alloc(a, (uint64_t)cfg->intermediate_size * sizeof(float), 16);
    st->up      = (float *)arena_alloc(a, (uint64_t)cfg->intermediate_size * sizeof(float), 16);
    st->logits  = (float *)arena_alloc(a, (uint64_t)cfg->vocab_size * sizeof(float), 16);
    return (st->k_cache && st->v_cache && st->x && st->xb && st->gate && st->up && st->logits) ? 0 : -1;
}

static inline uint32_t tf_argmax(const float *logits, uint32_t n) {
    uint32_t best = 0;
    float best_v = logits[0];
    for (uint32_t i = 1; i < n; i++) {
        if (logits[i] > best_v) {
            best_v = logits[i];
            best = i;
        }
    }
    return best;
}

#endif /* TRANSFORMER_H */
