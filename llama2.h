#ifndef LLAMA2_H
#define LLAMA2_H

#include <stdint.h>
#include "arena.h"
#include "ops.h"

/*
 * Minimal freestanding bare-metal llama2.c (stories15M.bin) inference engine.
 * Standard open-weights FP32 format:
 *   - Config (7 x int32_t): dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len
 *   - Followed immediately by packed float32 weights.
 */

typedef struct {
    int32_t dim;
    int32_t hidden_dim;
    int32_t n_layers;
    int32_t n_heads;
    int32_t n_kv_heads;
    int32_t vocab_size;
    int32_t seq_len;
} llama_config_t;

typedef struct {
    const float *token_embedding_table;
    const float *rms_att_weight;
    const float *wq;
    const float *wk;
    const float *wv;
    const float *wo;
    const float *rms_ffn_weight;
    const float *w1;
    const float *w2;
    const float *w3;
    const float *rms_final_weight;
    const float *wcls;
} llama_weights_t;

typedef struct {
    float *x;
    float *xb;
    float *xb2;
    float *hb;
    float *hb2;
    float *q;
    float *k;
    float *v;
    float *att;
    float *logits;
    float *key_cache;
    float *value_cache;
} llama_state_t;

static inline void llama_matmul(float *xout, const float *x, const float *w, int n, int d) {
    for (int i = 0; i < d; i++) {
        float val = 0.0f;
        const float *row = w + (uint64_t)i * (uint64_t)n;
        for (int j = 0; j < n; j++) {
            val += row[j] * x[j];
        }
        xout[i] = val;
    }
}

static inline int llama_map_weights(const llama_config_t *p, const float *ptr, llama_weights_t *w) {
    int head_size = p->dim / p->n_heads;
    uint64_t n_layers = (uint64_t)p->n_layers;
    w->token_embedding_table = ptr;
    ptr += (uint64_t)p->vocab_size * (uint64_t)p->dim;
    w->rms_att_weight = ptr;
    ptr += n_layers * (uint64_t)p->dim;
    w->wq = ptr;
    ptr += n_layers * (uint64_t)p->dim * (uint64_t)(p->n_heads * head_size);
    w->wk = ptr;
    ptr += n_layers * (uint64_t)p->dim * (uint64_t)(p->n_kv_heads * head_size);
    w->wv = ptr;
    ptr += n_layers * (uint64_t)p->dim * (uint64_t)(p->n_kv_heads * head_size);
    w->wo = ptr;
    ptr += n_layers * (uint64_t)(p->n_heads * head_size) * (uint64_t)p->dim;
    w->rms_ffn_weight = ptr;
    ptr += n_layers * (uint64_t)p->dim;
    w->w1 = ptr;
    ptr += n_layers * (uint64_t)p->dim * (uint64_t)p->hidden_dim;
    w->w2 = ptr;
    ptr += n_layers * (uint64_t)p->hidden_dim * (uint64_t)p->dim;
    w->w3 = ptr;
    ptr += n_layers * (uint64_t)p->dim * (uint64_t)p->hidden_dim;
    w->rms_final_weight = ptr;
    ptr += (uint64_t)p->dim;
    /* Skip freq_cis_real + freq_cis_imag */
    ptr += (uint64_t)p->seq_len * (uint64_t)head_size;
    w->wcls = w->token_embedding_table; /* shared weights (stories15M.bin) */
    return 0;
}

static inline int llama_alloc_state(arena_t *a, const llama_config_t *p, llama_state_t *s) {
    int kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;
    s->x           = (float *)arena_alloc(a, (uint64_t)p->dim * 4ULL, 16);
    s->xb          = (float *)arena_alloc(a, (uint64_t)p->dim * 4ULL, 16);
    s->xb2         = (float *)arena_alloc(a, (uint64_t)p->dim * 4ULL, 16);
    s->hb          = (float *)arena_alloc(a, (uint64_t)p->hidden_dim * 4ULL, 16);
    s->hb2         = (float *)arena_alloc(a, (uint64_t)p->hidden_dim * 4ULL, 16);
    s->q           = (float *)arena_alloc(a, (uint64_t)p->dim * 4ULL, 16);
    s->k           = (float *)arena_alloc(a, (uint64_t)kv_dim * 4ULL, 16);
    s->v           = (float *)arena_alloc(a, (uint64_t)kv_dim * 4ULL, 16);
    s->att         = (float *)arena_alloc(a, (uint64_t)p->n_heads * (uint64_t)p->seq_len * 4ULL, 16);
    s->logits      = (float *)arena_alloc(a, (uint64_t)p->vocab_size * 4ULL, 16);
    s->key_cache   = (float *)arena_alloc(a, (uint64_t)p->n_layers * (uint64_t)p->seq_len * (uint64_t)kv_dim * 4ULL, 16);
    s->value_cache = (float *)arena_alloc(a, (uint64_t)p->n_layers * (uint64_t)p->seq_len * (uint64_t)kv_dim * 4ULL, 16);
    return (s->x && s->logits && s->key_cache && s->value_cache) ? 0 : -1;
}

#endif /* LLAMA2_H */
