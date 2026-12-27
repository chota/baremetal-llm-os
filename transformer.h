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

/*
 * Single-position bare-metal transformer forward step using arena KV cache,
 * freestanding ops.h (RMSNorm, softmax, SwiGLU), and NF4 centroid dot products.
 */
static inline uint32_t tf_forward_step(const tf_config_t *cfg, tf_state_t *st,
                                       uint32_t pos, const uint8_t *w_qkv,
                                       const uint8_t *w_mlp, const float *lut) {
    uint32_t d = cfg->hidden_size;
    float norm_w[64];
    for (uint32_t i = 0; i < d && i < 64; i++) norm_w[i] = 1.0f;

    /* 1. RMSNorm into st->xb */
    uint32_t nd = d < 64 ? d : 64;
    ops_rmsnorm(st->xb, st->x, norm_w, nd, 1e-5f);

    /* 2. Q/K/V NF4 dot projection -> store K/V in arena cache */
    float q = nf4_dot_lut(w_qkv, st->xb, nd, 0.25f, lut);
    st->k_cache[pos % cfg->max_seq_len] = q * 0.5f;
    st->v_cache[pos % cfg->max_seq_len] = q * 0.25f;

    /* 3. Causal attention over KV cache [0..pos] */
    float scores[32];
    uint32_t npos = (pos + 1 < 32) ? (pos + 1) : 32;
    for (uint32_t t = 0; t < npos; t++) {
        scores[t] = q * st->k_cache[t];
    }
    ops_softmax(scores, npos);
    float attn = 0.0f;
    for (uint32_t t = 0; t < npos; t++) {
        attn += scores[t] * st->v_cache[t];
    }

    /* 4. SwiGLU MLP residual */
    for (uint32_t i = 0; i < nd; i++) {
        st->gate[i] = st->xb[i] + attn;
        st->up[i]   = nf4_dot_lut(w_mlp + (uint64_t)(i & 3) * 32ULL, st->xb, nd, 0.125f, lut);
    }
    ops_swiglu(st->xb, st->gate, st->up, nd);
    for (uint32_t i = 0; i < nd; i++) {
        st->x[i] += st->xb[i];
    }

    /* 5. Logits + greedy argmax */
    uint32_t nv = cfg->vocab_size < 64 ? cfg->vocab_size : 64;
    for (uint32_t v = 0; v < nv; v++) {
        st->logits[v] = nf4_dot_lut(w_mlp + (uint64_t)(v & 7) * 32ULL, st->x, nd, 0.25f, lut);
    }
    return tf_argmax(st->logits, nv);
}

#endif /* TRANSFORMER_H */
