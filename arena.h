#ifndef ARENA_H
#define ARENA_H

#include <stdint.h>

/*
 * NightRun-style zero-fragmentation bump arena for KV cache & scratch buffers.
 * Pre-allocated at boot in physical RAM; no malloc/free.
 */

typedef struct {
    uint64_t base;
    uint64_t size;
    uint64_t used;
} arena_t;

static inline void arena_init(arena_t *a, uint64_t base, uint64_t size) {
    a->base = base;
    a->size = size;
    a->used = 0;
}

static inline void *arena_alloc(arena_t *a, uint64_t bytes, uint64_t align) {
    if (align == 0) align = 16;
    uint64_t off = (a->used + (align - 1)) & ~(align - 1);
    if (off + bytes > a->size) {
        return (void *)0;
    }
    void *ptr = (void *)(a->base + off);
    a->used = off + bytes;
    return ptr;
}

static inline void arena_reset(arena_t *a) {
    a->used = 0;
}

#endif /* ARENA_H */
