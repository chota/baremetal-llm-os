#ifndef STORE_H
#define STORE_H

#include <stdint.h>

/*
 * Minimal persistent memory-mapped store header.
 * Backed by a dedicated RAM/disk region (e.g. appended m1n1 payload or QEMU
 * pflash/raw disk image) so the OS can persist state & grow organically.
 */

#define STORE_MAGIC   0x4C4C4D4F53303031ULL /* "LLMOS001" */
#define STORE_VERSION 1u

typedef struct {
    uint64_t magic;
    uint32_t version;
    uint32_t entry_count;
    uint64_t used_bytes;
    uint64_t total_bytes;
} store_header_t;

static inline int store_init(volatile store_header_t *hdr, uint64_t total_bytes) {
    if (!hdr || total_bytes < sizeof(store_header_t)) {
        return -1;
    }
    if (hdr->magic != STORE_MAGIC) {
        hdr->magic       = STORE_MAGIC;
        hdr->version     = STORE_VERSION;
        hdr->entry_count = 0;
        hdr->used_bytes  = sizeof(store_header_t);
        hdr->total_bytes = total_bytes;
        return 1; /* freshly formatted */
    }
    return 0; /* existing store mounted */
}

#endif /* STORE_H */
