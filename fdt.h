#ifndef FDT_H
#define FDT_H

#include <stdint.h>

/*
 * Minimal Flattened Device Tree (DTB) header verifier for hardware self-discovery
 * on QEMU virt (magic = 0xD00DFEED big-endian).
 */

#define FDT_MAGIC 0xD00DFEEDu

static inline uint32_t fdt_be32(uint32_t x) {
    return ((x & 0x000000FFu) << 24) |
           ((x & 0x0000FF00u) <<  8) |
           ((x & 0x00FF0000u) >>  8) |
           ((x & 0xFF000000u) >> 24);
}

static inline int fdt_valid(uint64_t dtb_addr, uint32_t *out_totalsize) {
    if (!dtb_addr) return 0;
    const uint32_t *hdr = (const uint32_t *)dtb_addr;
    if (fdt_be32(hdr[0]) != FDT_MAGIC) return 0;
    if (out_totalsize) *out_totalsize = fdt_be32(hdr[1]);
    return 1;
}

#endif /* FDT_H */
