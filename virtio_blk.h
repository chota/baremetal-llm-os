#ifndef VIRTIO_BLK_H
#define VIRTIO_BLK_H

#include <stdint.h>

/*
 * Minimal QEMU virt virtio-mmio probe (0x0A000000, stride 0x200).
 * Verifies the VirtIO magic ("virt" = 0x74726976) and finds the first block
 * device (DeviceID == 2) backing os-store.img.
 */

#define VIRTIO_MMIO_BASE   0x0A000000ULL
#define VIRTIO_MMIO_STRIDE 0x200ULL
#define VIRTIO_MMIO_COUNT  32
#define VIRTIO_MAGIC       0x74726976u
#define VIRTIO_ID_BLOCK    2u

static inline uint64_t virtio_find_blk(void) {
    for (uint32_t i = 0; i < VIRTIO_MMIO_COUNT; i++) {
        volatile uint32_t *base = (volatile uint32_t *)(VIRTIO_MMIO_BASE + (uint64_t)i * VIRTIO_MMIO_STRIDE);
        if (base[0] == VIRTIO_MAGIC && base[2] == VIRTIO_ID_BLOCK) {
            return (uint64_t)base;
        }
    }
    return 0;
}

#endif /* VIRTIO_BLK_H */
