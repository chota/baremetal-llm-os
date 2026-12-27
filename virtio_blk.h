#ifndef VIRTIO_BLK_H
#define VIRTIO_BLK_H

#include <stdint.h>

/*
 * Minimal QEMU virt virtio-mmio probe & polled 512-byte sector reader.
 * Supports VirtIO MMIO v1 (legacy) and v2 (modern) block devices (DeviceID == 2).
 */

#define VIRTIO_MMIO_BASE      0x0A000000ULL
#define VIRTIO_MMIO_STRIDE    0x200ULL
#define VIRTIO_MMIO_COUNT     32
#define VIRTIO_MAGIC          0x74726976u
#define VIRTIO_ID_BLOCK       2u

/* VirtIO-MMIO register offsets (32-bit words) */
#define VIO_REG_MAGIC         (0x000 / 4)
#define VIO_REG_VERSION       (0x004 / 4)
#define VIO_REG_DEVICE_ID     (0x008 / 4)
#define VIO_REG_DEV_FEATURES  (0x010 / 4)
#define VIO_REG_DRV_FEATURES  (0x020 / 4)
#define VIO_REG_GUEST_PGSZ    (0x028 / 4)
#define VIO_REG_QUEUE_SEL     (0x030 / 4)
#define VIO_REG_QUEUE_NUM_MAX (0x034 / 4)
#define VIO_REG_QUEUE_NUM     (0x038 / 4)
#define VIO_REG_QUEUE_ALIGN   (0x03C / 4)
#define VIO_REG_QUEUE_PFN     (0x040 / 4)
#define VIO_REG_QUEUE_READY   (0x044 / 4)
#define VIO_REG_QUEUE_NOTIFY  (0x050 / 4)
#define VIO_REG_STATUS        (0x070 / 4)
#define VIO_REG_QUEUE_DESC_L  (0x080 / 4)
#define VIO_REG_QUEUE_DESC_H  (0x084 / 4)
#define VIO_REG_QUEUE_AVAIL_L (0x090 / 4)
#define VIO_REG_QUEUE_AVAIL_H (0x094 / 4)
#define VIO_REG_QUEUE_USED_L  (0x0A0 / 4)
#define VIO_REG_QUEUE_USED_H  (0x0A4 / 4)

#define VIO_STATUS_ACK        1u
#define VIO_STATUS_DRIVER     2u
#define VIO_STATUS_DRIVER_OK  4u
#define VIO_STATUS_FEAT_OK    8u

#define VIO_DESC_F_NEXT       1u
#define VIO_DESC_F_WRITE      2u
#define VIO_BLK_T_IN          0u
#define VIO_Q_SIZE            8u

typedef struct {
    uint64_t addr;
    uint32_t len;
    uint16_t flags;
    uint16_t next;
} __attribute__((packed)) virtq_desc_t;

typedef struct {
    uint16_t flags;
    uint16_t idx;
    uint16_t ring[VIO_Q_SIZE];
} __attribute__((packed)) virtq_avail_t;

typedef struct {
    uint32_t id;
    uint32_t len;
} __attribute__((packed)) virtq_used_elem_t;

typedef struct {
    uint16_t          flags;
    uint16_t          idx;
    virtq_used_elem_t ring[VIO_Q_SIZE];
} __attribute__((packed)) virtq_used_t;

typedef struct {
    uint32_t type;
    uint32_t reserved;
    uint64_t sector;
} __attribute__((packed)) virtio_blk_req_t;

static volatile virtq_desc_t    g_vblk_desc[VIO_Q_SIZE] __attribute__((aligned(4096)));
static volatile virtq_avail_t   g_vblk_avail            __attribute__((aligned(4096)));
static volatile virtq_used_t    g_vblk_used             __attribute__((aligned(4096)));
static volatile virtio_blk_req_t g_vblk_req             __attribute__((aligned(16)));
static volatile uint8_t         g_vblk_status           __attribute__((aligned(16)));

static uint64_t g_vblk_base = 0;
static uint16_t g_vblk_last_used = 0;

static inline uint64_t virtio_find_blk(void) {
    for (uint32_t i = 0; i < VIRTIO_MMIO_COUNT; i++) {
        volatile uint32_t *base = (volatile uint32_t *)(VIRTIO_MMIO_BASE + (uint64_t)i * VIRTIO_MMIO_STRIDE);
        if (base[VIO_REG_MAGIC] == VIRTIO_MAGIC && base[VIO_REG_DEVICE_ID] == VIRTIO_ID_BLOCK) {
            return (uint64_t)base;
        }
    }
    return 0;
}

static inline int virtio_blk_init(uint64_t base_addr) {
    if (!base_addr) return -1;
    volatile uint32_t *r = (volatile uint32_t *)base_addr;
    uint32_t ver = r[VIO_REG_VERSION];
    r[VIO_REG_STATUS] = 0;
    r[VIO_REG_STATUS] = VIO_STATUS_ACK;
    r[VIO_REG_STATUS] |= VIO_STATUS_DRIVER;
    r[VIO_REG_DRV_FEATURES] = 0;
    if (ver >= 2) {
        r[VIO_REG_STATUS] |= VIO_STATUS_FEAT_OK;
        if (!(r[VIO_REG_STATUS] & VIO_STATUS_FEAT_OK)) return -2;
    }
    r[VIO_REG_QUEUE_SEL] = 0;
    if (r[VIO_REG_QUEUE_NUM_MAX] < VIO_Q_SIZE) return -3;
    r[VIO_REG_QUEUE_NUM] = VIO_Q_SIZE;
    if (ver >= 2) {
        r[VIO_REG_QUEUE_DESC_L]  = (uint32_t)(uint64_t)g_vblk_desc;
        r[VIO_REG_QUEUE_DESC_H]  = (uint32_t)((uint64_t)g_vblk_desc >> 32);
        r[VIO_REG_QUEUE_AVAIL_L] = (uint32_t)(uint64_t)&g_vblk_avail;
        r[VIO_REG_QUEUE_AVAIL_H] = (uint32_t)((uint64_t)&g_vblk_avail >> 32);
        r[VIO_REG_QUEUE_USED_L]  = (uint32_t)(uint64_t)&g_vblk_used;
        r[VIO_REG_QUEUE_USED_H]  = (uint32_t)((uint64_t)&g_vblk_used >> 32);
        r[VIO_REG_QUEUE_READY]   = 1;
    } else {
        r[VIO_REG_GUEST_PGSZ]  = 4096;
        r[VIO_REG_QUEUE_ALIGN] = 4096;
        r[VIO_REG_QUEUE_PFN]   = (uint32_t)((uint64_t)g_vblk_desc >> 12);
    }
    r[VIO_REG_STATUS] |= VIO_STATUS_DRIVER_OK;
    g_vblk_base = base_addr;
    g_vblk_last_used = g_vblk_used.idx;
    return 0;
}

static inline int virtio_blk_read_sector(uint64_t sector, uint8_t buf[512]) {
    if (!g_vblk_base) return -1;
    volatile uint32_t *r = (volatile uint32_t *)g_vblk_base;

    g_vblk_req.type     = VIO_BLK_T_IN;
    g_vblk_req.reserved = 0;
    g_vblk_req.sector   = sector;
    g_vblk_status       = 0xFF;

    g_vblk_desc[0].addr  = (uint64_t)&g_vblk_req;
    g_vblk_desc[0].len   = sizeof(g_vblk_req);
    g_vblk_desc[0].flags = VIO_DESC_F_NEXT;
    g_vblk_desc[0].next  = 1;

    g_vblk_desc[1].addr  = (uint64_t)buf;
    g_vblk_desc[1].len   = 512;
    g_vblk_desc[1].flags = VIO_DESC_F_NEXT | VIO_DESC_F_WRITE;
    g_vblk_desc[1].next  = 2;

    g_vblk_desc[2].addr  = (uint64_t)&g_vblk_status;
    g_vblk_desc[2].len   = 1;
    g_vblk_desc[2].flags = VIO_DESC_F_WRITE;
    g_vblk_desc[2].next  = 0;

    g_vblk_avail.ring[g_vblk_avail.idx % VIO_Q_SIZE] = 0;
    __asm__ volatile("dsb sy" ::: "memory");
    g_vblk_avail.idx++;
    __asm__ volatile("dsb sy" ::: "memory");
    r[VIO_REG_QUEUE_NOTIFY] = 0;

    for (uint32_t spins = 0; spins < 5000000u; spins++) {
        if (g_vblk_used.idx != g_vblk_last_used) {
            g_vblk_last_used = g_vblk_used.idx;
            return (g_vblk_status == 0) ? 0 : -2;
        }
    }
    return -3;
}

#endif /* VIRTIO_BLK_H */
