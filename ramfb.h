#ifndef RAMFB_H
#define RAMFB_H

#include <stdint.h>
#include "hal.h"

/*
 * Minimal QEMU virt fw_cfg + ramfb initializer (MMIO directory scan + 1 DMA write).
 */

#define FW_CFG_BASE   0x09020000ULL
#define FW_CFG_DATA   ((volatile uint8_t *)(FW_CFG_BASE + 0x00))
#define FW_CFG_CTL    ((volatile uint16_t *)(FW_CFG_BASE + 0x08))
#define FW_CFG_DMA    ((volatile uint64_t *)(FW_CFG_BASE + 0x10))

#define FW_CFG_FILE_DIR  0x0019
#define FW_CFG_DMA_SEL   (1u << 3)
#define FW_CFG_DMA_WRITE (1u << 4)
#define DRM_FORMAT_XRGB8888 0x34325258u /* "XR24" */

typedef struct {
    uint32_t control;
    uint32_t length;
    uint64_t address;
} __attribute__((packed)) fw_cfg_dma_t;

typedef struct {
    uint64_t addr;
    uint32_t fourcc;
    uint32_t flags;
    uint32_t width;
    uint32_t height;
    uint32_t stride;
} __attribute__((packed)) ramfb_cfg_t;

static volatile fw_cfg_dma_t g_fw_dma_desc __attribute__((aligned(16)));

static inline uint16_t bswap16(uint16_t x) {
    return (uint16_t)((x << 8) | (x >> 8));
}

static inline uint32_t bswap32(uint32_t x) {
    return ((x & 0x000000FFu) << 24) |
           ((x & 0x0000FF00u) <<  8) |
           ((x & 0x00FF0000u) >>  8) |
           ((x & 0xFF000000u) >> 24);
}

static inline uint64_t bswap64(uint64_t x) {
    return ((uint64_t)bswap32((uint32_t)x) << 32) | bswap32((uint32_t)(x >> 32));
}

static inline int ramfb_streq(const char *a, const char *b) {
    while (*a && *b) {
        if (*a++ != *b++) return 0;
    }
    return *a == *b;
}

static inline void fw_cfg_select(uint16_t key) {
    *FW_CFG_CTL = bswap16(key);
    __asm__ volatile("dsb sy" ::: "memory");
}

static inline uint32_t fw_cfg_read_be32(void) {
    uint32_t v = 0;
    for (int i = 0; i < 4; i++) {
        v = (v << 8) | (uint32_t)(*FW_CFG_DATA);
    }
    return v;
}

static inline uint16_t fw_cfg_read_be16(void) {
    uint16_t v = (uint16_t)(*FW_CFG_DATA) << 8;
    v |= (uint16_t)(*FW_CFG_DATA);
    return v;
}

static inline int ramfb_init(boot_video_t *fb, uint64_t fb_addr, uint32_t w, uint32_t h) {
    fw_cfg_select(FW_CFG_FILE_DIR);
    uint32_t count = fw_cfg_read_be32();
    if (count == 0 || count > 256) {
        return -1;
    }

    uint16_t ramfb_sel = 0;
    for (uint32_t i = 0; i < count; i++) {
        (void)fw_cfg_read_be32();         /* size */
        uint16_t sel = fw_cfg_read_be16();/* select */
        (void)fw_cfg_read_be16();         /* reserved */
        char name[56];
        for (int j = 0; j < 56; j++) {
            name[j] = (char)(*FW_CFG_DATA);
        }
        name[55] = '\0';
        if (ramfb_streq(name, "etc/ramfb")) {
            ramfb_sel = sel;
            break;
        }
    }
    if (ramfb_sel == 0) {
        return -2;
    }

    uint32_t stride = w * 4u;
    ramfb_cfg_t cfg = {
        .addr   = bswap64(fb_addr),
        .fourcc = bswap32(DRM_FORMAT_XRGB8888),
        .flags  = 0,
        .width  = bswap32(w),
        .height = bswap32(h),
        .stride = bswap32(stride),
    };

    g_fw_dma_desc.control = bswap32(FW_CFG_DMA_WRITE | FW_CFG_DMA_SEL | ((uint32_t)ramfb_sel << 16));
    g_fw_dma_desc.length  = bswap32(sizeof(cfg));
    g_fw_dma_desc.address = bswap64((uint64_t)&cfg);
    __asm__ volatile("dsb sy\n\tisb" ::: "memory");
    *FW_CFG_DMA = bswap64((uint64_t)&g_fw_dma_desc);
    __asm__ volatile("dsb sy" ::: "memory");

    for (uint32_t spins = 0; spins < 100000u; spins++) {
        if ((bswap32(g_fw_dma_desc.control) & 1u) == 0) {
            break;
        }
    }

    if (fb) {
        fb->base    = fb_addr;
        fb->display = 0;
        fb->stride  = stride;
        fb->width   = w;
        fb->height  = h;
        fb->depth   = 32;
    }
    return 0;
}

#endif /* RAMFB_H */
