#ifndef FB_H
#define FB_H

#include <stdint.h>
#include "hal.h"
#include "font.h"

/*
 * Minimal 32bpp linear framebuffer console.
 * Draws directly to boot_video_t.base so it works identically on m1n1 (M5)
 * and any QEMU linear framebuffer without GPU drivers.
 */

static inline void fb_put_pixel(const boot_video_t *fb, uint32_t x, uint32_t y, uint32_t argb) {
    if (!fb || !fb->base || x >= fb->width || y >= fb->height) {
        return;
    }
    uint32_t *row = (uint32_t *)(fb->base + (uint64_t)y * fb->stride);
    row[x] = argb;
}

static inline void fb_clear(const boot_video_t *fb, uint32_t argb) {
    if (!fb || !fb->base) {
        return;
    }
    for (uint32_t y = 0; y < fb->height; y++) {
        uint32_t *row = (uint32_t *)(fb->base + (uint64_t)y * fb->stride);
        for (uint32_t x = 0; x < fb->width; x++) {
            row[x] = argb;
        }
    }
}

static inline void fb_draw_rect(const boot_video_t *fb, uint32_t x0, uint32_t y0,
                                uint32_t w, uint32_t h, uint32_t argb) {
    if (!fb || !fb->base) {
        return;
    }
    for (uint32_t dy = 0; dy < h; dy++) {
        uint32_t y = y0 + dy;
        if (y >= fb->height) break;
        uint32_t *row = (uint32_t *)(fb->base + (uint64_t)y * fb->stride);
        for (uint32_t dx = 0; dx < w; dx++) {
            uint32_t x = x0 + dx;
            if (x >= fb->width) break;
            row[x] = argb;
        }
    }
}

static inline void fb_draw_char(const boot_video_t *fb, uint32_t x, uint32_t y,
                                char c, uint32_t scale, uint32_t argb) {
    const uint8_t *g = font_glyph(c);
    for (uint32_t col = 0; col < 5; col++) {
        uint8_t bits = g[col];
        for (uint32_t row = 0; row < 7; row++) {
            if (bits & (1u << row)) {
                fb_draw_rect(fb, x + col * scale, y + row * scale, scale, scale, argb);
            }
        }
    }
}

static inline void fb_draw_text(const boot_video_t *fb, uint32_t x, uint32_t y,
                                const char *s, uint32_t scale, uint32_t argb) {
    uint32_t cx = x;
    while (*s) {
        fb_draw_char(fb, cx, y, *s++, scale, argb);
        cx += 6u * scale;
    }
}

#endif /* FB_H */
