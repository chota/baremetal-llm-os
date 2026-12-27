#ifndef HAL_H
#define HAL_H

#include <stdint.h>

/*
 * Thin Hardware Abstraction Layer (HAL) matching m1n1 / XNU boot_args contract:
 *   - Entry offset: 0x800 (m1n1) or _start (QEMU virt)
 *   - CPU state:    MMU off (physical addressing)
 *   - Register x0:  physical address of boot_args_t
 */

typedef struct {
    uint64_t base;       /* Linear framebuffer physical address */
    uint64_t display;    /* Display mode / flags */
    uint64_t stride;     /* Bytes per scanline */
    uint64_t width;      /* Width in pixels */
    uint64_t height;     /* Height in pixels */
    uint64_t depth;      /* Bits per pixel (typically 32) */
} boot_video_t;

typedef struct {
    uint16_t     revision;
    uint16_t     version;
    uint64_t     virt_base;
    uint64_t     phys_base;
    uint64_t     mem_size;
    uint64_t     top_of_kernel_data;
    boot_video_t video;
    uint32_t     machine_type;
    uint64_t     device_tree_ptr;   /* Physical address of Apple Device Tree (ADT) */
    uint32_t     device_tree_len;
    char         cmdline[608];
} boot_args_t;

/* Active platform descriptor populated at boot (QEMU stub or real m1n1 x0). */
typedef struct {
    boot_video_t fb;
    uint64_t     ram_base;
    uint64_t     ram_size;
    uint64_t     adt_ptr;
    uint64_t     uart_base;
    uint64_t     store_base;
    uint64_t     store_size;
    int          is_m1n1;
} hal_info_t;

#endif /* HAL_H */
