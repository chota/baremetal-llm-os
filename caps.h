#ifndef CAPS_H
#define CAPS_H

#include <stdint.h>

/*
 * Blood-inspired hardware capability/effect registry.
 * Each bare-metal module declares the exact hardware effects it touches
 * so an organically growing OS stays auditable and sandbox-ready.
 */

#define CAP_UART       (1u << 0)
#define CAP_FB         (1u << 1)
#define CAP_STORE      (1u << 2)
#define CAP_ARENA      (1u << 3)
#define CAP_SMP        (1u << 4)
#define CAP_MODEL_RAM  (1u << 5)
#define CAP_VIRTIO_BLK (1u << 6)

typedef struct {
    const char *module;
    uint32_t    needs;
} cap_entry_t;

static const cap_entry_t KERNEL_CAPS[] = {
    { "console",   CAP_UART | CAP_FB },
    { "store",     CAP_STORE | CAP_VIRTIO_BLK },
    { "arena",     CAP_ARENA },
    { "smp",       CAP_SMP },
    { "neutrino",  CAP_MODEL_RAM | CAP_ARENA },
    { "ops/nf4",   CAP_ARENA },
};

#define KERNEL_CAPS_COUNT (sizeof(KERNEL_CAPS) / sizeof(KERNEL_CAPS[0]))

#endif /* CAPS_H */
