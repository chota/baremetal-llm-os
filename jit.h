#ifndef JIT_H
#define JIT_H

#include <stdint.h>

/*
 * Minimal bare-metal AArch64 self-modifying / runtime machine-code emitter.
 * Writes raw AArch64 opcodes into an executable RAM buffer, flushes D-cache to
 * PoU, invalidates I-cache, and executes the newly generated function directly.
 */

typedef int64_t (*jit_fn0_t)(void);
typedef int64_t (*jit_fn2_t)(int64_t, int64_t);

static uint32_t g_jit_buf[64] __attribute__((aligned(4096)));

static inline void jit_sync_icache(void *addr, uint32_t bytes) {
    uint64_t start = (uint64_t)addr;
    uint64_t end   = start + bytes;
    for (uint64_t p = start & ~63ULL; p < end; p += 64ULL) {
        __asm__ volatile("dc cvau, %0" :: "r"(p) : "memory");
    }
    __asm__ volatile("dsb ish" ::: "memory");
    __asm__ volatile("ic iallu" ::: "memory");
    __asm__ volatile("dsb ish\n\tisb" ::: "memory");
}

/* Emit: movz x0, #imm16 ; ret */
static inline jit_fn0_t jit_emit_const(uint16_t imm16) {
    g_jit_buf[0] = 0xD2800000u | ((uint32_t)imm16 << 5); /* movz x0, #imm16 */
    g_jit_buf[1] = 0xD65F03C0u;                          /* ret */
    jit_sync_icache(g_jit_buf, 8);
    return (jit_fn0_t)(void *)g_jit_buf;
}

/* Emit: add x0, x0, x1 ; ret */
static inline jit_fn2_t jit_emit_add(void) {
    g_jit_buf[0] = 0x8B010000u; /* add x0, x0, x1 */
    g_jit_buf[1] = 0xD65F03C0u; /* ret */
    jit_sync_icache(g_jit_buf, 8);
    return (jit_fn2_t)(void *)g_jit_buf;
}

#endif /* JIT_H */
