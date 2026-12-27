#ifndef PSCI_H
#define PSCI_H

#include <stdint.h>

/*
 * Minimal AArch64 PSCI helper (QEMU virt uses HVC conduit).
 * Used to wake secondary CPU cores for parallel matmuls (NightRun-style SMP).
 */

#define PSCI_CPU_ON_64 0xC4000003ULL

static inline int64_t psci_cpu_on(uint64_t target_mpidr, uint64_t entry_addr, uint64_t context_id) {
    register uint64_t x0 __asm__("x0") = PSCI_CPU_ON_64;
    register uint64_t x1 __asm__("x1") = target_mpidr;
    register uint64_t x2 __asm__("x2") = entry_addr;
    register uint64_t x3 __asm__("x3") = context_id;
    __asm__ volatile("hvc #0"
                     : "+r"(x0)
                     : "r"(x1), "r"(x2), "r"(x3)
                     : "memory");
    return (int64_t)x0;
}

static inline uint64_t read_mpidr(void) {
    uint64_t v;
    __asm__ volatile("mrs %0, mpidr_el1" : "=r"(v));
    return v & 0xFFULL;
}

#endif /* PSCI_H */
