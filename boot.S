.section .text.boot
.global _start

_start:
    // Only run on primary core (MPIDR_EL1 affinity == 0)
    mrs     x0, mpidr_el1
    and     x0, x0, #0xFF
    cbnz    x0, halt

    // Enable FP/SIMD (NEON) at EL1 so compiler-emitted vector ops don't trap
    mrs     x0, cpacr_el1
    orr     x0, x0, #(3 << 20)
    msr     cpacr_el1, x0
    isb

    // Install minimal EL1 exception vector table
    ldr     x0, =exception_vectors
    msr     vbar_el1, x0
    isb

    // Set up stack pointer
    ldr     x0, =_stack_top
    mov     sp, x0

    // Clear BSS
    ldr     x0, =_bss_start
    ldr     x1, =_bss_end
clear_bss:
    cmp     x0, x1
    b.ge    enter_kernel
    str     xzr, [x0], #8
    b       clear_bss

enter_kernel:
    bl      kmain

halt:
    wfe
    b       halt

.global secondary_entry
secondary_entry:
    // Enable FP/SIMD (NEON) on secondary core too
    mrs     x1, cpacr_el1
    orr     x1, x1, #(3 << 20)
    msr     cpacr_el1, x1
    isb
    // Use context_id (x0) as this core's stack top
    mov     sp, x0
    bl      secondary_main
    b       halt

.balign 2048
exception_vectors:
    .rept 16
    b       fault_entry
    .space  124
    .endr

fault_entry:
    mrs     x0, esr_el1
    mrs     x1, elr_el1
    bl      fault_handler
    b       halt
