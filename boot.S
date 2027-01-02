.section .text.boot
.global _start

/*
 * 64-byte Linux ARM64 Image header (offset 0x00..0x3F) so m1n1/src/payload.c
 * detects the payload via magic "ARM\x64" at offset 0x38 and jumps to m1n1_entry.
 */
_image_header:
    b       m1n1_entry              // 0x00: code0 (jump to m1n1_entry)
    .long   0                       // 0x04: code1
    .quad   0                       // 0x08: text_offset
    .quad   _stack_top - _image_header // 0x10: image_size (includes BSS + stack)
    .quad   0                       // 0x18: flags
    .quad   0                       // 0x20: res2
    .quad   0                       // 0x28: res3
    .quad   0                       // 0x30: res4
    .ascii  "ARM\x64"               // 0x38: magic
    .long   0                       // 0x3C: res5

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
    mov     x0, xzr         // x0 = 0 on QEMU virt (no XNU boot_args)
    bl      kmain

halt:
    wfe
    b       halt

/*
 * m1n1 / XNU chainload entry point at exact binary offset 0x800.
 * Contract: MMU disabled, x0 = physical address of boot_args_t.
 */
.balign 0x800
.global m1n1_entry
m1n1_entry:
    // Save boot_args_t pointer (x0) in callee-saved x19
    mov     x19, x0

    // Enable FP/SIMD (NEON) at EL1
    mrs     x1, cpacr_el1
    orr     x1, x1, #(3 << 20)
    msr     cpacr_el1, x1
    isb

    // Install EL1 exception vector table (PC-relative for Apple Silicon DRAM)
    adrp    x1, exception_vectors
    add     x1, x1, :lo12:exception_vectors
    msr     vbar_el1, x1
    isb

    // Set up stack pointer (PC-relative)
    adrp    x1, _stack_top
    add     x1, x1, :lo12:_stack_top
    mov     sp, x1

    // Clear BSS (PC-relative)
    adrp    x1, _bss_start
    add     x1, x1, :lo12:_bss_start
    adrp    x2, _bss_end
    add     x2, x2, :lo12:_bss_end
m1n1_clear_bss:
    cmp     x1, x2
    b.ge    m1n1_enter_kernel
    str     xzr, [x1], #8
    b       m1n1_clear_bss

m1n1_enter_kernel:
    // Jump to kmain_m1n1(x0) - never falls through to QEMU virt MMIO even if x0 == 0
    mov     x0, x19
    bl      kmain_m1n1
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
