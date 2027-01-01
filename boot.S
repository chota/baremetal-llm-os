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
    // Minimal proof-of-life test: halt BEFORE touching x0, memory, or framebuffer.
    // Black screen (no reboot) = iBoot entered m1n1_entry at 0x800 cleanly.
    // Reboot loop = iBoot reset before executing instruction #1 at 0x800.
0:  wfe
    b       0b

    // Save boot_args_t pointer (x0) in callee-saved x19
    mov     x19, x0

    // Checkpoint 1 (GREEN band, row 0): entered m1n1_entry
    movz    w10, #0xFF00
    movk    w10, #0xFF00, lsl #16   // 0xFF00FF00 (green)
    mov     x11, #0
    bl      fb_band

    // Temporary proof-of-life halt: if screen stays green with no reboot,
    // iBoot successfully entered m1n1_entry at offset 0x800.
    dsb     sy
1:  wfe
    b       1b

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
    // Checkpoint 2 (BLUE band, row 64): stack + BSS ok
    movz    w10, #0x00FF
    movk    w10, #0xFF00, lsl #16   // 0xFF0000FF (blue)
    mov     x11, #64
    bl      fb_band

    // Checkpoint 3 (YELLOW band, row 128): jumping to kmain
    movz    w10, #0xFF00
    movk    w10, #0xFFFF, lsl #16   // 0xFFFFFF00 (yellow)
    mov     x11, #128
    bl      fb_band

    // Jump to kmain(boot_args_t *args)
    mov     x0, x19
    bl      kmain
    b       halt

/*
 * Stackless framebuffer band painter for Apple Silicon bring-up.
 * Inputs:
 *   x19 = boot_args_t * (physical address; ignored if 0)
 *   w10 = 32-bit ARGB color
 *   x11 = starting row
 * Clobbers: x12-x15
 */
fb_band:
    cbz     x19, 3f
    ldr     x12, [x19, #0x28]       // video.base
    cbz     x12, 3f
    ldr     x13, [x19, #0x38]       // video.stride
    cbz     x13, 3f
    madd    x12, x11, x13, x12      // fb + row * stride
    mov     x14, #48                // 48 rows tall
1:
    mov     x15, x12                // current row ptr
    mov     x11, #512               // 512 pixels wide
2:
    str     w10, [x15], #4
    subs    x11, x11, #1
    b.ne    2b
    add     x12, x12, x13
    subs    x14, x14, #1
    b.ne    1b
3:
    ret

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
    // Checkpoint 4 (RED band, row 192): EL1 fault taken
    movz    w10, #0x0000
    movk    w10, #0xFFFF, lsl #16   // 0xFFFF0000 (red)
    mov     x11, #192
    bl      fb_band

    mrs     x0, esr_el1
    mrs     x1, elr_el1
    bl      fault_handler
    b       halt
