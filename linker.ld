ENTRY(_start)

SECTIONS
{
    /* QEMU virt machine RAM starts at 0x40000000 */
    . = 0x40000000;

    .text : {
        *(.text.boot)
        *(.text .text.*)
    }

    .rodata : {
        *(.rodata .rodata.*)
    }

    .data : {
        *(.data .data.*)
    }

    . = ALIGN(8);
    _bss_start = .;
    .bss : {
        *(.bss .bss.*)
        *(COMMON)
    }
    . = ALIGN(8);
    _bss_end = .;

    . = ALIGN(16);
    . += 0x10000; /* 64 KiB stack */
    _stack_top = .;
}
