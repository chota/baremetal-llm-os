CC      := clang
LD      := ld.lld
OBJCOPY := /opt/homebrew/opt/llvm/bin/llvm-objcopy
CFLAGS  := --target=aarch64-none-elf -ffreestanding -nostdlib -mstrict-align -fPIE -O2 -Wall -Wextra
MODEL   := /Users/cghota/.fermion/models/neutrino-2-draft-mac-v4.weights
FULL_MODEL := /Users/cghota/.fermion/models/neutrino-2-mac.weights
DISK    := os-store.img

all: kernel.elf

boot.o: boot.S
	$(CC) $(CFLAGS) -c $< -o $@

kernel.o: kernel.c
	$(CC) $(CFLAGS) -c $< -o $@

kernel.elf: boot.o kernel.o linker.ld
	$(LD) -T linker.ld boot.o kernel.o -o $@

kernel.bin: kernel.elf
	$(OBJCOPY) -O binary $< $@

disk:
	test -f $(DISK) || truncate -s 16M $(DISK)

run: kernel.elf
	qemu-system-aarch64 -machine virt -cpu cortex-a72 -m 256M -nographic -kernel kernel.elf

run-model: kernel.elf disk
	qemu-system-aarch64 -machine virt -cpu cortex-a72 -m 512M -nographic \
		-kernel kernel.elf \
		-drive file=$(DISK),format=raw,if=none,id=store0 \
		-device virtio-blk-device,drive=store0 \
		-device loader,file=$(MODEL),addr=0x42000000,force-raw=on

run-fb: kernel.elf disk
	qemu-system-aarch64 -machine virt -cpu cortex-a72 -m 512M \
		-device ramfb \
		-serial mon:stdio \
		-kernel kernel.elf \
		-drive file=$(DISK),format=raw,if=none,id=store0 \
		-device virtio-blk-device,drive=store0 \
		-device loader,file=$(MODEL),addr=0x42000000,force-raw=on

run-full: kernel.elf disk
	qemu-system-aarch64 -machine virt -cpu cortex-a72 -smp 4 -m 6G \
		-device ramfb \
		-serial mon:stdio \
		-kernel kernel.elf \
		-drive file=$(DISK),format=raw,if=none,id=store0 \
		-device virtio-blk-device,drive=store0 \
		-drive file=$(FULL_MODEL),format=raw,readonly=on,if=none,id=model0 \
		-device virtio-blk-device,drive=model0

clean:
	rm -f boot.o kernel.o kernel.elf
