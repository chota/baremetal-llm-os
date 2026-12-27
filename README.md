# `baremetal-llm-os`

A freestanding AArch64 bare-metal OS prototype inspired by `llm.asm` and `NightRun`, targeting **QEMU `virt`** first with a thin **`m1n1` / XNU `boot_args_t`** entry stub at exact offset `0x800` for future Apple Silicon (M5) bring-up.

## What Works Today (Verified in QEMU)
- **Boot & Safety:** `boot.S` enables FP/SIMD (NEON) at EL1, installs `VBAR_EL1` fault reporting (`[FAULT] ESR=... ELR=...`), wakes secondary cores via `PSCI_CPU_ON_64` (4-core SMP), and compiles with `-mstrict-align`.
- **Graphics:** `ramfb.h` configures an `800×600 XRGB8888` linear framebuffer via QEMU `fw_cfg` with a 5×7 bitmap font (`font.h`), dashboard UI, and live scrolling console.
- **Persistent Disk:** `virtio_blk.h` implements polled VirtIO-MMIO v1/v2 512-byte sector reads and writes. `save <text>` / `load` persist across cold QEMU reboots on `os-store.img` (`LLMOS001`).
- **Memory & Capabilities:** NightRun-style 16 MiB bump arena (`arena.h`) and Blood-inspired module capability registry (`caps.h`).
- **Neutrino-2 Integration:**
  - `neutrino.h` reads both `FEAG3M01` (131 MB draft, 90 tensors) and `FV51MAC1` (4.5 GB full target, 1,149 tensors).
  - `loadfull` streams all 242 sectors of the 123 KB `FV51MAC1` JSON header off disk in **5.9 ms**.
  - `centroids` reads Neutrino-2's real custom symmetric `nf4_centroids` (`±0.128..±2.732`) straight from RAM.
  - `layer0` streams `L00.Q.attn_in` off the 4.5 GB disk and runs `tf_forward_step()` (`RMSNorm + KV cache + Softmax + SwiGLU + Argmax`).
  - `tokenizer.h` mounts `vocab_ids` (`32,826`) and `tok_to_sub` (`200,058`) zero-copy with verified roundtrip lookup (`toktest`).

## Build & Run
Requirements: `clang`, `lld` (`ld.lld`), `llvm-objcopy`, `qemu-system-aarch64`.

```bash
make              # Build kernel.elf
make kernel.bin   # Export raw binary (60 KB, m1n1_entry @ offset 0x800)
make run          # Minimal headless QEMU boot
make run-model    # Headless + os-store.img + 131 MB draft @ 0x42000000
make run-fb       # 800x600 graphical window + serial console + draft model
make run-full     # 800x600 window + os-store.img + 4.5 GB model (virtio-blk)
```

*(Exit QEMU with `Ctrl-A` then `X`.)*

## Shell Commands
| Command | Purpose |
| --- | --- |
| `help` | List available commands |
| `hw` | Live hardware discovery (CPUs, `ramfb`, `virtio-blk`, `virtio-net` + MAC, arena, store, model) |
| `caps` | Blood-style module capability (`needs`) registry |
| `cores` | Wake secondary CPUs via `PSCI_CPU_ON_64` and report count |
| `save <text>` / `load` | Persist/recall text across reboots on `os-store.img` |
| `arena` | Show KV cache & scratch arena usage (`0x4B000000`, 16 MiB) |
| `model` / `tensors` / `peek` | Inspect mapped Neutrino-2 header, tensor list, and `nf4_centroids` offset |
| `centroids` | Print live symmetric `nf4_centroids` floats from RAM |
| `mount` / `toktest` | Zero-copy mount of `vocab_ids`/`tok_to_sub` + roundtrip check |
| `diskread` / `loadfull` | Read sector 0 (`FV51MAC1`) / stream all 1,149 tensors off disk |
| `layer0` / `benchlayers` / `forward` | Run `tf_forward_step()` over real Neutrino-2 NF4 bytes (`L00..L02` streamed in **2.4 ms**) |
| `nf4` / `ops` / `bench` / `gen` | Math self-tests, live NF4 benchmark, and softmax demo |
| `halt` | Put the CPU to sleep (`wfe`) |

Any unrecognized text falls through to `[os]` conversational replies pulling live hardware, model, and store state.
