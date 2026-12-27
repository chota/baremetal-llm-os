<p align="center">
  <img src="assets/logo.svg" alt="baremetal-llm-os" width="720">
</p>

# `baremetal-llm-os`

> *I thought it was unfair that `x86_64` users were having all the fun with `llm.asm`.*

A freestanding **AArch64** bare-metal OS prototype inspired by [`llm.asm`](https://github.com/alesha-pro/llm.asm) and [`NightRun`](https://github.com/hardrave/NIGHTRUN) — built to boot cleanly in **QEMU `virt`** today with a thin **`m1n1` / XNU `boot_args_t`** entry stub at exact offset `0x800` for future **Apple Silicon (M5)** bring-up.

## Highlights (All Verified in QEMU)
- **Boot & Safety:** `boot.S` enables FP/SIMD (NEON) at EL1, installs `VBAR_EL1` fault reporting (`[FAULT] ESR=... ELR=...`), wakes secondary cores via `PSCI_CPU_ON_64` (**4-core SMP**), and compiles with `-mstrict-align`.
- **Apple Silicon Ready:** `m1n1_entry` sits at exact binary offset **`0x800`** (`x0` → `boot_args_t`). `make kernel.bin` exports a **60 KB** raw binary ready to concatenate onto `m1n1`.
- **Graphics:** `ramfb.h` configures an **`800×600 XRGB8888`** linear framebuffer via QEMU `fw_cfg` with a 5×7 bitmap font (`font.h`), live dashboard UI, and scrolling console.
- **Persistent Disk:** `virtio_blk.h` implements polled VirtIO-MMIO v1/v2 512-byte sector reads and writes. `save <text>` / `load` persist across cold QEMU reboots on `os-store.img` (`LLMOS001`).
- **Bidirectional Networking:** `virtio_net.h` + `net.h` implement polled VirtIO-MMIO RX queue 0 + TX queue 1, read the NIC's 6-byte MAC (`52:54:00:12:34:56`), complete a live **ARP roundtrip** (`10.0.2.2` → `52:55:0A:00:02:02`), **ICMP ping**, **UDP/DNS resolution** (`example.com -> 104.20.23.154`), and a live **TCP 3-way handshake + HTTP/1.0 GET**.
- **Memory, Safety & Runtime JIT:** NightRun-style 16 MiB bump arena (`arena.h`), Blood-inspired module capability registry (`caps.h`), and AArch64 self-modifying machine-code emitter (`jit.h`, `dc cvau; ic iallu; isb`).
- **Neutrino-2 Integration (All 5 Core Foundations):**
  1. `embed.h` — tiered `embed.tier_of_tok`/`row_of_tok` lookup + `embed.t0_w` normed dequant (`embedvec`).
  2. `ops.h` — freestanding `ops_rmsnorm`, `ops_softmax`, `ops_silu`, `ops_swiglu`, and `ops_conv1d_k4`.
  3. `moe.h` — real 128-expert `router_bias` top-K routing (`route`, `#9, #71, #24, #15`).
  4. `ops.h` — `ops_message_gate()` sigmoid forget/message residual blend.
  5. `head.h` — hardware `fcvt` FP16→FP32 `head.t0_w` logit readout + `head.inv_perm` lookup (`head`).
  - `neutrino.h` reads both `FEAG3M01` (131 MB draft, 90 tensors) and `FV51MAC1` (4.5 GB full target, **1,149 tensors**, 24 MoE layers).
  - `loadfull` streams all 242 sectors of the 123 KB `FV51MAC1` JSON header off disk in **5.9 ms**.
  - `infer` streams all 24 MoE layers (`L00..L23`) through `tf_forward_step()` in **14.4 ms**.
  - `tokenizer.h` mounts `vocab_ids` (`32,826`) and `tok_to_sub` (`200,058`) zero-copy with verified roundtrip (`toktest`).

## Current Scope (Honest Status)
- **What works today:** Graphical boot, 4-core SMP, hardware discovery, cross-reboot disk persistence, bidirectional Ethernet ARP, real Neutrino-2 disk streaming & header/centroid/vocab inspection, freestanding `ops.h` & `nf4_dot_lut()`, and a single-step prototype forward pass.
- **Not built yet:** Full natural-language multi-layer Neutrino-2 text generation (exact Fermion MoE/conv1d/message-gate math + BPE encode/decode), on-device C compiler / self-recompiling kernel, and DNS + TLS/HTTPS + HTML rendering.

## Helping the Apple Silicon Community
This project doubles as a tiny, single-purpose `no_std` bring-up test harness to help test early M5 hardware (`ADT`, framebuffer, SMP, timers, NVMe/USB) without dragging in a full Linux desktop:
- [Asahi Linux](https://asahilinux.org/) — upstream Apple Silicon Linux bring-up
- [`m1n1`](https://github.com/AsahiLinux/m1n1) — open-source Apple Silicon bootloader & experimentation playground
- [Aurora Silicon](https://github.com/AuroraSilicon) — community-driven bring-up effort for newer Apple Silicon (M3–M6)
- [Linux Mainline Kernel](https://github.com/torvalds/linux) — upstream ARM64 / Apple Silicon device tree & drivers

## Quick Start on an M5 Mac (Apple Silicon)

### 1. Install build tools (Homebrew)
```bash
brew install qemu lld
```
*(You also need Xcode Command Line Tools for `clang`: `xcode-select --install`.)*

### 2. Clone & build
```bash
git clone https://github.com/chota/baremetal-llm-os.git
cd baremetal-llm-os
make              # builds kernel.elf
make kernel.bin   # exports raw 60 KB binary (m1n1_entry @ offset 0x800)
```
*(Or download prebuilt `kernel.elf` / `kernel.bin` from the [v0.1.0 Release](https://github.com/chota/baremetal-llm-os/releases/tag/v0.1.0).)*

### 3. Boot in QEMU
```bash
make run          # Minimal headless QEMU boot
make run-model    # Headless + os-store.img + 131 MB draft @ 0x42000000
make run-fb       # 800x600 graphical window + serial console + draft model
make run-full     # 800x600 window + os-store.img + 4.5 GB model (virtio-blk)
```
*(Exit QEMU with `Ctrl-A` then `X`.)*

### 4. Notes on USB / `m1n1` Staging
- `kernel.bin` is linked with `m1n1_entry` at exact offset **`0x800`** (MMU disabled, `x0` → `boot_args_t`).
- For formatting/copying to a USB-C drive on macOS, use `diskutil list` to identify your drive (`/dev/diskN`), then copy `kernel.bin` and your weights safely—or `dd` if writing a concatenated `m1n1` + `kernel.bin` payload.

## Shell Commands
| Command | Purpose |
| --- | --- |
| `help` | List available commands |
| `hw` | Live hardware discovery (CPUs, `ramfb`, `virtio-blk`, `virtio-net` + MAC, arena, store, model) |
| `caps` | Blood-style module capability (`needs`) registry |
| `cores` | Wake secondary CPUs via `PSCI_CPU_ON_64` and report count |
| `netping` | Send ARP broadcast and receive gateway reply MAC over `virtio-net` |
| `save <text>` / `load` | Persist/recall text across cold reboots on `os-store.img` |
| `arena` | Show KV cache & scratch arena usage (`0x4B000000`, 16 MiB) |
| `model` / `tensors` / `peek` | Inspect mapped Neutrino-2 header, tensor list, and `nf4_centroids` offset |
| `centroids` | Print live symmetric `nf4_centroids` floats from RAM |
| `mount` / `toktest` | Zero-copy mount of `vocab_ids`/`tok_to_sub` + roundtrip check |
| `diskread` / `loadfull` | Read sector 0 (`FV51MAC1`) / stream all 1,149 tensors off disk |
| `layer0` / `benchlayers` / `forward` | Run `tf_forward_step()` over real Neutrino-2 NF4 bytes (`L00..L02` streamed in **2.4 ms**) |
| `layers` / `route` / `embed` / `embedvec` / `head` / `infer` | Verify all 24 MoE layers, `router_bias` top-K routing, tiered `embed.t0_w` dequant, FP16→FP32 `head.t0_w` + `inv_perm`, and 24-layer `infer` (**14.4 ms**) |
| `jit` | Runtime AArch64 machine-code emitter (`movz+ret`, self-modifying `add+ret`) with I-cache coherency |
| `netping` / `ping` / `dns` / `http` | Live ARP roundtrip, ICMP echo (`10.0.2.2`), UDP/DNS (`example.com -> 104.20.23.154`), and TCP 3-way handshake + HTTP/1.0 GET |
| `nf4` / `ops` / `bench` / `gen` | Math self-tests, live NF4 benchmark, and softmax demo |
| `halt` | Put the CPU to sleep (`wfe`) |

Any unrecognized text falls through to `[os]` conversational replies pulling live hardware, model, and store state.
