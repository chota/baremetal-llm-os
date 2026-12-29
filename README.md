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

### 4. Native USB Disk Staging Guide (M5 Mac)

- **Drive used:** **SanDisk Extreme PRO Dual Drive (256 GB, USB-C + USB-A)** — purchased **December 2026** *(add your purchase price here if desired)*.
- **Why macOS is installed onto the USB first:** On Apple Silicon, `kmutil configure-boot` refuses to bless an empty APFS volume (`error managing containers`). The USB needs a real macOS OS Container (`Preboot` / `Recovery` / `LocalPolicy`) first.

1. **Format the USB drive as APFS (GUID Partition Map):**
   ```bash
   diskutil list external physical                 # verify exact /dev/diskN!
   diskutil unmountDisk force /dev/diskN
   diskutil eraseDisk APFS "LLM-OS" GPT /dev/diskN
   ```
   Copy `kernel.bin` onto the new volume:
   ```bash
   cp kernel.bin /Volumes/LLM-OS/
   ```

2. **Download the macOS 27.3 (Golden Gate) full installer (~17 GB):**
   ```bash
   sudo softwareupdate --fetch-full-installer --full-installer-version 27.3
   ```
   > **Always use `sudo`!** Without `sudo`, `softwareupdate` downloads the entire **~17 GB** installer and then fails at the end with `PKInstallErrorDomain Code=100: "Authorization is required to install the packages."`, forcing you to re-download the entire thing again.

3. **Install macOS onto the SanDisk drive:**
   - Open `/Applications/Install macOS 27 Golden Gate.app`.
   - When selecting a destination disk, click **Show All Disks** so the external USB volume appears.
   - Select **`LLM-OS`** (SanDisk) and let the installer run *(projected ~54 minutes in our run)*.

4. **Bless `kernel.bin` in macOS Recovery:**
   - Shut down, hold the Power button → **Options** → **Terminal**.
   - Run:
     ```bash
     kmutil configure-boot -c /Volumes/LLM-OS/kernel.bin --raw --entry-point 2048 --lowest-virtual-address 0 -v /Volumes/LLM-OS
     ```
   - Confirm **Permissive Security** when prompted, reboot, hold Power, and select **`LLM-OS`**.

#### M5 Hardware Bring-Up Status (Dec 2026)
- **What worked:**
  - Installed macOS 27.3 Golden Gate onto the 256 GB SanDisk Extreme PRO Dual Drive (`LLM-OS`, `vuid: 44E3817E-80A7-43A3-8847-EA76F55002D9`).
  - Set `Security Mode: Permissive` (`smb0 && smb1: 1`) and confirmed `chrishota` is a Volume Owner (`diskutil apfs listUsers`).
  - Confirmed `m1n1_entry` sits at exact binary offset `0x800` (`2048`) via `nm kernel.elf`.
  - Workaround for `Could not open admin user list` in Recovery: run `diskutil apfs updatePreboot /Volumes/LLM-OS`, mount the USB's own `Preboot` slice (`diskutil list external` — shifts across reboots, e.g., `disk5s4`/`disk7s4`), copy `AdminUserRecoveryInfo.plist` from `/Volumes/Preboot/<vuid>/var/db/` to `/System/Volumes/iSCPreboot/<vuid>/var/db/`, and then run `kmutil configure-boot`. This succeeded once (`installing boot object... done.`, installing `coih: 0938CB4F...`).
  - **PR #1** (`fix/m1n1-pic-entry`, `f1640f1`): replaced absolute `0x40000000` `ldr =` addresses in `m1n1_entry` with PC-relative `adrp`/`add`, added a PC-relative `.bss` clear loop, and added stackless framebuffer color-band checkpoints + a temporary halt-after-Green proof-of-life test.
- **Current stumbling block:**
  - Booting the initial `kernel.bin` resulted in a **black screen + reboot loop**.
  - Re-running `kmutil configure-boot` (or `bputil -n -v <vuid>`) in `one true recoveryOS` now fails with `LocalAuthentication Code=-1 "User not found"` (`OS Pairing Status: Not Paired`), even after `updatePreboot` and copying `AllUsersInfo.plist` / `CryptoUserInfo.plist`.
  - **Next single-Mac step:** check **Recovery → Utilities → Startup Security Utility** for `LLM-OS` (or re-pair/re-install `LLM-OS` later) to clear the unpaired credential error, install PR #1 (`f1640f1`), and observe whether the Green framebuffer band holds on screen. Continue day-to-day development in QEMU (`make run` / `make run-fb`).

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
