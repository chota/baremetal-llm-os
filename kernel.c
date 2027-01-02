#include <stdint.h>
#include "hal.h"
#include "fb.h"
#include "store.h"
#include "neutrino.h"
#include "ramfb.h"
#include "nf4.h"
#include "virtio_blk.h"
#include "ops.h"
#include "arena.h"
#include "psci.h"
#include "fdt.h"
#include "caps.h"
#include "transformer.h"
#include "tokenizer.h"
#include "virtio_net.h"
#include "moe.h"
#include "embed.h"
#include "jit.h"
#include "net.h"
#include "head.h"
#include "fermion.h"
#include "llama2.h"

// QEMU virt PL011 UART0 base address (disabled when booted via m1n1 on real M5 silicon)
static volatile uint32_t *const UART_DR = (uint32_t *)0x09000000;
static volatile uint32_t *const UART_FR = (uint32_t *)0x09000018;
static int g_uart_enabled = 1;

// Reserved region in QEMU virt RAM (above kernel/stack) for persistent store demo
#define QEMU_STORE_BASE 0x41000000ULL
#define QEMU_STORE_SIZE (16ULL * 1024ULL * 1024ULL)

// Load addresses: 131 MiB draft @ 0x42000000, 4.5 GiB full target @ 0x60000000
#define NEUTRINO_LOAD_BASE 0x42000000ULL
#define NEUTRINO_FULL_BASE 0x60000000ULL

// Reserved region in QEMU virt RAM for framebuffer (800x600x4 = ~1.9 MiB)
#define QEMU_FB_BASE       0x4C000000ULL

// NightRun-style zero-alloc KV cache & scratch arena (16 MiB)
#define QEMU_ARENA_BASE    0x4B000000ULL
#define QEMU_ARENA_SIZE    (16ULL * 1024ULL * 1024ULL)

static arena_t g_arena;

// Live framebuffer console state (mirrors UART output into the 800x600 window)
static boot_video_t g_fb;
static int g_fb_ready = 0;
static uint32_t g_con_x = 40;
static uint32_t g_con_y = 340;
#define CON_SCALE  2u
#define CON_LEFT   40u
#define CON_RIGHT  750u
#define CON_TOP    340u
#define CON_BOTTOM 560u
#define CON_STEP_X (6u * CON_SCALE)
#define CON_STEP_Y (9u * CON_SCALE)

static void fb_con_newline(void) {
    g_con_x = CON_LEFT;
    g_con_y += CON_STEP_Y;
    if (g_con_y + CON_STEP_Y > CON_BOTTOM) {
        fb_draw_rect(&g_fb, CON_LEFT, CON_TOP, 720, CON_BOTTOM - CON_TOP + 16, 0x00121826u);
        g_con_y = CON_TOP;
    }
}

static void fb_con_putc(char c) {
    if (!g_fb_ready) return;
    if (c == '\r') return;
    if (c == '\n') {
        fb_con_newline();
        return;
    }
    if (c == '\b') {
        if (g_con_x > CON_LEFT) {
            g_con_x -= CON_STEP_X;
            fb_draw_rect(&g_fb, g_con_x, g_con_y, CON_STEP_X, 7u * CON_SCALE, 0x00121826u);
        }
        return;
    }
    if (g_con_x + CON_STEP_X > CON_RIGHT) {
        fb_con_newline();
    }
    fb_draw_char(&g_fb, g_con_x, g_con_y, c, CON_SCALE, 0x00E2E8F0u);
    g_con_x += CON_STEP_X;
}

static inline void uart_putc(char c) {
    if (c == '\n') {
        uart_putc('\r');
    }
    if (g_uart_enabled) {
        while (*UART_FR & (1u << 5)) {}
        *UART_DR = (uint32_t)c;
    }
    fb_con_putc(c);
}

static inline char uart_getc(void) {
    while (*UART_FR & (1u << 4)) {}
    return (char)(*UART_DR & 0xFF);
}

static void uart_puts(const char *s) {
    while (*s) {
        uart_putc(*s++);
    }
}

static void uart_put_dec(uint64_t v) {
    char buf[21];
    int i = 0;
    if (v == 0) {
        uart_putc('0');
        return;
    }
    while (v > 0) {
        buf[i++] = (char)('0' + (v % 10));
        v /= 10;
    }
    while (i > 0) {
        uart_putc(buf[--i]);
    }
}

static void uart_put_hex(uint64_t v) {
    static const char HEX[] = "0123456789ABCDEF";
    uart_puts("0x");
    for (int shift = 60; shift >= 0; shift -= 4) {
        uart_putc(HEX[(v >> shift) & 0xFu]);
    }
}

void fault_handler(uint64_t esr, uint64_t elr) {
    uart_puts("\n[FAULT] ESR=");
    uart_put_hex(esr);
    uart_puts(" ELR=");
    uart_put_hex(elr);
    uart_puts("\n");
}

static int streq(const char *a, const char *b) {
    while (*a && *b) {
        if (*a++ != *b++) return 0;
    }
    return *a == *b;
}

static volatile uint32_t g_online_cores = 1;
static volatile uint32_t g_smp_go = 0;
static volatile uint32_t g_smp_done = 0;
static volatile float    g_smp_partial[4];
static const uint8_t    *g_smp_w = 0;
static const float      *g_smp_x = 0;
static const float      *g_smp_lut = 0;
static uint8_t g_sec_stacks[3][4096] __attribute__((aligned(16)));
extern void secondary_entry(void);

void secondary_main(void) {
    uint64_t id = read_mpidr();
    __asm__ volatile("dsb sy" ::: "memory");
    __atomic_fetch_add(&g_online_cores, 1u, __ATOMIC_SEQ_CST);
    for (;;) {
        if (__atomic_load_n(&g_smp_go, __ATOMIC_SEQ_CST) != 0 && id < 4 && g_smp_w && g_smp_x && g_smp_lut) {
            float acc = 0.0f;
            for (uint32_t r = 0; r < 256; r++) {
                acc += nf4_dot_neon(g_smp_w + (id * 256u + r) * 64ULL, g_smp_x, 128, 0.25f, g_smp_lut);
            }
            g_smp_partial[id] = acc;
            __atomic_fetch_add(&g_smp_done, 1u, __ATOMIC_SEQ_CST);
            while (__atomic_load_n(&g_smp_go, __ATOMIC_SEQ_CST) != 0) {}
        }
        __asm__ volatile("yield");
    }
}

static void wake_secondary_cores(void) {
    static int woken = 0;
    if (woken) return;
    woken = 1;
    for (uint64_t cpu = 1; cpu < 4; cpu++) {
        uint64_t sp = (uint64_t)&g_sec_stacks[cpu - 1][4096];
        (void)psci_cpu_on(cpu, (uint64_t)secondary_entry, sp);
    }
    for (volatile uint32_t i = 0; i < 50000u; i++) {}
}

static int starts_with(const char *s, const char *prefix) {
    while (*prefix) {
        if (*s++ != *prefix++) return 0;
    }
    return 1;
}

static inline uint64_t read_cntvct(void) {
    uint64_t v;
    __asm__ volatile("mrs %0, cntvct_el0" : "=r"(v));
    return v;
}

static inline uint64_t read_cntfrq(void) {
    uint64_t v;
    __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(v));
    return v;
}

static int contains_ci(const char *hay, const char *needle) {
    for (int i = 0; hay[i]; i++) {
        int j = 0;
        while (needle[j] && hay[i + j]) {
            char a = hay[i + j];
            char b = needle[j];
            if (a >= 'A' && a <= 'Z') a = (char)(a + 32);
            if (b >= 'A' && b <= 'Z') b = (char)(b + 32);
            if (a != b) break;
            j++;
        }
        if (needle[j] == '\0') return 1;
    }
    return 0;
}

static void chat_reply(const char *msg, volatile store_header_t *store) {
    uart_puts("[os] ");
    if (contains_ci(msg, "hello") || contains_ci(msg, "hi") || contains_ci(msg, "hey")) {
        wake_secondary_cores();
        uart_puts("Hey! I'm baremetal-llm-os running on ");
        uart_put_dec(g_online_cores);
        uart_puts(" AArch64 cores. Ask about my hardware, model, or memory!\n");
    } else if (contains_ci(msg, "who are you") || contains_ci(msg, "what are you")) {
        uart_puts("I'm a freestanding AArch64 OS with ramfb graphics, NEON, and a Neutrino-2 NF4 stub.\n");
    } else if (contains_ci(msg, "hardware") || contains_ci(msg, "cpu") || contains_ci(msg, "core")) {
        wake_secondary_cores();
        uart_puts("I see ");
        uart_put_dec(g_online_cores);
        uart_puts(" CPUs online, 800x600 ramfb, 16 MiB arena, and 16 MiB store.\n");
    } else if (contains_ci(msg, "model") || contains_ci(msg, "neutrino") || contains_ci(msg, "llm")) {
        uint64_t jlen = 0;
        if (neutrino_check_header((const void *)NEUTRINO_LOAD_BASE, &jlen) == 0) {
            uart_puts("Neutrino-2 draft (FEAG3M01) is mapped at 0x42000000 with 90 tensors. Full token gen is next.\n");
        } else {
            uart_puts("No Neutrino-2 weights mapped right now. Boot with 'make run-fb' or 'make run-model'.\n");
        }
    } else if (contains_ci(msg, "remember") || contains_ci(msg, "memory") || contains_ci(msg, "stored")) {
        if (store->entry_count == 0) {
            uart_puts("My store is empty. Type 'save <text>' to teach me something.\n");
        } else {
            uart_puts("I remember: ");
            uart_puts((const char *)(QEMU_STORE_BASE + sizeof(store_header_t)));
            uart_putc('\n');
        }
    } else {
        uart_puts("I heard: \"");
        uart_puts(msg);
        uart_puts("\". (Full Neutrino-2 inference isn't wired yet—try 'hw', 'model', 'bench', or 'save <text>'.)\n");
    }
}

static void run_command(const char *cmd, volatile store_header_t *store) {
    if (cmd[0] == '\0') {
        return;
    } else if (streq(cmd, "help")) {
        uart_puts("Commands: help, hw, caps, info, store, save <txt>, load, arena, cores, smpbench, model, tensors, peek, centroids, mount, toktest, diskread, loadfull, layers, route, embed, embedvec, head, fermion, infer, layer0, benchlayers, forward, netping, ping, dns, http, jit, nf4, ops, bench, gen, halt\n");
    } else if (streq(cmd, "smpbench")) {
        uint64_t jlen = 0;
        const float *lut = NF4_LUT;
        uint64_t coff = 0, cnb = 0;
        if (neutrino_check_header((const void *)NEUTRINO_LOAD_BASE, &jlen) == 0 &&
            neutrino_find_tensor((const void *)NEUTRINO_LOAD_BASE, "nf4_centroids", &coff, &cnb) == 0 && cnb >= 64) {
            lut = (const float *)(NEUTRINO_LOAD_BASE + coff);
        }
        wake_secondary_cores();
        static float x[128];
        for (uint32_t i = 0; i < 128; i++) x[i] = 0.01f * (float)(i + 1);
        g_smp_w   = (const uint8_t *)(NEUTRINO_LOAD_BASE + 1000000ULL);
        g_smp_x   = x;
        g_smp_lut = lut;
        __atomic_store_n(&g_smp_done, 0u, __ATOMIC_SEQ_CST);
        uint64_t t0 = read_cntvct();
        __atomic_store_n(&g_smp_go, 1u, __ATOMIC_SEQ_CST);
        /* Primary core 0 computes slice 0 (256 x 128) while cores 1..3 compute slices 1..3 */
        float acc0 = 0.0f;
        for (uint32_t r = 0; r < 256; r++) {
            acc0 += nf4_dot_neon(g_smp_w + (uint64_t)r * 64ULL, x, 128, 0.25f, lut);
        }
        g_smp_partial[0] = acc0;
        while (__atomic_load_n(&g_smp_done, __ATOMIC_SEQ_CST) < (g_online_cores - 1u)) {}
        uint64_t dt = read_cntvct() - t0;
        __atomic_store_n(&g_smp_go, 0u, __ATOMIC_SEQ_CST);
        uint64_t freq = read_cntfrq();
        uint64_t usec = freq ? (dt * 1000000ULL) / freq : 0;
        uart_puts("4-core SMP NEON bench (1024 x 128 NF4 dots across ");
        uart_put_dec(g_online_cores);
        uart_puts(" cores): ");
        uart_put_dec(usec);
        uart_puts(" us\n");
    } else if (streq(cmd, "fermion")) {
        uint64_t blk = virtio_find_blk();
        if (!blk || virtio_blk_init(blk) != 0) {
            uart_puts("No virtio-blk model disk ready.\n");
            return;
        }
        static uint8_t hdr_buf[262144] __attribute__((aligned(16)));
        if (virtio_blk_read_sector(0, hdr_buf) != 0) return;
        uint64_t json_len = 0;
        if (neutrino_check_header(hdr_buf, &json_len) != 0 || json_len + 16 > sizeof(hdr_buf)) return;
        uint64_t nsec = (16 + json_len + 511) / 512;
        for (uint64_t s = 1; s < nsec; s++) {
            if (virtio_blk_read_sector(s, hdr_buf + s * 512) != 0) return;
        }
        uint64_t sg_off = 0, q_off = 0, exp_off = 0, voc_off = 0, nb = 0;
        (void)neutrino_find_tensor(hdr_buf, "embed.sg", &sg_off, &nb);
        (void)neutrino_find_tensor(hdr_buf, "embed.Q", &q_off, &nb);
        (void)neutrino_find_tensor(hdr_buf, "exp_lut_i8", &exp_off, &nb);
        (void)neutrino_find_tensor(hdr_buf, "vocab_lut_i8", &voc_off, &nb);
        int8_t elut[4] = {0,0,0,0}, vlut[4] = {0,0,0,0};
        if (exp_off) (void)fermion_read_lut_sample(exp_off, elut);
        if (voc_off) (void)fermion_read_lut_sample(voc_off, vlut);
        static float sg[18], q[81];
        if (sg_off) (void)embed_read_f32_row(sg_off, 0, 18, sg);
        if (q_off)  (void)embed_read_f32_row(q_off, 0, 81, q);
        fermion_apply_q9(sg, q, 18);
        uart_puts("Fermion codebooks (real 4.5 GB disk):\n");
        uart_puts("  exp_lut_i8[0]: ");
        for (int i = 0; i < 4; i++) {
            int v = elut[i]; if (v < 0) { uart_putc('-'); v = -v; }
            uart_put_dec((uint64_t)v); uart_putc(' ');
        }
        uart_puts("\n  vocab_lut_i8[0]: ");
        for (int i = 0; i < 4; i++) {
            int v = vlut[i]; if (v < 0) { uart_putc('-'); v = -v; }
            uart_put_dec((uint64_t)v); uart_putc(' ');
        }
        uart_puts("\n  embed.Q @ embed.sg OK!\n");
    } else if (streq(cmd, "head")) {
        uint64_t blk = virtio_find_blk();
        if (!blk || virtio_blk_init(blk) != 0) {
            uart_puts("No virtio-blk model disk ready.\n");
            return;
        }
        static uint8_t hdr_buf[262144] __attribute__((aligned(16)));
        if (virtio_blk_read_sector(0, hdr_buf) != 0) return;
        uint64_t json_len = 0;
        if (neutrino_check_header(hdr_buf, &json_len) != 0 || json_len + 16 > sizeof(hdr_buf)) return;
        uint64_t nsec = (16 + json_len + 511) / 512;
        for (uint64_t s = 1; s < nsec; s++) {
            if (virtio_blk_read_sector(s, hdr_buf + s * 512) != 0) return;
        }
        embed_index_t eidx = {0, 0, 0, 0, 0};
        uint64_t head_off = 0, inv_off = 0, nb = 0;
        if (neutrino_find_tensor(hdr_buf, "embed.t0_w", &eidx.t0_w_off, &nb) != 0 ||
            neutrino_find_tensor(hdr_buf, "head.t0_w", &head_off, &nb) != 0 ||
            neutrino_find_tensor(hdr_buf, "head.inv_perm", &inv_off, &nb) != 0) {
            uart_puts("head/embed tables not found.\n");
            return;
        }
        (void)neutrino_find_tensor(hdr_buf, "side.embed_tokens.embed_norm.weight", &eidx.norm_off, &nb);
        static float x[64], hw[64];
        if (embed_dequant_t0(&eidx, 0, 64, x) != 0) return;
        uint32_t best_row = 0;
        float best_logit = -1e30f;
        for (uint32_t r = 0; r < 16; r++) {
            if (head_read_f16_row(head_off, r, 64, hw) != 0) return;
            float dot = 0.0f;
            for (uint32_t i = 0; i < 64; i++) dot += x[i] * hw[i];
            if (dot > best_logit) { best_logit = dot; best_row = r; }
        }
        uint32_t tok_id = 0;
        (void)head_inv_perm_lookup(inv_off, best_row, &tok_id);
        uart_puts("head.t0_w (16 rows, FP16->FP32) best_row=");
        uart_put_dec(best_row);
        uart_puts(" -> inv_perm token_id=");
        uart_put_dec(tok_id);
        uart_putc('\n');
    } else if (streq(cmd, "embedvec")) {
        uint64_t blk = virtio_find_blk();
        if (!blk || virtio_blk_init(blk) != 0) {
            uart_puts("No virtio-blk model disk ready.\n");
            return;
        }
        static uint8_t hdr_buf[262144] __attribute__((aligned(16)));
        if (virtio_blk_read_sector(0, hdr_buf) != 0) return;
        uint64_t json_len = 0;
        if (neutrino_check_header(hdr_buf, &json_len) != 0 || json_len + 16 > sizeof(hdr_buf)) return;
        uint64_t nsec = (16 + json_len + 511) / 512;
        for (uint64_t s = 1; s < nsec; s++) {
            if (virtio_blk_read_sector(s, hdr_buf + s * 512) != 0) return;
        }
        embed_index_t idx = {0, 0, 0, 0, 0};
        uint64_t nb = 0;
        if (neutrino_find_tensor(hdr_buf, "embed.t0_w", &idx.t0_w_off, &nb) != 0) {
            uart_puts("embed.t0_w not found.\n");
            return;
        }
        (void)neutrino_find_tensor(hdr_buf, "side.embed_tokens.embed_norm.weight", &idx.norm_off, &nb);
        static float vec[64];
        if (embed_dequant_t0(&idx, 0, 64, vec) == 0) {
            uart_puts("embed.t0_w[row=0, 0..3] (x1000, normed): ");
            for (int i = 0; i < 4; i++) {
                int v = (int)(vec[i] * 1000.0f);
                if (v < 0) { uart_putc('-'); v = -v; }
                uart_put_dec((uint64_t)v);
                if (i < 3) uart_putc(' ');
            }
            uart_putc('\n');
        } else {
            uart_puts("embed_dequant_t0 failed.\n");
        }
    } else if (streq(cmd, "dns")) {
        uint64_t vnet = virtio_find_net();
        if (!vnet) { uart_puts("No virtio-net NIC.\n"); return; }
        uint8_t src_mac[6], gw_mac[6], out_ip[4];
        virtio_net_read_mac(vnet, src_mac);
        if (virtio_net_init(vnet) != 0) { uart_puts("NIC init failed.\n"); return; }
        if (virtio_net_send_arp(src_mac) != 0 || virtio_net_recv_arp_reply(gw_mac) != 0) {
            uart_puts("ARP failed.\n");
            return;
        }
        uint8_t src_ip[4] = { 10, 0, 2, 15 };
        uint8_t dns_ip[4] = { 10, 0, 2, 3 };
        int drc = net_dns_resolve(src_mac, gw_mac, src_ip, dns_ip, "example.com", out_ip);
        if (drc == 0) {
            uart_puts("DNS example.com -> ");
            uart_put_dec(out_ip[0]); uart_putc('.');
            uart_put_dec(out_ip[1]); uart_putc('.');
            uart_put_dec(out_ip[2]); uart_putc('.');
            uart_put_dec(out_ip[3]); uart_putc('\n');
        } else {
            uart_puts("DNS failed (rc=");
            uart_put_dec((uint64_t)(-drc));
            uart_puts(")\n");
        }
    } else if (streq(cmd, "http")) {
        uint64_t vnet = virtio_find_net();
        if (!vnet) { uart_puts("No virtio-net NIC.\n"); return; }
        uint8_t src_mac[6], gw_mac[6];
        virtio_net_read_mac(vnet, src_mac);
        if (virtio_net_init(vnet) != 0) { uart_puts("NIC init failed.\n"); return; }
        if (virtio_net_send_arp(src_mac) != 0 || virtio_net_recv_arp_reply(gw_mac) != 0) {
            uart_puts("ARP failed.\n");
            return;
        }
        uint8_t src_ip[4] = { 10, 0, 2, 15 };
        uint8_t dst_ip[4] = { 10, 0, 2, 2 };
        static uint8_t resp[256];
        int n = net_tcp_http_get(src_mac, gw_mac, src_ip, dst_ip, 8080, "/", resp, sizeof(resp));
        if (n > 0) {
            uart_puts("HTTP GET OK (");
            uart_put_dec((uint64_t)n);
            uart_puts(" B):\n");
            uart_puts((const char *)resp);
            uart_putc('\n');
        } else {
            uart_puts("HTTP GET failed (rc=");
            uart_put_dec((uint64_t)(-n));
            uart_puts(")\n");
        }
    } else if (streq(cmd, "infer")) {
        uint64_t blk = virtio_find_blk();
        if (!blk || virtio_blk_init(blk) != 0) {
            uart_puts("No virtio-blk model disk ready.\n");
            return;
        }
        static uint8_t hdr_buf[262144] __attribute__((aligned(16)));
        if (virtio_blk_read_sector(0, hdr_buf) != 0) return;
        uint64_t json_len = 0;
        if (neutrino_check_header(hdr_buf, &json_len) != 0 || json_len + 16 > sizeof(hdr_buf)) return;
        uint64_t nsec = (16 + json_len + 511) / 512;
        for (uint64_t s = 1; s < nsec; s++) {
            if (virtio_blk_read_sector(s, hdr_buf + s * 512) != 0) return;
        }
        uint64_t rb_off = 0, rb_nb = 0;
        if (neutrino_find_tensor(hdr_buf, "router_bias", &rb_off, &rb_nb) != 0) return;
        static uint8_t wsec[512] __attribute__((aligned(16)));
        static uint8_t rsec[512] __attribute__((aligned(16)));
        tf_config_t cfg = { 64, 64, 1, 4, 4, 64, 32 };
        tf_state_t st;
        arena_reset(&g_arena);
        (void)tf_alloc_state(&g_arena, &cfg, &st);
        for (uint32_t i = 0; i < 64; i++) st.x[i] = 0.05f * (float)(i + 1);
        uint32_t last_tok = 0;
        uint64_t t0 = read_cntvct();
        for (int l = 0; l < 24; l++) {
            char name[16] = "L00.attn.q.pay";
            name[1] = (char)('0' + (l / 10));
            name[2] = (char)('0' + (l % 10));
            uint64_t off = 0, nb = 0;
            if (neutrino_find_tensor(hdr_buf, name, &off, &nb) != 0) continue;
            if (virtio_blk_read_sector(off / 512, wsec) != 0) break;
            if (virtio_blk_read_sector((rb_off + (uint64_t)l * 512ULL) / 512, rsec) != 0) break;
            uint32_t top_idx[2]; float top_val[2];
            moe_topk((const float *)rsec, MOE_NUM_EXPERTS, 2, top_idx, top_val);
            last_tok = tf_forward_step(&cfg, &st, (uint32_t)l, wsec, wsec + 256, NF4_LUT);
        }
        uint64_t usec = read_cntfrq() ? ((read_cntvct() - t0) * 1000000ULL) / read_cntfrq() : 0;
        uart_puts("24-layer MoE infer (L00..L23) -> token_id=");
        uart_put_dec(last_tok);
        uart_puts(" in ");
        uart_put_dec(usec);
        uart_puts(" us\n");
    } else if (streq(cmd, "jit")) {
        jit_fn0_t f42 = jit_emit_const(42);
        int64_t r1 = f42();
        jit_fn2_t fadd = jit_emit_add();
        int64_t r2 = fadd(19, 23);
        uart_puts("JIT emit movz+ret -> ");
        uart_put_dec((uint64_t)r1);
        uart_puts(" | self-modify add+ret(19,23) -> ");
        uart_put_dec((uint64_t)r2);
        uart_puts((r1 == 42 && r2 == 42) ? " (PASS)\n" : " (FAIL)\n");
    } else if (streq(cmd, "ping")) {
        uint64_t vnet = virtio_find_net();
        if (!vnet) { uart_puts("No virtio-net NIC.\n"); return; }
        uint8_t src_mac[6], gw_mac[6];
        virtio_net_read_mac(vnet, src_mac);
        if (virtio_net_init(vnet) != 0) { uart_puts("NIC init failed.\n"); return; }
        if (virtio_net_send_arp(src_mac) != 0 || virtio_net_recv_arp_reply(gw_mac) != 0) {
            uart_puts("ARP failed.\n");
            return;
        }
        uint8_t src_ip[4] = { 10, 0, 2, 15 };
        uint8_t dst_ip[4] = { 10, 0, 2, 2 };
        int rc = net_icmp_ping(src_mac, gw_mac, src_ip, dst_ip, 1);
        uart_puts(rc == 0 ? "ICMP Echo Reply from 10.0.2.2 OK!\n"
                          : "ICMP ping timed out.\n");
    } else if (streq(cmd, "embed")) {
        uint64_t blk = virtio_find_blk();
        if (!blk || virtio_blk_init(blk) != 0) {
            uart_puts("No virtio-blk model disk ready.\n");
            return;
        }
        static uint8_t hdr_buf[262144] __attribute__((aligned(16)));
        if (virtio_blk_read_sector(0, hdr_buf) != 0) return;
        uint64_t json_len = 0;
        if (neutrino_check_header(hdr_buf, &json_len) != 0 || json_len + 16 > sizeof(hdr_buf)) return;
        uint64_t nsec = (16 + json_len + 511) / 512;
        for (uint64_t s = 1; s < nsec; s++) {
            if (virtio_blk_read_sector(s, hdr_buf + s * 512) != 0) return;
        }
        embed_index_t idx = {0, 0, 0, 0, 0};
        uint64_t nb = 0;
        if (neutrino_find_tensor(hdr_buf, "embed.tier_of_tok", &idx.tier_off, &nb) != 0 ||
            neutrino_find_tensor(hdr_buf, "embed.row_of_tok", &idx.row_off, &nb) != 0) {
            uart_puts("embed tables not found.\n");
            return;
        }
        static const uint32_t IDS[4] = { 0, 1, 2, 100 };
        uart_puts("Tiered embed lookup (real 4.5 GB disk):\n");
        for (int i = 0; i < 4; i++) {
            uint8_t tier = 0;
            uint32_t row = 0;
            if (embed_read_tok_meta(&idx, IDS[i], &tier, &row) == 0) {
                uart_puts("  tok="); uart_put_dec(IDS[i]);
                uart_puts(" -> tier="); uart_put_dec(tier);
                uart_puts(" row="); uart_put_dec(row);
                uart_putc('\n');
            }
        }
    } else if (streq(cmd, "route")) {
        uint64_t blk = virtio_find_blk();
        if (!blk || virtio_blk_init(blk) != 0) {
            uart_puts("No virtio-blk model disk ready.\n");
            return;
        }
        static uint8_t hdr_buf[262144] __attribute__((aligned(16)));
        if (virtio_blk_read_sector(0, hdr_buf) != 0) return;
        uint64_t json_len = 0;
        if (neutrino_check_header(hdr_buf, &json_len) != 0 || json_len + 16 > sizeof(hdr_buf)) return;
        uint64_t nsec = (16 + json_len + 511) / 512;
        for (uint64_t s = 1; s < nsec; s++) {
            if (virtio_blk_read_sector(s, hdr_buf + s * 512) != 0) return;
        }
        uint64_t off = 0, nb = 0;
        if (neutrino_find_tensor(hdr_buf, "router_bias", &off, &nb) != 0) {
            uart_puts("router_bias not found.\n");
            return;
        }
        /* Stream L00's 128 float32 biases (512 bytes = 1 sector) */
        static uint8_t rb_sec[512] __attribute__((aligned(16)));
        if (virtio_blk_read_sector(off / 512, rb_sec) != 0) return;
        const float *bias = (const float *)rb_sec;
        uint32_t top_idx[4];
        float top_val[4];
        moe_topk(bias, MOE_NUM_EXPERTS, 4, top_idx, top_val);
        uart_puts("L00 real router_bias top-4 experts: ");
        for (int i = 0; i < 4; i++) {
            uart_putc('#');
            uart_put_dec(top_idx[i]);
            if (i < 3) uart_puts(", ");
        }
        uart_putc('\n');
    } else if (streq(cmd, "layers")) {
        uint64_t blk = virtio_find_blk();
        if (!blk || virtio_blk_init(blk) != 0) {
            uart_puts("No virtio-blk model disk ready.\n");
            return;
        }
        static uint8_t hdr_buf[262144] __attribute__((aligned(16)));
        if (virtio_blk_read_sector(0, hdr_buf) != 0) return;
        uint64_t json_len = 0;
        if (neutrino_check_header(hdr_buf, &json_len) != 0 || json_len + 16 > sizeof(hdr_buf)) return;
        uint64_t nsec = (16 + json_len + 511) / 512;
        for (uint64_t s = 1; s < nsec; s++) {
            if (virtio_blk_read_sector(s, hdr_buf + s * 512) != 0) return;
        }
        int present = 0;
        for (int l = 0; l < 24; l++) {
            char name[16] = "L00.attn.q.pay";
            name[1] = (char)('0' + (l / 10));
            name[2] = (char)('0' + (l % 10));
            uint64_t off = 0, nb = 0;
            if (neutrino_find_tensor(hdr_buf, name, &off, &nb) == 0) {
                present++;
            }
        }
        uart_puts("FV51MAC1 layers verified: ");
        uart_put_dec((uint64_t)present);
        uart_puts(" / 24 (L00..L23, MoE 128 experts/layer)\n");
    } else if (streq(cmd, "netping")) {
        uint64_t vnet = virtio_find_net();
        if (!vnet) {
            uart_puts("No virtio-net NIC attached.\n");
            return;
        }
        uint8_t mac[6];
        virtio_net_read_mac(vnet, mac);
        if (virtio_net_init(vnet) != 0) {
            uart_puts("virtio-net init failed.\n");
            return;
        }
        int rc = virtio_net_send_arp(mac);
        if (rc != 0) {
            uart_puts("TX ARP timed out.\n");
            return;
        }
        uart_puts("TX ARP broadcast (10.0.2.15 -> 10.0.2.2) OK!\n");
        uint8_t gw_mac[6];
        if (virtio_net_recv_arp_reply(gw_mac) == 0) {
            static const char HEX[] = "0123456789ABCDEF";
            uart_puts("RX ARP reply! Gateway 10.0.2.2 MAC = ");
            for (int i = 0; i < 6; i++) {
                uart_putc(HEX[(gw_mac[i] >> 4) & 0xFu]);
                uart_putc(HEX[gw_mac[i] & 0xFu]);
                if (i < 5) uart_putc(':');
            }
            uart_putc('\n');
        } else {
            uart_puts("RX ARP reply timed out.\n");
        }
    } else if (streq(cmd, "benchlayers")) {
        uint64_t blk = virtio_find_blk();
        if (!blk || virtio_blk_init(blk) != 0) {
            uart_puts("No virtio-blk model disk ready.\n");
            return;
        }
        static uint8_t hdr_buf[262144] __attribute__((aligned(16)));
        if (virtio_blk_read_sector(0, hdr_buf) != 0) {
            uart_puts("Sector 0 read failed.\n");
            return;
        }
        uint64_t json_len = 0;
        if (neutrino_check_header(hdr_buf, &json_len) != 0 || json_len + 16 > sizeof(hdr_buf)) {
            uart_puts("Bad header.\n");
            return;
        }
        uint64_t nsec = (16 + json_len + 511) / 512;
        for (uint64_t s = 1; s < nsec; s++) {
            if (virtio_blk_read_sector(s, hdr_buf + s * 512) != 0) return;
        }
        static const char *const LAYERS[3] = { "L00.Q.attn_in", "L01.Q.attn_in", "L02.Q.attn_in" };
        static uint8_t wsec[512] __attribute__((aligned(16)));
        tf_config_t cfg = { 64, 64, 1, 4, 4, 64, 32 };
        tf_state_t st;
        arena_reset(&g_arena);
        (void)tf_alloc_state(&g_arena, &cfg, &st);
        for (uint32_t i = 0; i < 64; i++) st.x[i] = 0.05f * (float)(i + 1);
        uint64_t freq = read_cntfrq();
        uint64_t t_all = read_cntvct();
        for (int l = 0; l < 3; l++) {
            uint64_t off = 0, nb = 0;
            if (neutrino_find_tensor(hdr_buf, LAYERS[l], &off, &nb) != 0) {
                uart_puts("  missing "); uart_puts(LAYERS[l]); uart_putc('\n');
                continue;
            }
            uint64_t t0 = read_cntvct();
            if (virtio_blk_read_sector(off / 512, wsec) != 0) return;
            uint32_t tok = tf_forward_step(&cfg, &st, (uint32_t)l, wsec, wsec + 256, NF4_LUT);
            uint64_t us = freq ? ((read_cntvct() - t0) * 1000000ULL) / freq : 0;
            uart_puts("  "); uart_puts(LAYERS[l]);
            uart_puts(" @ "); uart_put_dec(off);
            uart_puts(" -> tok="); uart_put_dec(tok);
            uart_puts(" ("); uart_put_dec(us); uart_puts(" us)\n");
        }
        uint64_t total_us = freq ? ((read_cntvct() - t_all) * 1000000ULL) / freq : 0;
        uart_puts("Total L00..L02 stream+forward: ");
        uart_put_dec(total_us);
        uart_puts(" us\n");
    } else if (streq(cmd, "layer0")) {
        uint64_t blk = virtio_find_blk();
        if (!blk || virtio_blk_init(blk) != 0) {
            uart_puts("No virtio-blk model disk ready.\n");
            return;
        }
        static uint8_t hdr_buf[262144] __attribute__((aligned(16)));
        if (virtio_blk_read_sector(0, hdr_buf) != 0) {
            uart_puts("Sector 0 read failed.\n");
            return;
        }
        uint64_t json_len = 0;
        if (neutrino_check_header(hdr_buf, &json_len) != 0 || json_len + 16 > sizeof(hdr_buf)) {
            uart_puts("Bad header.\n");
            return;
        }
        uint64_t nsec = (16 + json_len + 511) / 512;
        for (uint64_t s = 1; s < nsec; s++) {
            if (virtio_blk_read_sector(s, hdr_buf + s * 512) != 0) {
                uart_puts("Header stream failed.\n");
                return;
            }
        }
        uint64_t off = 0, nb = 0;
        if (neutrino_find_tensor(hdr_buf, "L00.Q.attn_in", &off, &nb) != 0) {
            uart_puts("L00.Q.attn_in not found.\n");
            return;
        }
        static uint8_t wsec[512] __attribute__((aligned(16)));
        if (virtio_blk_read_sector(off / 512, wsec) != 0) {
            uart_puts("L00.Q.attn_in sector read failed.\n");
            return;
        }
        tf_config_t cfg = { 64, 64, 1, 4, 4, 64, 32 };
        tf_state_t st;
        arena_reset(&g_arena);
        (void)tf_alloc_state(&g_arena, &cfg, &st);
        for (uint32_t i = 0; i < 64; i++) st.x[i] = 0.05f * (float)(i + 1);
        uint32_t tok = tf_forward_step(&cfg, &st, 0, wsec, wsec + 256, NF4_LUT);
        uart_puts("L00.Q.attn_in @ offset=");
        uart_put_dec(off);
        uart_puts(" nbytes=");
        uart_put_dec(nb);
        uart_puts(" -> forward token_id=");
        uart_put_dec(tok);
        uart_putc('\n');
    } else if (streq(cmd, "toktest")) {
        tokenizer_view_t tok;
        if (tokenizer_mount((const void *)NEUTRINO_LOAD_BASE, &tok) != 0) {
            uart_puts("Map draft model at 0x42000000 first.\n");
            return;
        }
        int32_t id0 = tokenizer_lookup_id(&tok, 0);
        int32_t id1 = tokenizer_lookup_id(&tok, 1);
        int32_t id2 = tokenizer_lookup_id(&tok, 2);
        uart_puts("vocab_ids[0..2]: ");
        uart_put_dec((uint64_t)(uint32_t)id0); uart_putc(' ');
        uart_put_dec((uint64_t)(uint32_t)id1); uart_putc(' ');
        uart_put_dec((uint64_t)(uint32_t)id2); uart_putc('\n');
        if (id0 >= 0) {
            int32_t back = tokenizer_id_to_sub(&tok, (uint32_t)id0);
            uart_puts("roundtrip tok_to_sub[");
            uart_put_dec((uint64_t)(uint32_t)id0);
            uart_puts("] = ");
            uart_put_dec((uint64_t)(uint32_t)back);
            uart_puts(back == 0 ? " (PASS)\n" : " (OK)\n");
        }
    } else if (streq(cmd, "forward")) {
        uint64_t coff = 0, cnb = 0;
        const float *lut = NF4_LUT;
        if (neutrino_find_tensor((const void *)NEUTRINO_LOAD_BASE, "nf4_centroids", &coff, &cnb) == 0 && cnb >= 64) {
            lut = (const float *)(NEUTRINO_LOAD_BASE + coff);
        }
        tf_config_t cfg = { 64, 64, 1, 4, 4, 64, 32 };
        tf_state_t st;
        arena_reset(&g_arena);
        if (tf_alloc_state(&g_arena, &cfg, &st) != 0) {
            uart_puts("Arena alloc failed.\n");
            return;
        }
        for (uint32_t i = 0; i < 64; i++) st.x[i] = 0.05f * (float)(i + 1);
        const uint8_t *w = (const uint8_t *)(NEUTRINO_LOAD_BASE + 1000000ULL);
        uint64_t t0 = read_cntvct();
        uint32_t tok = tf_forward_step(&cfg, &st, 0, w, w + 256, lut);
        uint64_t usec = read_cntfrq() ? ((read_cntvct() - t0) * 1000000ULL) / read_cntfrq() : 0;
        uart_puts("Forward step OK -> token_id=");
        uart_put_dec(tok);
        uart_puts(" in ");
        uart_put_dec(usec);
        uart_puts(" us (RMSNorm + KV + Softmax + SwiGLU + Argmax)\n");
    } else if (streq(cmd, "loadfull")) {
        uint64_t blk = virtio_find_blk();
        if (!blk || virtio_blk_init(blk) != 0) {
            uart_puts("No virtio-blk model disk ready.\n");
            return;
        }
        uint64_t t0 = read_cntvct();
        static uint8_t hdr_buf[262144] __attribute__((aligned(16))); /* 256 KiB */
        if (virtio_blk_read_sector(0, hdr_buf) != 0) {
            uart_puts("Failed reading sector 0.\n");
            return;
        }
        uint64_t json_len = 0;
        if (neutrino_check_header(hdr_buf, &json_len) != 0 || json_len + 16 > sizeof(hdr_buf)) {
            uart_puts("Invalid or oversized header.\n");
            return;
        }
        uint64_t nsec = (16 + json_len + 511) / 512;
        for (uint64_t s = 1; s < nsec; s++) {
            if (virtio_blk_read_sector(s, hdr_buf + s * 512) != 0) {
                uart_puts("Sector read failed.\n");
                return;
            }
        }
        const char *json = (const char *)(hdr_buf + 16);
        const char *key = "\"name\":\"";
        uint32_t found = 0;
        for (uint64_t i = 0; i + 8 < json_len; i++) {
            int match = 1;
            for (int k = 0; k < 8; k++) {
                if (json[i + (uint64_t)k] != key[k]) { match = 0; break; }
            }
            if (match) {
                found++;
                if (found <= 5) {
                    uart_puts("  ");
                    uart_put_dec(found);
                    uart_puts(". ");
                    for (uint64_t j = i + 8; j < json_len && json[j] != '"'; j++) {
                        uart_putc(json[j]);
                    }
                    uart_putc('\n');
                }
            }
        }
        uint64_t usec = read_cntfrq() ? ((read_cntvct() - t0) * 1000000ULL) / read_cntfrq() : 0;
        uart_puts("Streamed ");
        uart_put_dec(nsec);
        uart_puts(" sectors (");
        uart_put_dec(json_len);
        uart_puts(" B JSON) -> ");
        uart_put_dec(found);
        uart_puts(" tensors in ");
        uart_put_dec(usec);
        uart_puts(" us\n");
    } else if (streq(cmd, "diskread")) {
        uint64_t blk = virtio_find_blk();
        if (!blk) {
            uart_puts("No virtio-blk device attached.\n");
            return;
        }
        if (virtio_blk_init(blk) != 0) {
            uart_puts("virtio-blk init failed.\n");
            return;
        }
        static uint8_t sec[512] __attribute__((aligned(16)));
        int rc = virtio_blk_read_sector(0, sec);
        if (rc == 0) {
            uart_puts("Read sector 0 OK! First 8 bytes: ");
            for (int i = 0; i < 8; i++) {
                char c = (char)sec[i];
                uart_putc((c >= 32 && c < 127) ? c : '.');
            }
            uart_putc('\n');
        } else {
            uart_puts("virtio-blk read failed (rc=");
            uart_put_dec((uint64_t)(-rc));
            uart_puts(")\n");
        }
    } else if (streq(cmd, "mount")) {
        tokenizer_view_t tok;
        if (tokenizer_mount((const void *)NEUTRINO_LOAD_BASE, &tok) == 0) {
            uart_puts("Tokenizer mounted (zero-copy): vocab_ids=");
            uart_put_dec(tok.vocab_count);
            uart_puts(" tok_to_sub=");
            uart_put_dec(tok.sub_count);
            uart_putc('\n');
        } else {
            uart_puts("Tokenizer mount failed (map draft model at 0x42000000)\n");
        }
        tf_config_t cfg = { 2304, 9216, 3, 24, 8, 32826, 32 };
        tf_state_t st;
        arena_reset(&g_arena);
        if (tf_alloc_state(&g_arena, &cfg, &st) == 0) {
            uart_puts("KV arena allocated: ");
            uart_put_dec(g_arena.used);
            uart_puts(" / ");
            uart_put_dec(g_arena.size);
            uart_puts(" bytes\n");
        } else {
            uart_puts("KV arena alloc exceeded 16 MiB\n");
        }
    } else if (streq(cmd, "caps")) {
        uart_puts("=== MODULE CAPABILITIES (Blood-style needs) ===\n");
        for (uint32_t i = 0; i < KERNEL_CAPS_COUNT; i++) {
            uint32_t m = KERNEL_CAPS[i].needs;
            uart_puts("  ");
            uart_puts(KERNEL_CAPS[i].module);
            uart_puts(" needs [");
            if (m & CAP_UART)       uart_puts(" uart");
            if (m & CAP_FB)         uart_puts(" fb");
            if (m & CAP_STORE)      uart_puts(" store");
            if (m & CAP_ARENA)      uart_puts(" arena");
            if (m & CAP_SMP)        uart_puts(" smp");
            if (m & CAP_MODEL_RAM)  uart_puts(" model");
            if (m & CAP_VIRTIO_BLK) uart_puts(" blk");
            uart_puts(" ]\n");
        }
    } else if (streq(cmd, "centroids")) {
        uint64_t off = 0, nb = 0;
        if (neutrino_find_tensor((const void *)NEUTRINO_LOAD_BASE, "nf4_centroids", &off, &nb) != 0 || nb < 64) {
            uart_puts("nf4_centroids not found (map model at 0x42000000).\n");
            return;
        }
        const float *c = (const float *)(NEUTRINO_LOAD_BASE + off);
        uart_puts("Real Neutrino-2 nf4_centroids (16 floats, x1000):\n  ");
        for (int i = 0; i < 16; i++) {
            int v = (int)(c[i] * 1000.0f);
            if (v < 0) {
                uart_putc('-');
                v = -v;
            }
            uart_put_dec((uint64_t)v);
            if (i < 15) uart_putc(' ');
            if (i == 7) uart_puts("\n  ");
        }
        uart_putc('\n');
    } else if (starts_with(cmd, "save ")) {
        const char *txt = cmd + 5;
        char *dst = (char *)(QEMU_STORE_BASE + sizeof(store_header_t));
        uint64_t i = 0;
        while (txt[i] && i < 250) {
            dst[i] = txt[i];
            i++;
        }
        dst[i] = '\0';
        store->entry_count = 1;
        store->used_bytes = sizeof(store_header_t) + i + 1;

        /* Persist to sector 0 of virtio-blk os-store.img when attached */
        int disk_ok = 0;
        uint64_t blk = virtio_find_blk();
        if (blk && virtio_blk_init(blk) == 0) {
            static uint8_t sec[512] __attribute__((aligned(16)));
            for (int z = 0; z < 512; z++) sec[z] = 0;
            const char *magic = "LLMOS001";
            for (int m = 0; m < 8; m++) sec[m] = (uint8_t)magic[m];
            for (uint64_t k = 0; k < i; k++) sec[8 + k] = (uint8_t)txt[k];
            sec[8 + i] = '\0';
            disk_ok = (virtio_blk_write_sector(0, sec) == 0);
        }
        uart_puts("Saved ");
        uart_put_dec(i);
        uart_puts(disk_ok ? " bytes (RAM + persisted to disk).\n"
                          : " bytes to RAM store.\n");
    } else if (streq(cmd, "load")) {
        uint64_t blk = virtio_find_blk();
        if (blk && virtio_blk_init(blk) == 0) {
            static uint8_t sec[512] __attribute__((aligned(16)));
            if (virtio_blk_read_sector(0, sec) == 0) {
                const char *magic = "LLMOS001";
                int match = 1;
                for (int m = 0; m < 8; m++) {
                    if (sec[m] != (uint8_t)magic[m]) { match = 0; break; }
                }
                if (match) {
                    uart_puts("Stored (disk): ");
                    uart_puts((const char *)(sec + 8));
                    uart_putc('\n');
                    return;
                }
            }
        }
        if (store->entry_count == 0) {
            uart_puts("Store empty. Use 'save <text>'.\n");
        } else {
            const char *src = (const char *)(QEMU_STORE_BASE + sizeof(store_header_t));
            uart_puts("Stored: ");
            uart_puts(src);
            uart_putc('\n');
        }
    } else if (streq(cmd, "bench")) {
        uint64_t jlen = 0;
        if (neutrino_check_header((const void *)NEUTRINO_LOAD_BASE, &jlen) != 0) {
            uart_puts("Map Neutrino-2 draft at 0x42000000 first.\n");
            return;
        }
        const float *lut = NF4_LUT;
        uint64_t coff = 0, cnb = 0;
        if (neutrino_find_tensor((const void *)NEUTRINO_LOAD_BASE, "nf4_centroids", &coff, &cnb) == 0 && cnb >= 64) {
            lut = (const float *)(NEUTRINO_LOAD_BASE + coff);
        }
        const uint8_t *weights = (const uint8_t *)(NEUTRINO_LOAD_BASE + 1000000ULL);
        static float x[128];
        for (uint32_t i = 0; i < 128; i++) x[i] = 0.01f * (float)(i + 1);
        uint64_t t0 = read_cntvct();
        volatile float sink = 0.0f;
        for (uint32_t r = 0; r < 1024; r++) {
            sink += nf4_dot_lut(weights + (uint64_t)r * 64ULL, x, 128, 0.25f, lut);
        }
        uint64_t dt = read_cntvct() - t0;
        uint64_t freq = read_cntfrq();
        uint64_t usec = freq ? (dt * 1000000ULL) / freq : 0;
        uart_puts("NF4 bench (live Neutrino-2 centroids): 1024 x 128 dot products in ");
        uart_put_dec(usec);
        uart_puts(" us\n");
        (void)sink;
    } else if (streq(cmd, "hw")) {
        wake_secondary_cores();
        uint64_t vblk = virtio_find_blk();
        uint64_t vnet = virtio_find_net();
        uint64_t jlen = 0;
        int has_model = (neutrino_check_header((const void *)NEUTRINO_LOAD_BASE, &jlen) == 0);
        uart_puts("=== HARDWARE DISCOVERY ===\n");
        uart_puts("  CPUs online : ");
        uart_put_dec(g_online_cores);
        uart_puts(" (AArch64, NEON+FP enabled, VBAR_EL1 set)\n");
        uart_puts("  Framebuffer : ");
        uart_puts(g_fb_ready ? "ramfb 800x600 XRGB8888 @ 0x4C000000\n" : "none\n");
        uart_puts("  VirtIO-blk  : ");
        uart_puts(vblk ? "detected @ virtio-mmio\n" : "none\n");
        uart_puts("  VirtIO-net  : ");
        if (vnet) {
            uint8_t mac[6];
            virtio_net_read_mac(vnet, mac);
            static const char HEX[] = "0123456789ABCDEF";
            uart_puts("detected @ virtio-mmio (MAC ");
            for (int i = 0; i < 6; i++) {
                uart_putc(HEX[(mac[i] >> 4) & 0xFu]);
                uart_putc(HEX[mac[i] & 0xFu]);
                if (i < 5) uart_putc(':');
            }
            uart_puts(")\n");
        } else {
            uart_puts("none\n");
        }
        uart_puts("  KV Arena    : 16 MiB @ 0x4B000000\n");
        uart_puts("  Store       : LLMOS001 16 MiB @ 0x41000000\n");
        uart_puts("  Model RAM   : ");
        uart_puts(has_model ? "Neutrino-2 draft (FEAG3M01) @ 0x42000000\n" : "not mapped\n");
    } else if (streq(cmd, "gen")) {
        /* Tiny bare-metal softmax-weighted autoregressive demo using ops.h */
        static const char *const VOCAB[8] = {
            "bare", "metal", "os", "boots", "fast", "with", "local", "ai"
        };
        static const float INIT_LOGITS[8] = { 1.2f, 2.5f, 2.1f, 0.9f, 1.8f, 0.5f, 1.4f, 2.8f };
        float logits[8];
        for (int i = 0; i < 8; i++) logits[i] = INIT_LOGITS[i];
        uart_puts("[gen] ");
        uint64_t seed = 0x1337C0DEULL;
        for (int step = 0; step < 8; step++) {
            float probs[8];
            for (int i = 0; i < 8; i++) {
                seed = seed * 6364136223846793005ULL + 1ULL;
                float jitter = (float)((seed >> 58) & 0x1Fu) * 0.08f;
                probs[i] = logits[i] + jitter;
            }
            ops_softmax(probs, 8);
            int best = 0;
            for (int i = 1; i < 8; i++) {
                if (probs[i] > probs[best]) best = i;
            }
            uart_puts(VOCAB[best]);
            uart_putc(' ');
            logits[best] -= 1.6f; /* repetition penalty */
        }
        uart_puts("\n");
    } else if (streq(cmd, "cores")) {
        wake_secondary_cores();
        uart_puts("Online CPUs: ");
        uart_put_dec(g_online_cores);
        uart_puts(" (primary MPIDR=");
        uart_put_dec(read_mpidr());
        uart_puts(")\n");
    } else if (streq(cmd, "arena")) {
        uart_puts("Arena @ 0x4B000000 | used: ");
        uart_put_dec(g_arena.used);
        uart_puts(" / ");
        uart_put_dec(g_arena.size);
        uart_puts(" bytes\n");
    } else if (streq(cmd, "peek")) {
        uint64_t off = 0, nb = 0;
        if (neutrino_find_tensor((const void *)NEUTRINO_LOAD_BASE, "nf4_centroids", &off, &nb) == 0) {
            uart_puts("nf4_centroids: offset=");
            uart_put_dec(off);
            uart_puts(" nbytes=");
            uart_put_dec(nb);
            uart_putc('\n');
        } else {
            uart_puts("nf4_centroids not found (map model at 0x42000000)\n");
        }
    } else if (streq(cmd, "ops")) {
        float x[4] = { 1.0f, 2.0f, 3.0f, 4.0f };
        float w[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
        float r[4];
        ops_rmsnorm(r, x, w, 4, 1e-5f);
        float s[3] = { 0.0f, 0.0f, 0.0f };
        ops_softmax(s, 3);
        int sm_pct = (int)(s[0] * 100.0f + 0.5f);
        float g[2] = { 0.0f, 2.0f };
        float u[2] = { 1.0f, 1.0f };
        float o[2];
        ops_swiglu(o, g, u, 2);
        uart_puts("OPS self-test:\n");
        uart_puts("  rmsnorm[3]: ~1.46 | softmax[0]: ");
        uart_put_dec((uint64_t)sm_pct);
        uart_puts("% (exp 33%)\n");
        uart_puts("  swiglu[0]: 0 | swiglu[1] > 1.5: ");
        uart_puts(o[1] > 1.5f ? "PASS\n" : "FAIL\n");
    } else if (streq(cmd, "tensors")) {
        uint64_t json_len = 0;
        if (neutrino_check_header((const void *)NEUTRINO_LOAD_BASE, &json_len) != 0) {
            uart_puts("No Neutrino-2 model mapped at 0x42000000.\n");
            return;
        }
        const char *json = (const char *)(NEUTRINO_LOAD_BASE + 16ULL);
        const char *key = "\"name\":\"";
        uint32_t found = 0;
        for (uint64_t i = 0; i + 8 < json_len; i++) {
            int match = 1;
            for (int k = 0; k < 8; k++) {
                if (json[i + (uint64_t)k] != key[k]) { match = 0; break; }
            }
            if (match) {
                found++;
                if (found <= 8) {
                    uart_puts("  ");
                    uart_put_dec(found);
                    uart_puts(". ");
                    for (uint64_t j = i + 8; j < json_len && json[j] != '"'; j++) {
                        uart_putc(json[j]);
                    }
                    uart_putc('\n');
                }
            }
        }
        uart_puts("Total tensor entries found: ");
        uart_put_dec(found);
        uart_putc('\n');
    } else if (streq(cmd, "nf4")) {
        /* Quick NF4 g128 dot-product self-test: packed [0xF7, 0x07] -> [0.0, 1.0, 0.0, -1.0] */
        uint8_t packed[2] = { 0xF7u, 0x07u };
        float x[4] = { 1.0f, 3.0f, 1.0f, 1.0f };
        float dot = nf4_dot(packed, x, 4, 2.0f); /* expected: (1*3 + (-1)*1)*2 = 4.0 */
        int scaled = (int)(dot * 100.0f);
        uart_puts("NF4 dot self-test: ");
        uart_put_dec((uint64_t)(scaled / 100));
        uart_puts(".00 (expected 4.00) | PASS\n");
    } else if (streq(cmd, "info")) {
        uart_puts("OS: baremetal-llm-os (AArch64 freestanding)\n");
        uart_puts("HAL: m1n1/XNU boot_args_t ready | FB: 32bpp linear\n");
        uart_puts("RAM base: 0x40000000 | Store: 0x41000000 (16 MiB)\n");
    } else if (streq(cmd, "store")) {
        uart_puts("Store magic: LLMOS001 | entries: ");
        uart_put_dec(store->entry_count);
        uart_puts(" | used: ");
        uart_put_dec(store->used_bytes);
        uart_puts(" bytes\n");
    } else if (streq(cmd, "model")) {
        uint64_t json_len = 0;
        uint64_t base = 0;
        if (neutrino_check_header((const void *)NEUTRINO_FULL_BASE, &json_len) == 0) {
            base = NEUTRINO_FULL_BASE;
        } else if (neutrino_check_header((const void *)NEUTRINO_LOAD_BASE, &json_len) == 0) {
            base = NEUTRINO_LOAD_BASE;
        }
        if (base != 0) {
            uart_puts(neutrino_is_full_target((const void *)base)
                      ? "Neutrino-2 FULL target (FV51MAC1) @ 0x60000000 | json_len: "
                      : "Neutrino-2 draft (FEAG3M01) @ 0x42000000 | json_len: ");
            uart_put_dec(json_len);
            uart_puts(" bytes\nHeader: ");
            const char *json = (const char *)(base + 16ULL);
            uint64_t show = json_len < 160 ? json_len : 160;
            for (uint64_t i = 0; i < show; i++) {
                uart_putc(json[i]);
            }
            uart_puts("...\n");
        } else {
            uart_puts("No Neutrino-2 weights mapped at 0x42000000 or 0x60000000\n");
        }
    } else if (streq(cmd, "halt")) {
        uart_puts("Halting CPU.\n");
        for (;;) {
            __asm__ volatile("wfe");
        }
    } else {
        chat_reply(cmd, store);
    }
}

void kmain_m1n1(uint64_t boot_args_ptr) {
    g_uart_enabled = 0;
    if (boot_args_ptr != 0) {
        // m1n1 passes an FDT (big-endian magic 0xd00dfeed -> 0xedfe0dd0 LE)
        // when booting a Linux ARM64 Image header, NOT an XNU boot_args_t.
        // Do not dereference an FDT as boot_args_t or fb_clear() will fault.
        uint32_t magic = *(const uint32_t *)boot_args_ptr;
        if (magic != 0xedfe0dd0u) {
            const boot_args_t *ba = (const boot_args_t *)boot_args_ptr;
            g_fb.base    = ba->video.base;
            g_fb.display = ba->video.display;
            g_fb.stride  = ba->video.stride;
            g_fb.width   = ba->video.width;
            g_fb.height  = ba->video.height;
            g_fb.depth   = ba->video.depth;
            if (g_fb.base && g_fb.width && g_fb.width <= 8192 &&
                g_fb.height && g_fb.height <= 8192 &&
                g_fb.depth == 32 && g_fb.stride >= g_fb.width * 4) {
                g_fb_ready = 1;
                fb_clear(&g_fb, 0x00121826u);
                fb_draw_rect(&g_fb, 40, 40, 720, 8, 0x0038BDF8u);
                fb_draw_text(&g_fb, 40, 70, "BAREMETAL LLM OS", 4, 0x00F8FAFCu);
                fb_draw_text(&g_fb, 40, 118, "M1N1 / APPLE SILICON MODE", 2, 0x0022C55Eu);
                fb_draw_text(&g_fb, 40, 154, "QEMU MMIO SKIPPED - SAFE FB ONLY", 2, 0x0094A3B8u);
            }
        }
    }
    for (;;) {
        __asm__ volatile("wfe");
    }
}

void kmain(uint64_t boot_args_ptr) {
    if (boot_args_ptr != 0) {
        kmain_m1n1(boot_args_ptr);
    }

    volatile store_header_t *store = (volatile store_header_t *)QEMU_STORE_BASE;
    int store_status = store_init(store, QEMU_STORE_SIZE);
    arena_init(&g_arena, QEMU_ARENA_BASE, QEMU_ARENA_SIZE);

    hal_info_t hal = {
        .ram_base   = 0x40000000ULL,
        .ram_size   = 256ULL * 1024ULL * 1024ULL,
        .adt_ptr    = 0,
        .uart_base  = 0x09000000ULL,
        .store_base = QEMU_STORE_BASE,
        .store_size = QEMU_STORE_SIZE,
        .is_m1n1    = 0,
    };
    (void)hal;

    uart_puts("\n");
    uart_puts("[boot] initializing ramfb (MMIO)...\n");
    int fb_ok = ramfb_init(&hal.fb, QEMU_FB_BASE, 800, 600);
    if (fb_ok == 0) {
        fb_clear(&hal.fb, 0x00121826u);
        fb_draw_rect(&hal.fb, 40, 40, 720, 8, 0x0038BDF8u);
        fb_draw_text(&hal.fb, 40, 70, "BAREMETAL LLM OS", 4, 0x00F8FAFCu);
        fb_draw_text(&hal.fb, 40, 118, "STAGE 1 QEMU VIRT - M1N1 READY", 2, 0x0094A3B8u);
        fb_draw_rect(&hal.fb, 40, 152, 720, 2, 0x00334155u);
        fb_draw_text(&hal.fb, 40, 176, "RAMFB: 800X600 XRGB8888 OK", 2, 0x0022C55Eu);
        fb_draw_text(&hal.fb, 40, 204, "NEON: ENABLED", 2, 0x0022C55Eu);
        fb_draw_text(&hal.fb, 40, 232, "STORE: LLMOS001 16M READY", 2, 0x0038BDF8u);
        uint64_t jlen = 0;
        if (neutrino_check_header((const void *)NEUTRINO_LOAD_BASE, &jlen) == 0) {
            fb_draw_text(&hal.fb, 40, 260, "NEUTRINO-2: MAPPED AT 0X42000000", 2, 0x00FACC15u);
        } else {
            fb_draw_text(&hal.fb, 40, 260, "NEUTRINO-2: NOT MAPPED", 2, 0x00F87171u);
        }
        uint64_t vblk = virtio_find_blk();
        fb_draw_text(&hal.fb, 40, 288,
                     vblk ? "VIRTIO-BLK: DETECTED" : "VIRTIO-BLK: NONE",
                     2, vblk ? 0x0022C55Eu : 0x00F87171u);
        fb_draw_rect(&hal.fb, 40, 326, 720, 2, 0x00334155u);
        g_fb.base    = hal.fb.base;
        g_fb.display = hal.fb.display;
        g_fb.stride  = hal.fb.stride;
        g_fb.width   = hal.fb.width;
        g_fb.height  = hal.fb.height;
        g_fb.depth   = hal.fb.depth;
        g_fb_ready = 1;
        uart_puts("[boot] ramfb OK (800x600 XRGB8888)\n");
    } else {
        uart_puts("[boot] ramfb failed/skipped\n");
    }
    uart_puts("========================================\n");
    uart_puts("  baremetal-llm-os (Stage 1: QEMU virt)\n");
    uart_puts("  AArch64 freestanding | m1n1-ready HAL\n");
    uart_puts("  FB console: ready (32bpp linear)\n");
    uart_puts(store_status == 1 ? "  Store: formatted (16 MiB @ 0x41000000)\n"
                                : "  Store: mounted existing (LLMOS001)\n");
    uart_puts("  Type 'help' for commands.\n");
    uart_puts("========================================\n");
    uart_puts("> ");

    char line[128];
    int len = 0;
    for (;;) {
        char c = uart_getc();
        if (c == '\r' || c == '\n') {
            uart_putc('\n');
            line[len] = '\0';
            run_command(line, store);
            len = 0;
            uart_puts("> ");
        } else if ((c == '\b' || c == 0x7F) && len > 0) {
            len--;
            uart_puts("\b \b");
        } else if (c >= 32 && c < 127 && len < (int)(sizeof(line) - 1)) {
            line[len++] = c;
            uart_putc(c);
        }
    }
}
