#ifndef NET_H
#define NET_H

#include <stdint.h>
#include "virtio_net.h"

/*
 * Minimal freestanding IPv4 + ICMP echo (ping) over virtio_net.h.
 * QEMU SLIRP defaults: guest 10.0.2.15, gateway 10.0.2.2, DNS 10.0.2.3.
 */

static inline uint16_t net_be16(uint16_t x) {
    return (uint16_t)((x << 8) | (x >> 8));
}

static inline uint16_t ip_checksum(const uint8_t *data, uint32_t len) {
    uint32_t sum = 0;
    for (uint32_t i = 0; i + 1 < len; i += 2) {
        sum += ((uint32_t)data[i] << 8) | data[i + 1];
    }
    if (len & 1u) {
        sum += ((uint32_t)data[len - 1] << 8);
    }
    while (sum >> 16) {
        sum = (sum & 0xFFFFu) + (sum >> 16);
    }
    return (uint16_t)(~sum & 0xFFFFu);
}

static inline int virtio_net_send_raw(uint32_t eth_len) {
    if (!g_vnet_base) return -1;
    volatile uint32_t *r = (volatile uint32_t *)g_vnet_base;
    VNET_TX_DESC[0].addr  = (uint64_t)g_vnet_txbuf;
    VNET_TX_DESC[0].len   = VNET_HDR_LEN + eth_len;
    VNET_TX_DESC[0].flags = 0;
    VNET_TX_DESC[0].next  = 0;

    VNET_TX_AVAIL->ring[VNET_TX_AVAIL->idx % VIO_Q_SIZE] = 0;
    __asm__ volatile("dsb sy" ::: "memory");
    VNET_TX_AVAIL->idx++;
    __asm__ volatile("dsb sy" ::: "memory");
    r[VIO_REG_QUEUE_NOTIFY] = 1;

    for (uint32_t spins = 0; spins < 5000000u; spins++) {
        if (VNET_TX_USED->idx != g_vnet_tx_last_used) {
            g_vnet_tx_last_used = VNET_TX_USED->idx;
            return 0;
        }
    }
    return -2;
}

static inline void virtio_net_repost_rx(void) {
    if (!g_vnet_base) return;
    volatile uint32_t *r = (volatile uint32_t *)g_vnet_base;
    VNET_RX_DESC[0].addr  = (uint64_t)g_vnet_rxbuf;
    VNET_RX_DESC[0].len   = sizeof(g_vnet_rxbuf);
    VNET_RX_DESC[0].flags = VIO_DESC_F_WRITE;
    VNET_RX_DESC[0].next  = 0;
    VNET_RX_AVAIL->ring[VNET_RX_AVAIL->idx % VIO_Q_SIZE] = 0;
    __asm__ volatile("dsb sy" ::: "memory");
    VNET_RX_AVAIL->idx++;
    __asm__ volatile("dsb sy" ::: "memory");
    r[VIO_REG_QUEUE_NOTIFY] = 0;
}

static inline int net_icmp_ping(const uint8_t src_mac[6], const uint8_t dst_mac[6],
                                const uint8_t src_ip[4], const uint8_t dst_ip[4], uint16_t seq) {
    for (uint32_t i = 0; i < sizeof(g_vnet_txbuf); i++) g_vnet_txbuf[i] = 0;
    uint8_t *eth = g_vnet_txbuf + VNET_HDR_LEN;
    for (int i = 0; i < 6; i++) { eth[i] = dst_mac[i]; eth[6 + i] = src_mac[i]; }
    eth[12] = 0x08; eth[13] = 0x00; /* IPv4 */

    uint8_t *ip = eth + 14;
    ip[0] = 0x45; ip[1] = 0x00;
    ip[2] = 0x00; ip[3] = 28; /* 20B IP + 8B ICMP */
    ip[4] = 0x00; ip[5] = (uint8_t)seq;
    ip[6] = 0x40; ip[7] = 0x00;
    ip[8] = 64;   ip[9] = 1; /* ICMP */
    for (int i = 0; i < 4; i++) { ip[12 + i] = src_ip[i]; ip[16 + i] = dst_ip[i]; }
    uint16_t csum = ip_checksum(ip, 20);
    ip[10] = (uint8_t)(csum >> 8); ip[11] = (uint8_t)(csum & 0xFF);

    uint8_t *icmp = ip + 20;
    icmp[0] = 8; icmp[1] = 0; /* Echo Request */
    icmp[4] = 0x13; icmp[5] = 0x37;
    icmp[6] = (uint8_t)(seq >> 8); icmp[7] = (uint8_t)(seq & 0xFF);
    uint16_t icsum = ip_checksum(icmp, 8);
    icmp[2] = (uint8_t)(icsum >> 8); icmp[3] = (uint8_t)(icsum & 0xFF);

    virtio_net_repost_rx();
    if (virtio_net_send_raw(14 + 28) != 0) return -1;

    uint64_t freq = 0, t0 = 0;
    __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(freq));
    __asm__ volatile("mrs %0, cntvct_el0" : "=r"(t0));
    uint64_t deadline = t0 + freq * 2ULL; /* 2-second hardware timer timeout */

    for (;;) {
        uint64_t now = 0;
        __asm__ volatile("mrs %0, cntvct_el0" : "=r"(now));
        if (now >= deadline) break;
        if (VNET_RX_USED->idx != g_vnet_rx_last_used) {
            g_vnet_rx_last_used = VNET_RX_USED->idx;
            const uint8_t *re = g_vnet_rxbuf + VNET_HDR_LEN;
            if (re[12] == 0x08 && re[13] == 0x00 && re[14 + 9] == 1 && re[14 + 20] == 0) {
                return 0; /* Echo Reply received */
            }
            virtio_net_repost_rx();
        }
    }
    return -2;
}

/*
 * Minimal TCP 3-way handshake + HTTP/1.0 GET client (no TLS) over virtio_net.h.
 * Useful for fetching plain-HTTP pages (e.g. local host server 10.0.2.2:80).
 */
static inline uint16_t tcp_checksum(const uint8_t src_ip[4], const uint8_t dst_ip[4],
                                    const uint8_t *tcp, uint16_t tcp_len) {
    uint32_t sum = 0;
    sum += ((uint32_t)src_ip[0] << 8) | src_ip[1];
    sum += ((uint32_t)src_ip[2] << 8) | src_ip[3];
    sum += ((uint32_t)dst_ip[0] << 8) | dst_ip[1];
    sum += ((uint32_t)dst_ip[2] << 8) | dst_ip[3];
    sum += 6u; /* IPPROTO_TCP */
    sum += tcp_len;
    for (uint16_t i = 0; i + 1 < tcp_len; i += 2) {
        sum += ((uint32_t)tcp[i] << 8) | tcp[i + 1];
    }
    if (tcp_len & 1u) sum += ((uint32_t)tcp[tcp_len - 1] << 8);
    while (sum >> 16) sum = (sum & 0xFFFFu) + (sum >> 16);
    return (uint16_t)(~sum & 0xFFFFu);
}

static inline int net_send_tcp(const uint8_t src_mac[6], const uint8_t dst_mac[6],
                               const uint8_t src_ip[4], const uint8_t dst_ip[4],
                               uint16_t sport, uint16_t dport,
                               uint32_t seq, uint32_t ack, uint8_t flags,
                               const uint8_t *payload, uint16_t plen) {
    for (uint32_t i = 0; i < sizeof(g_vnet_txbuf); i++) g_vnet_txbuf[i] = 0;
    uint8_t *eth = g_vnet_txbuf + VNET_HDR_LEN;
    for (int i = 0; i < 6; i++) { eth[i] = dst_mac[i]; eth[6 + i] = src_mac[i]; }
    eth[12] = 0x08; eth[13] = 0x00;

    uint16_t tcp_len = (uint16_t)(20u + plen);
    uint16_t ip_len  = (uint16_t)(20u + tcp_len);
    uint8_t *ip = eth + 14;
    ip[0] = 0x45; ip[1] = 0x00;
    ip[2] = (uint8_t)(ip_len >> 8); ip[3] = (uint8_t)(ip_len & 0xFF);
    ip[6] = 0x40; ip[8] = 64; ip[9] = 6; /* TCP */
    for (int i = 0; i < 4; i++) { ip[12 + i] = src_ip[i]; ip[16 + i] = dst_ip[i]; }
    uint16_t ics = ip_checksum(ip, 20);
    ip[10] = (uint8_t)(ics >> 8); ip[11] = (uint8_t)(ics & 0xFF);

    uint8_t *tcp = ip + 20;
    tcp[0] = (uint8_t)(sport >> 8); tcp[1] = (uint8_t)(sport & 0xFF);
    tcp[2] = (uint8_t)(dport >> 8); tcp[3] = (uint8_t)(dport & 0xFF);
    tcp[4] = (uint8_t)(seq >> 24); tcp[5] = (uint8_t)(seq >> 16);
    tcp[6] = (uint8_t)(seq >> 8);  tcp[7] = (uint8_t)(seq & 0xFF);
    tcp[8] = (uint8_t)(ack >> 24); tcp[9] = (uint8_t)(ack >> 16);
    tcp[10] = (uint8_t)(ack >> 8); tcp[11] = (uint8_t)(ack & 0xFF);
    tcp[12] = 0x50; /* data offset = 5 (20B) */
    tcp[13] = flags;
    tcp[14] = 0x20; tcp[15] = 0x00; /* window 8192 */
    for (uint16_t i = 0; i < plen; i++) tcp[20 + i] = payload[i];
    uint16_t tcs = tcp_checksum(src_ip, dst_ip, tcp, tcp_len);
    tcp[16] = (uint8_t)(tcs >> 8); tcp[17] = (uint8_t)(tcs & 0xFF);

    return virtio_net_send_raw(14u + ip_len);
}

/*
 * Minimal TCP 3-way handshake + HTTP/1.0 GET over virtio_net.h.
 * Returns number of response bytes copied into `out_buf`, or negative on error.
 */
static inline int net_tcp_http_get(const uint8_t src_mac[6], const uint8_t dst_mac[6],
                                   const uint8_t src_ip[4], const uint8_t dst_ip[4],
                                   uint16_t dport, const char *path,
                                   uint8_t *out_buf, uint32_t out_cap) {
    uint16_t sport = 42424u;
    uint32_t seq   = 0x1000u;
    uint32_t ack   = 0u;

    /* 1. Send SYN (0x02) */
    virtio_net_repost_rx();
    if (net_send_tcp(src_mac, dst_mac, src_ip, dst_ip, sport, dport, seq, 0, 0x02, (const uint8_t *)0, 0) != 0) {
        return -1;
    }

    /* 2. Wait for SYN-ACK (0x12) */
    int got_synack = 0;
    uint64_t freq = 0, t0 = 0;
    __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(freq));
    __asm__ volatile("mrs %0, cntvct_el0" : "=r"(t0));
    uint64_t deadline = t0 + freq * 2ULL; /* 2-second hardware timer timeout */

    for (;;) {
        uint64_t now = 0;
        __asm__ volatile("mrs %0, cntvct_el0" : "=r"(now));
        if (now >= deadline) break;
        if (VNET_RX_USED->idx != g_vnet_rx_last_used) {
            g_vnet_rx_last_used = VNET_RX_USED->idx;
            const uint8_t *re = g_vnet_rxbuf + VNET_HDR_LEN;
            if (re[12] == 0x08 && re[13] == 0x00 && re[14 + 9] == 6) {
                const uint8_t *rt = re + 14 + 20;
                uint8_t flags = rt[13];
                if ((flags & 0x12) == 0x12) {
                    uint32_t srv_seq = ((uint32_t)rt[4] << 24) | ((uint32_t)rt[5] << 16) |
                                       ((uint32_t)rt[6] << 8)  | (uint32_t)rt[7];
                    ack = srv_seq + 1u;
                    seq += 1u;
                    got_synack = 1;
                    break;
                }
            }
            virtio_net_repost_rx();
        }
    }
    if (!got_synack) return -2;

    /* 3. Send ACK (0x10) */
    virtio_net_repost_rx();
    if (net_send_tcp(src_mac, dst_mac, src_ip, dst_ip, sport, dport, seq, ack, 0x10, (const uint8_t *)0, 0) != 0) {
        return -3;
    }

    /* 4. Build and send HTTP/1.0 GET request */
    uint8_t req[96];
    uint16_t rlen = 0;
    const char *p1 = "GET ";
    while (*p1) req[rlen++] = (uint8_t)*p1++;
    while (*path && rlen < 60) req[rlen++] = (uint8_t)*path++;
    const char *p2 = " HTTP/1.0\r\nHost: 10.0.2.2\r\n\r\n";
    while (*p2 && rlen < 95) req[rlen++] = (uint8_t)*p2++;

    if (net_send_tcp(src_mac, dst_mac, src_ip, dst_ip, sport, dport, seq, ack, 0x18, req, rlen) != 0) {
        return -4;
    }

    /* 5. Receive first HTTP response packet with payload */
    __asm__ volatile("mrs %0, cntvct_el0" : "=r"(t0));
    deadline = t0 + freq * 2ULL;

    for (;;) {
        uint64_t now = 0;
        __asm__ volatile("mrs %0, cntvct_el0" : "=r"(now));
        if (now >= deadline) break;
        if (VNET_RX_USED->idx != g_vnet_rx_last_used) {
            g_vnet_rx_last_used = VNET_RX_USED->idx;
            const uint8_t *re = g_vnet_rxbuf + VNET_HDR_LEN;
            if (re[12] == 0x08 && re[13] == 0x00 && re[14 + 9] == 6) {
                const uint8_t *ip = re + 14;
                uint16_t ip_tot = (uint16_t)(((uint16_t)ip[2] << 8) | ip[3]);
                uint16_t tcp_hdr = (uint16_t)(((ip[20 + 12] >> 4) & 0xFu) * 4u);
                if (ip_tot > 20u + tcp_hdr) {
                    uint32_t plen = (uint32_t)(ip_tot - 20u - tcp_hdr);
                    if (plen > out_cap - 1u) plen = out_cap - 1u;
                    const uint8_t *body = ip + 20u + tcp_hdr;
                    for (uint32_t i = 0; i < plen; i++) out_buf[i] = body[i];
                    out_buf[plen] = '\0';
                    return (int)plen;
                }
            }
            virtio_net_repost_rx();
        }
    }
    return -5;
}

/*
 * Minimal UDP + DNS A-record query against QEMU SLIRP DNS (10.0.2.3:53).
 * Resolves simple ASCII hostnames like "example.com" to an IPv4 address.
 */
static inline int net_dns_resolve(const uint8_t src_mac[6], const uint8_t dst_mac[6],
                                  const uint8_t src_ip[4], const uint8_t dns_ip[4],
                                  const char *hostname, uint8_t out_ip[4]) {
    for (uint32_t i = 0; i < sizeof(g_vnet_txbuf); i++) g_vnet_txbuf[i] = 0;
    uint8_t *eth = g_vnet_txbuf + VNET_HDR_LEN;
    for (int i = 0; i < 6; i++) { eth[i] = dst_mac[i]; eth[6 + i] = src_mac[i]; }
    eth[12] = 0x08; eth[13] = 0x00;

    uint8_t *dns = eth + 14 + 20 + 8;
    dns[0] = 0x12; dns[1] = 0x34; /* Transaction ID */
    dns[2] = 0x01; dns[3] = 0x00; /* RD=1 standard query */
    dns[4] = 0x00; dns[5] = 0x01; /* QDCOUNT=1 */

    uint16_t qpos = 12;
    const char *p = hostname;
    while (*p && qpos < 60) {
        uint16_t len_pos = qpos++;
        uint8_t lab_len = 0;
        while (*p && *p != '.' && qpos < 62) {
            dns[qpos++] = (uint8_t)*p++;
            lab_len++;
        }
        dns[len_pos] = lab_len;
        if (*p == '.') p++;
    }
    dns[qpos++] = 0x00;
    dns[qpos++] = 0x00; dns[qpos++] = 0x01; /* QTYPE = A */
    dns[qpos++] = 0x00; dns[qpos++] = 0x01; /* QCLASS = IN */

    uint16_t udp_len = (uint16_t)(8u + qpos);
    uint8_t *udp = eth + 14 + 20;
    udp[0] = 0xC0; udp[1] = 0x01; /* sport 49153 */
    udp[2] = 0x00; udp[3] = 53;   /* dport 53 */
    udp[4] = (uint8_t)(udp_len >> 8); udp[5] = (uint8_t)(udp_len & 0xFF);
    udp[6] = 0; udp[7] = 0; /* checksum optional in IPv4 UDP */

    uint16_t ip_len = (uint16_t)(20u + udp_len);
    uint8_t *ip = eth + 14;
    ip[0] = 0x45; ip[1] = 0x00;
    ip[2] = (uint8_t)(ip_len >> 8); ip[3] = (uint8_t)(ip_len & 0xFF);
    ip[6] = 0x40; ip[8] = 64; ip[9] = 17; /* UDP */
    for (int i = 0; i < 4; i++) { ip[12 + i] = src_ip[i]; ip[16 + i] = dns_ip[i]; }
    uint16_t ics = ip_checksum(ip, 20);
    ip[10] = (uint8_t)(ics >> 8); ip[11] = (uint8_t)(ics & 0xFF);

    virtio_net_repost_rx();
    if (virtio_net_send_raw(14u + ip_len) != 0) return -1;

    uint64_t freq = 0, t0 = 0;
    __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(freq));
    __asm__ volatile("mrs %0, cntvct_el0" : "=r"(t0));
    uint64_t deadline = t0 + freq * 2ULL; /* 2-second hardware timer timeout */

    for (;;) {
        uint64_t now = 0;
        __asm__ volatile("mrs %0, cntvct_el0" : "=r"(now));
        if (now >= deadline) break;
        if (VNET_RX_USED->idx != g_vnet_rx_last_used) {
            g_vnet_rx_last_used = VNET_RX_USED->idx;
            const uint8_t *re = g_vnet_rxbuf + VNET_HDR_LEN;
            if (re[12] == 0x08 && re[13] == 0x00 && re[14 + 9] == 17) {
                const uint8_t *rd = re + 14 + 20 + 8;
                if (rd[0] == 0x12 && rd[1] == 0x34) {
                    uint16_t ancount = (uint16_t)(((uint16_t)rd[6] << 8) | rd[7]);
                    if (ancount == 0) return -2;
                    /* Skip question section */
                    uint32_t off = 12;
                    while (off < 256 && rd[off] != 0) {
                        off += (uint32_t)rd[off] + 1u;
                    }
                    off += 5; /* null + QTYPE + QCLASS */
                    /* Parse first answer record */
                    if ((rd[off] & 0xC0) == 0xC0) off += 2;
                    else { while (off < 256 && rd[off] != 0) off += (uint32_t)rd[off] + 1u; off += 1; }
                    uint16_t rdlen = (uint16_t)(((uint16_t)rd[off + 8] << 8) | rd[off + 9]);
                    if (rdlen == 4) {
                        for (int i = 0; i < 4; i++) out_ip[i] = rd[off + 10 + i];
                        return 0;
                    }
                }
            }
            virtio_net_repost_rx();
        }
    }
    return -3;
}

#endif /* NET_H */
