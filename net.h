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

    for (uint32_t spins = 0; spins < 5000000u; spins++) {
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

#endif /* NET_H */
