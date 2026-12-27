#ifndef VIRTIO_NET_H
#define VIRTIO_NET_H

#include <stdint.h>
#include "virtio_blk.h"

/*
 * Minimal QEMU virt virtio-mmio network device driver (RX queue 0, TX queue 1).
 * Sends a real 42-byte Ethernet ARP request (broadcast) on the QEMU user net.
 */

#define VNET_HDR_LEN 10u /* legacy virtio_net_hdr size */

typedef struct {
    uint8_t  flags;
    uint8_t  gso_type;
    uint16_t hdr_len;
    uint16_t gso_size;
    uint16_t csum_start;
    uint16_t csum_offset;
} __attribute__((packed)) virtio_net_hdr_t;

static uint8_t g_vnet_txq[8192] __attribute__((aligned(4096)));
#define VNET_TX_DESC  ((volatile virtq_desc_t *)(g_vnet_txq + 0))
#define VNET_TX_AVAIL ((volatile virtq_avail_t *)(g_vnet_txq + sizeof(virtq_desc_t) * VIO_Q_SIZE))
#define VNET_TX_USED  ((volatile virtq_used_t *)(g_vnet_txq + 4096))

static uint8_t g_vnet_rxq[8192] __attribute__((aligned(4096)));
#define VNET_RX_DESC  ((volatile virtq_desc_t *)(g_vnet_rxq + 0))
#define VNET_RX_AVAIL ((volatile virtq_avail_t *)(g_vnet_rxq + sizeof(virtq_desc_t) * VIO_Q_SIZE))
#define VNET_RX_USED  ((volatile virtq_used_t *)(g_vnet_rxq + 4096))

static uint8_t g_vnet_rxbuf[2048] __attribute__((aligned(16)));
static uint8_t g_vnet_txbuf[128] __attribute__((aligned(16)));
static uint64_t g_vnet_base = 0;
static uint16_t g_vnet_tx_last_used = 0;
static uint16_t g_vnet_rx_last_used = 0;

static inline void virtio_net_setup_queue(volatile uint32_t *r, uint32_t ver, uint32_t qidx,
                                          uint8_t *qmem, volatile virtq_desc_t *desc,
                                          volatile virtq_avail_t *avail, volatile virtq_used_t *used) {
    r[VIO_REG_QUEUE_SEL] = qidx;
    r[VIO_REG_QUEUE_NUM] = VIO_Q_SIZE;
    if (ver >= 2) {
        r[VIO_REG_QUEUE_DESC_L]  = (uint32_t)(uint64_t)desc;
        r[VIO_REG_QUEUE_DESC_H]  = (uint32_t)((uint64_t)desc >> 32);
        r[VIO_REG_QUEUE_AVAIL_L] = (uint32_t)(uint64_t)avail;
        r[VIO_REG_QUEUE_AVAIL_H] = (uint32_t)((uint64_t)avail >> 32);
        r[VIO_REG_QUEUE_USED_L]  = (uint32_t)(uint64_t)used;
        r[VIO_REG_QUEUE_USED_H]  = (uint32_t)((uint64_t)used >> 32);
        r[VIO_REG_QUEUE_READY]   = 1;
    } else {
        r[VIO_REG_GUEST_PGSZ]  = 4096;
        r[VIO_REG_QUEUE_ALIGN] = 4096;
        r[VIO_REG_QUEUE_PFN]   = (uint32_t)((uint64_t)qmem >> 12);
    }
}

static inline int virtio_net_init(uint64_t base_addr) {
    if (!base_addr) return -1;
    volatile uint32_t *r = (volatile uint32_t *)base_addr;
    uint32_t ver = r[VIO_REG_VERSION];
    r[VIO_REG_STATUS] = 0;
    r[VIO_REG_STATUS] = VIO_STATUS_ACK;
    r[VIO_REG_STATUS] |= VIO_STATUS_DRIVER;
    r[VIO_REG_DRV_FEATURES] = 0;
    if (ver >= 2) {
        r[VIO_REG_STATUS] |= VIO_STATUS_FEAT_OK;
        if (!(r[VIO_REG_STATUS] & VIO_STATUS_FEAT_OK)) return -2;
    }
    /* Setup RX queue 0 and TX queue 1 */
    virtio_net_setup_queue(r, ver, 0, g_vnet_rxq, VNET_RX_DESC, VNET_RX_AVAIL, VNET_RX_USED);
    virtio_net_setup_queue(r, ver, 1, g_vnet_txq, VNET_TX_DESC, VNET_TX_AVAIL, VNET_TX_USED);

    /* Post one receive buffer on RX queue 0 */
    VNET_RX_DESC[0].addr  = (uint64_t)g_vnet_rxbuf;
    VNET_RX_DESC[0].len   = sizeof(g_vnet_rxbuf);
    VNET_RX_DESC[0].flags = VIO_DESC_F_WRITE;
    VNET_RX_DESC[0].next  = 0;
    VNET_RX_AVAIL->ring[VNET_RX_AVAIL->idx % VIO_Q_SIZE] = 0;
    __asm__ volatile("dsb sy" ::: "memory");
    VNET_RX_AVAIL->idx++;
    __asm__ volatile("dsb sy" ::: "memory");

    r[VIO_REG_STATUS] |= VIO_STATUS_DRIVER_OK;
    r[VIO_REG_QUEUE_NOTIFY] = 0; /* notify RX queue 0 */

    g_vnet_base = base_addr;
    g_vnet_tx_last_used = VNET_TX_USED->idx;
    g_vnet_rx_last_used = VNET_RX_USED->idx;
    return 0;
}

static inline int virtio_net_recv_arp_reply(uint8_t out_mac[6]) {
    if (!g_vnet_base) return -1;
    for (uint32_t spins = 0; spins < 5000000u; spins++) {
        if (VNET_RX_USED->idx != g_vnet_rx_last_used) {
            g_vnet_rx_last_used = VNET_RX_USED->idx;
            const uint8_t *eth = g_vnet_rxbuf + VNET_HDR_LEN;
            /* Check EtherType == ARP (0x0806) and OPER == Reply (2) */
            if (eth[12] == 0x08 && eth[13] == 0x06 && eth[20] == 0x00 && eth[21] == 0x02) {
                for (int i = 0; i < 6; i++) out_mac[i] = eth[22 + i];
                return 0;
            }
            return -2;
        }
    }
    return -3;
}

static inline int virtio_net_send_arp(const uint8_t src_mac[6]) {
    if (!g_vnet_base) return -1;
    volatile uint32_t *r = (volatile uint32_t *)g_vnet_base;

    for (uint32_t i = 0; i < sizeof(g_vnet_txbuf); i++) g_vnet_txbuf[i] = 0;
    uint8_t *eth = g_vnet_txbuf + VNET_HDR_LEN;
    /* Destination: broadcast FF:FF:FF:FF:FF:FF */
    for (int i = 0; i < 6; i++) eth[i] = 0xFF;
    /* Source MAC */
    for (int i = 0; i < 6; i++) eth[6 + i] = src_mac[i];
    /* EtherType: ARP (0x0806) */
    eth[12] = 0x08; eth[13] = 0x06;
    /* ARP request: HTYPE=1, PTYPE=0x0800, HLEN=6, PLEN=4, OPER=1 */
    eth[14] = 0x00; eth[15] = 0x01;
    eth[16] = 0x08; eth[17] = 0x00;
    eth[18] = 0x06; eth[19] = 0x04;
    eth[20] = 0x00; eth[21] = 0x01;
    /* Sender MAC + IP (10.0.2.15) */
    for (int i = 0; i < 6; i++) eth[22 + i] = src_mac[i];
    eth[28] = 10; eth[29] = 0; eth[30] = 2; eth[31] = 15;
    /* Target IP (10.0.2.2 - QEMU SLIRP gateway) */
    eth[38] = 10; eth[39] = 0; eth[40] = 2; eth[41] = 2;

    VNET_TX_DESC[0].addr  = (uint64_t)g_vnet_txbuf;
    VNET_TX_DESC[0].len   = VNET_HDR_LEN + 42u;
    VNET_TX_DESC[0].flags = 0;
    VNET_TX_DESC[0].next  = 0;

    VNET_TX_AVAIL->ring[VNET_TX_AVAIL->idx % VIO_Q_SIZE] = 0;
    __asm__ volatile("dsb sy" ::: "memory");
    VNET_TX_AVAIL->idx++;
    __asm__ volatile("dsb sy" ::: "memory");
    r[VIO_REG_QUEUE_NOTIFY] = 1; /* TX queue 1 */

    for (uint32_t spins = 0; spins < 5000000u; spins++) {
        if (VNET_TX_USED->idx != g_vnet_tx_last_used) {
            g_vnet_tx_last_used = VNET_TX_USED->idx;
            return 0;
        }
    }
    return -2;
}

#endif /* VIRTIO_NET_H */
