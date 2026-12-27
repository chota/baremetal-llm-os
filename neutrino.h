#ifndef NEUTRINO_H
#define NEUTRINO_H

#include <stdint.h>

/*
 * Minimal header parser for Fermion Research Neutrino-2 `.weights` files:
 *   - Bytes  0..7:  ASCII magic "FEAG3M01" (draft) or "FERM..." (full)
 *   - Bytes  8..15: little-endian uint64_t JSON metadata length
 *   - Bytes 16..:   UTF-8 JSON header describing format/tensors/quantization
 */

#define NEUTRINO_DRAFT_MAGIC "FEAG3M01"

typedef struct {
    char     magic[8];
    uint64_t json_len;
} __attribute__((packed)) neutrino_header_t;

static inline int neutrino_check_header(const void *base, uint64_t *out_json_len) {
    if (!base) {
        return -1;
    }
    const neutrino_header_t *hdr = (const neutrino_header_t *)base;
    const char *m = NEUTRINO_DRAFT_MAGIC;
    for (int i = 0; i < 8; i++) {
        if (hdr->magic[i] != m[i]) {
            return -2;
        }
    }
    if (out_json_len) {
        *out_json_len = hdr->json_len;
    }
    return 0;
}

static inline uint64_t neutrino_parse_u64(const char *s, uint64_t limit) {
    uint64_t v = 0;
    for (uint64_t i = 0; i < limit; i++) {
        char c = s[i];
        if (c < '0' || c > '9') break;
        v = v * 10u + (uint64_t)(c - '0');
    }
    return v;
}

static inline int neutrino_match_at(const char *s, uint64_t rem, const char *pat) {
    for (uint64_t i = 0; pat[i]; i++) {
        if (i >= rem || s[i] != pat[i]) return 0;
    }
    return 1;
}

/*
 * Find a tensor entry by name in the JSON metadata header at `base + 16`.
 * Returns 0 on success and populates *out_offset and *out_nbytes.
 */
static inline int neutrino_find_tensor(const void *base, const char *target_name,
                                       uint64_t *out_offset, uint64_t *out_nbytes) {
    uint64_t json_len = 0;
    if (neutrino_check_header(base, &json_len) != 0) {
        return -1;
    }
    const char *json = (const char *)base + 16;
    const char *name_key = "\"name\":\"";
    const char *off_key  = "\"offset\":";
    const char *nb_key   = "\"nbytes\":";

    for (uint64_t i = 0; i + 8 < json_len; i++) {
        if (!neutrino_match_at(json + i, json_len - i, name_key)) continue;
        uint64_t ni = i + 8;
        uint64_t k = 0;
        while (target_name[k] && ni + k < json_len && json[ni + k] == target_name[k]) {
            k++;
        }
        if (target_name[k] != '\0' || ni + k >= json_len || json[ni + k] != '"') continue;

        /* Scan forward inside this JSON object for offset and nbytes */
        uint64_t off = 0, nb = 0;
        for (uint64_t j = ni + k; j < json_len && json[j] != '}'; j++) {
            if (neutrino_match_at(json + j, json_len - j, off_key)) {
                off = neutrino_parse_u64(json + j + 9, json_len - j - 9);
            } else if (neutrino_match_at(json + j, json_len - j, nb_key)) {
                nb = neutrino_parse_u64(json + j + 9, json_len - j - 9);
            }
        }
        if (out_offset) *out_offset = off;
        if (out_nbytes) *out_nbytes = nb;
        return 0;
    }
    return -2;
}

#endif /* NEUTRINO_H */
