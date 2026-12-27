#ifndef NF4_H
#define NF4_H

#include <stdint.h>

/*
 * Standard 4-bit NormalFloat (NF4) lookup table for quantized weights
 * (matches Neutrino-2 draft arch: eagle3_v2_nf4_g128_v2).
 */
static const float NF4_LUT[16] = {
    -1.0000000f, -0.6961928f, -0.5250731f, -0.3949175f,
    -0.2844414f, -0.1847734f, -0.0910500f,  0.0000000f,
     0.0795803f,  0.1609302f,  0.2461123f,  0.3379152f,
     0.4407098f,  0.5626170f,  0.7229568f,  1.0000000f
};

/*
 * Dequantize `count` packed NF4 weights (2 weights per byte, low nibble first)
 * using group-128 scale `scale`, and compute the dot product with `x[0..count-1]`.
 */
static inline float nf4_dot_lut(const uint8_t *packed, const float *x, uint32_t count,
                                float scale, const float *lut) {
    float acc = 0.0f;
    uint32_t i = 0;
    for (; i + 1 < count; i += 2) {
        uint8_t byte = packed[i >> 1];
        float w0 = lut[byte & 0x0Fu] * scale;
        float w1 = lut[(byte >> 4) & 0x0Fu] * scale;
        acc += w0 * x[i] + w1 * x[i + 1];
    }
    if (i < count) {
        uint8_t byte = packed[i >> 1];
        float w0 = lut[byte & 0x0Fu] * scale;
        acc += w0 * x[i];
    }
    return acc;
}

static inline float nf4_dot(const uint8_t *packed, const float *x, uint32_t count, float scale) {
    return nf4_dot_lut(packed, x, count, scale, NF4_LUT);
}

#endif /* NF4_H */
