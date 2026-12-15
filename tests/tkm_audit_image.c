// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Copyright (c) 2026 BSODsystem32
// tests/tkm_audit_image.c -- Pure-C Image Codec (PNG DEFLATE+Filters, Baseline JPEG SOF0, BMP, PPM/PGM, Base64, SmolVLM Crop) Audit

#include "tkm_audit.h"
#include "tkm_image.h"
#include "../examples/hf_diffusion_common.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t img_crc32(const uint8_t *buf, size_t len) {
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; i++) {
        c ^= buf[i];
        for (int k = 0; k < 8; k++) c = (c >> 1) ^ (0xEDB88320u & (uint32_t)(-(int32_t)(c & 1u)));
    }
    return ~c;
}

static uint32_t img_adler32(const uint8_t *buf, size_t len) {
    uint32_t s1 = 1u, s2 = 0u;
    for (size_t i = 0; i < len; i++) {
        s1 = (s1 + buf[i]) % 65521u;
        s2 = (s2 + s1) % 65521u;
    }
    return (s2 << 16) | s1;
}

static void put_u16_be(uint8_t *p, uint16_t v) { p[0] = (uint8_t)(v >> 8); p[1] = (uint8_t)(v & 0xFF); }
static void put_u32_be(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v >> 24); p[1] = (uint8_t)(v >> 16);
    p[2] = (uint8_t)(v >> 8);  p[3] = (uint8_t)(v & 0xFF);
}
static void put_u16_le(uint8_t *p, uint16_t v) { p[0] = (uint8_t)(v & 0xFF); p[1] = (uint8_t)(v >> 8); }
static void put_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFF);         p[1] = (uint8_t)((v >> 8) & 0xFF);
    p[2] = (uint8_t)((v >> 16) & 0xFF); p[3] = (uint8_t)(v >> 24);
}

typedef struct {
    uint8_t *data;
    size_t   len;
    size_t   cap;
} ByteVec;

static void bvec_push(ByteVec *v, uint8_t b) {
    if (v->len + 1 > v->cap) {
        v->cap = v->cap ? v->cap * 2 : 1024;
        v->data = (uint8_t*)realloc(v->data, v->cap);
    }
    v->data[v->len++] = b;
}

static void bvec_append(ByteVec *v, const void *src, size_t n) {
    if (v->len + n > v->cap) {
        while (v->cap < v->len + n) v->cap = v->cap ? v->cap * 2 : 1024;
        v->data = (uint8_t*)realloc(v->data, v->cap);
    }
    memcpy(v->data + v->len, src, n);
    v->len += n;
}

static void png_append_chunk(ByteVec *v, const char tag[4], const uint8_t *payload, uint32_t plen) {
    uint8_t hdr[8];
    put_u32_be(hdr, plen);
    memcpy(hdr + 4, tag, 4);
    bvec_append(v, hdr, 8);
    if (plen > 0) bvec_append(v, payload, plen);
    uint32_t c = img_crc32((const uint8_t*)tag, 4);
    /* Recompute over tag+payload together cleanly */
    uint8_t *tmp = (uint8_t*)malloc(4u + plen);
    memcpy(tmp, tag, 4);
    if (plen > 0) memcpy(tmp + 4, payload, plen);
    c = img_crc32(tmp, 4u + plen);
    free(tmp);
    uint8_t crc_be[4];
    put_u32_be(crc_be, c);
    bvec_append(v, crc_be, 4);
}

/* LSB-first DEFLATE bit writer for synthetic Fixed (BTYPE=1) & Dynamic (BTYPE=2) streams */
typedef struct {
    ByteVec *out;
    uint32_t bitbuf;
    int      nbits;
} LsbBitWr;

static void lsb_write(LsbBitWr *bw, uint32_t bits, int count) {
    bw->bitbuf |= (bits << bw->nbits);
    bw->nbits  += count;
    while (bw->nbits >= 8) {
        bvec_push(bw->out, (uint8_t)(bw->bitbuf & 0xFFu));
        bw->bitbuf >>= 8;
        bw->nbits -= 8;
    }
}

static uint32_t rev_bits(uint32_t val, int len) {
    uint32_t r = 0;
    for (int i = 0; i < len; i++) {
        r = (r << 1) | (val & 1u);
        val >>= 1;
    }
    return r;
}

static void write_fixed_huff_lit(LsbBitWr *bw, int sym) {
    if (sym <= 143) {
        lsb_write(bw, rev_bits((uint32_t)(0x30 + sym), 8), 8);
    } else if (sym <= 255) {
        lsb_write(bw, rev_bits((uint32_t)(0x190 + (sym - 144)), 9), 9);
    } else if (sym <= 279) {
        lsb_write(bw, rev_bits((uint32_t)(sym - 256), 7), 7);
    } else {
        lsb_write(bw, rev_bits((uint32_t)(0xC0 + (sym - 280)), 8), 8);
    }
}

static uint8_t paeth_pred(int a, int b, int c) {
    int p = a + b - c;
    int pa = abs(p - a), pb = abs(p - b), pc = abs(p - c);
    if (pa <= pb && pa <= pc) return (uint8_t)a;
    if (pb <= pc) return (uint8_t)b;
    return (uint8_t)c;
}

static void build_png_from_zlib(int w, int h, int color_type, const uint8_t *zlib_stream, size_t zlen, ByteVec *out_png) {
    static const uint8_t sig[8] = { 137, 80, 78, 71, 13, 10, 26, 10 };
    bvec_append(out_png, sig, 8);
    uint8_t ihdr[13];
    put_u32_be(ihdr + 0, (uint32_t)w);
    put_u32_be(ihdr + 4, (uint32_t)h);
    ihdr[8] = 8;
    ihdr[9] = (uint8_t)color_type;
    ihdr[10] = 0; ihdr[11] = 0; ihdr[12] = 0;
    png_append_chunk(out_png, "IHDR", ihdr, 13);
    png_append_chunk(out_png, "IDAT", zlib_stream, (uint32_t)zlen);
    png_append_chunk(out_png, "IEND", NULL, 0);
}

/* Minimal MSB-first JPEG Baseline writer for SOF0 4:4:4 and 4:2:0 + 0xFF 0x00 byte-stuffing */
typedef struct {
    ByteVec *out;
    uint32_t bitbuf;
    int      nbits;
    int      saw_stuff_0xff;
} JpgBitWr;

static void jpg_emit_byte(JpgBitWr *jw, uint8_t b) {
    bvec_push(jw->out, b);
    if (b == 0xFF) {
        bvec_push(jw->out, 0x00);
        jw->saw_stuff_0xff = 1;
    }
}

static void jpg_write_bits(JpgBitWr *jw, uint32_t bits, int count) {
    for (int i = count - 1; i >= 0; i--) {
        jw->bitbuf = (jw->bitbuf << 1) | ((bits >> i) & 1u);
        jw->nbits++;
        if (jw->nbits == 8) {
            jpg_emit_byte(jw, (uint8_t)(jw->bitbuf & 0xFFu));
            jw->bitbuf = 0;
            jw->nbits  = 0;
        }
    }
}

static void jpg_flush_bits(JpgBitWr *jw) {
    if (jw->nbits > 0) {
        int pad = 8 - jw->nbits;
        jpg_write_bits(jw, (1u << pad) - 1u, pad);
    }
}

typedef struct {
    uint16_t code[256];
    uint8_t  len[256];
} JpgEncHuff;

static void jpg_build_enc_huff(const uint8_t bits[16], const uint8_t *vals, JpgEncHuff *eh) {
    memset(eh, 0, sizeof(*eh));
    uint32_t code = 0;
    int idx = 0;
    for (int b = 0; b < 16; b++) {
        for (int k = 0; k < bits[b]; k++) {
            uint8_t s = vals[idx++];
            eh->code[s] = (uint16_t)code;
            eh->len[s]  = (uint8_t)(b + 1);
            code++;
        }
        code <<= 1;
    }
}

static int jpg_cat_mag(int val, int *out_bits) {
    if (val == 0) { *out_bits = 0; return 0; }
    int av = val < 0 ? -val : val;
    int s = 0;
    while ((1 << s) <= av) s++;
    *out_bits = (val > 0) ? val : (val + ((1 << s) - 1));
    return s;
}

static void jpg_fdct_block(const float block[64], int qstep, int coef[64]) {
    static const double PI = 3.14159265358979323846;
    for (int v = 0; v < 8; v++) {
        double cv = (v == 0) ? (1.0 / sqrt(2.0)) : 1.0;
        for (int u = 0; u < 8; u++) {
            double cu = (u == 0) ? (1.0 / sqrt(2.0)) : 1.0;
            double sum = 0.0;
            for (int y = 0; y < 8; y++) {
                for (int x = 0; x < 8; x++) {
                    double s = (double)block[y * 8 + x] - 128.0;
                    sum += s * cos(((2 * x + 1) * u * PI) / 16.0) * cos(((2 * y + 1) * v * PI) / 16.0);
                }
            }
            double d = 0.25 * cu * cv * sum;
            coef[v * 8 + u] = (int)llround(d / (double)qstep);
        }
    }
}

static void jpg_encode_block(JpgBitWr *jw, const int coef[64], int *prev_dc,
                             const JpgEncHuff *dc_h, const JpgEncHuff *ac_h) {
    static const uint8_t zz[64] = {
         0,  1,  8, 16,  9,  2,  3, 10,
        17, 24, 32, 25, 18, 11,  4,  5,
        12, 19, 26, 33, 40, 48, 41, 34,
        27, 20, 13,  6,  7, 14, 21, 28,
        35, 42, 49, 56, 57, 50, 43, 36,
        29, 22, 15, 23, 30, 37, 44, 51,
        58, 59, 52, 45, 38, 31, 39, 46,
        53, 60, 61, 54, 47, 55, 62, 63
    };
    int dc_diff = coef[0] - *prev_dc;
    *prev_dc = coef[0];
    int dbits = 0, dcat = jpg_cat_mag(dc_diff, &dbits);
    jpg_write_bits(jw, dc_h->code[dcat], dc_h->len[dcat]);
    if (dcat > 0) jpg_write_bits(jw, (uint32_t)dbits, dcat);

    int last_nz = 0;
    for (int k = 63; k >= 1; k--) {
        if (coef[zz[k]] != 0) { last_nz = k; break; }
    }
    int zrun = 0;
    for (int k = 1; k <= last_nz; k++) {
        int val = coef[zz[k]];
        if (val == 0) {
            zrun++;
            continue;
        }
        while (zrun >= 16) {
            jpg_write_bits(jw, ac_h->code[0xF0], ac_h->len[0xF0]);
            zrun -= 16;
        }
        int abits = 0, acat = jpg_cat_mag(val, &abits);
        uint8_t rs = (uint8_t)((zrun << 4) | acat);
        jpg_write_bits(jw, ac_h->code[rs], ac_h->len[rs]);
        jpg_write_bits(jw, (uint32_t)abits, acat);
        zrun = 0;
    }
    if (last_nz < 63) jpg_write_bits(jw, ac_h->code[0x00], ac_h->len[0x00]);
}

/* Builds a complete Baseline SOF0 JPEG (subsample_420=0 -> 4:4:4, subsample_420=1 -> 4:2:0) */
static void build_test_baseline_jpeg(const TkmImage *img, int subsample_420, int qstep,
                                     ByteVec *out_jpg, int *out_saw_stuff) {
    /* Full standard ITU-T T.81 Luminance DC + AC tables (used for all components for clean self-test) */
    static const uint8_t dc_bits[16] = { 0,1,5,1,1,1,1,1,1,0,0,0,0,0,0,0 };
    static const uint8_t dc_vals[12] = { 0,1,2,3,4,5,6,7,8,9,10,11 };
    static const uint8_t ac_bits[16] = { 0,2,1,3,3,2,4,3,5,5,4,4,0,0,1,125 };
    static const uint8_t ac_vals[162] = {
        0x01,0x02,0x03,0x00,0x04,0x11,0x05,0x12,0x21,0x31,0x41,0x06,0x13,0x51,0x61,0x07,
        0x22,0x71,0x14,0x32,0x81,0x91,0xa1,0x08,0x23,0x42,0xb1,0xc1,0x15,0x52,0xd1,0xf0,
        0x24,0x33,0x62,0x72,0x82,0x09,0x0a,0x16,0x17,0x18,0x19,0x1a,0x25,0x26,0x27,0x28,
        0x29,0x2a,0x34,0x35,0x36,0x37,0x38,0x39,0x3a,0x43,0x44,0x45,0x46,0x47,0x48,0x49,
        0x4a,0x53,0x54,0x55,0x56,0x57,0x58,0x59,0x5a,0x63,0x64,0x65,0x66,0x67,0x68,0x69,
        0x6a,0x73,0x74,0x75,0x76,0x77,0x78,0x79,0x7a,0x83,0x84,0x85,0x86,0x87,0x88,0x89,
        0x8a,0x92,0x93,0x94,0x95,0x96,0x97,0x98,0x99,0x9a,0xa2,0xa3,0xa4,0xa5,0xa6,0xa7,
        0xa8,0xa9,0xaa,0xb2,0xb3,0xb4,0xb5,0xb6,0xb7,0xb8,0xb9,0xba,0xc2,0xc3,0xc4,0xc5,
        0xc6,0xc7,0xc8,0xc9,0xca,0xd2,0xd3,0xd4,0xd5,0xd6,0xd7,0xd8,0xd9,0xda,0xe1,0xe2,
        0xe3,0xe4,0xe5,0xe6,0xe7,0xe8,0xe9,0xea,0xf1,0xf2,0xf3,0xf4,0xf5,0xf6,0xf7,0xf8,
        0xf9,0xfa
    };
    JpgEncHuff dc_h, ac_h;
    jpg_build_enc_huff(dc_bits, dc_vals, &dc_h);
    jpg_build_enc_huff(ac_bits, ac_vals, &ac_h);

    /* SOI */
    bvec_push(out_jpg, 0xFF); bvec_push(out_jpg, 0xD8);
    /* DQT (table 0, uniform qstep) */
    uint8_t dqt[69];
    dqt[0] = 0xFF; dqt[1] = 0xDB;
    put_u16_be(dqt + 2, 67);
    dqt[4] = 0;
    for (int i = 0; i < 64; i++) dqt[5 + i] = (uint8_t)qstep;
    bvec_append(out_jpg, dqt, sizeof(dqt));

    /* SOF0 */
    uint8_t sof0[19];
    sof0[0] = 0xFF; sof0[1] = 0xC0;
    put_u16_be(sof0 + 2, 17);
    sof0[4] = 8;
    put_u16_be(sof0 + 5, (uint16_t)img->height);
    put_u16_be(sof0 + 7, (uint16_t)img->width);
    sof0[9] = 3;
    sof0[10] = 1; sof0[11] = subsample_420 ? 0x22 : 0x11; sof0[12] = 0;
    sof0[13] = 2; sof0[14] = 0x11; sof0[15] = 0;
    sof0[16] = 3; sof0[17] = 0x11; sof0[18] = 0;
    bvec_append(out_jpg, sof0, sizeof(sof0));

    /* DHT DC0 & AC0 */
    uint8_t dht_dc[4 + 1 + 16 + 12];
    dht_dc[0] = 0xFF; dht_dc[1] = 0xC4;
    put_u16_be(dht_dc + 2, 2 + 1 + 16 + 12);
    dht_dc[4] = 0x00;
    memcpy(dht_dc + 5, dc_bits, 16);
    memcpy(dht_dc + 21, dc_vals, 12);
    bvec_append(out_jpg, dht_dc, sizeof(dht_dc));

    uint8_t dht_ac[4 + 1 + 16 + 162];
    dht_ac[0] = 0xFF; dht_ac[1] = 0xC4;
    put_u16_be(dht_ac + 2, 2 + 1 + 16 + 162);
    dht_ac[4] = 0x10;
    memcpy(dht_ac + 5, ac_bits, 16);
    memcpy(dht_ac + 21, ac_vals, 162);
    bvec_append(out_jpg, dht_ac, sizeof(dht_ac));

    /* SOS */
    uint8_t sos[14] = { 0xFF, 0xDA, 0x00, 12, 3, 1, 0x00, 2, 0x00, 3, 0x00, 0, 63, 0 };
    bvec_append(out_jpg, sos, sizeof(sos));

    /* Convert RGB to YCbCr planes */
    int W = img->width, H = img->height;
    float *Y  = (float*)malloc((size_t)W * H * sizeof(float));
    float *Cb = (float*)malloc((size_t)W * H * sizeof(float));
    float *Cr = (float*)malloc((size_t)W * H * sizeof(float));
    for (int i = 0; i < W * H; i++) {
        float r = (float)img->pixels[i * 3 + 0];
        float g = (float)img->pixels[i * 3 + 1];
        float b = (float)img->pixels[i * 3 + 2];
        Y[i]  =  0.299f * r + 0.587f * g + 0.114f * b;
        Cb[i] = -0.168736f * r - 0.331264f * g + 0.5f * b + 128.0f;
        Cr[i] =  0.5f * r - 0.418688f * g - 0.081312f * b + 128.0f;
    }

    JpgBitWr jw = { out_jpg, 0, 0, 0 };
    int prev_dc[3] = { 0, 0, 0 };
    int mcu_w = subsample_420 ? 16 : 8;
    int mcu_h = subsample_420 ? 16 : 8;
    for (int my = 0; my < H; my += mcu_h) {
        for (int mx = 0; mx < W; mx += mcu_w) {
            int blocks_y = subsample_420 ? 2 : 1;
            int blocks_x = subsample_420 ? 2 : 1;
            for (int by = 0; by < blocks_y; by++) {
                for (int bx = 0; bx < blocks_x; bx++) {
                    float blk[64];
                    int coef[64];
                    for (int py = 0; py < 8; py++) {
                        int sy = my + by * 8 + py; if (sy >= H) sy = H - 1;
                        for (int px = 0; px < 8; px++) {
                            int sx = mx + bx * 8 + px; if (sx >= W) sx = W - 1;
                            blk[py * 8 + px] = Y[sy * W + sx];
                        }
                    }
                    jpg_fdct_block(blk, qstep, coef);
                    jpg_encode_block(&jw, coef, &prev_dc[0], &dc_h, &ac_h);
                }
            }
            /* Cb, Cr */
            const float *planes[2] = { Cb, Cr };
            for (int c = 0; c < 2; c++) {
                float blk[64];
                int coef[64];
                for (int py = 0; py < 8; py++) {
                    for (int px = 0; px < 8; px++) {
                        if (subsample_420) {
                            int sy0 = my + py * 2;     if (sy0 >= H) sy0 = H - 1;
                            int sy1 = my + py * 2 + 1; if (sy1 >= H) sy1 = H - 1;
                            int sx0 = mx + px * 2;     if (sx0 >= W) sx0 = W - 1;
                            int sx1 = mx + px * 2 + 1; if (sx1 >= W) sx1 = W - 1;
                            blk[py * 8 + px] = 0.25f * (planes[c][sy0 * W + sx0] + planes[c][sy0 * W + sx1] +
                                                        planes[c][sy1 * W + sx0] + planes[c][sy1 * W + sx1]);
                        } else {
                            int sy = my + py; if (sy >= H) sy = H - 1;
                            int sx = mx + px; if (sx >= W) sx = W - 1;
                            blk[py * 8 + px] = planes[c][sy * W + sx];
                        }
                    }
                }
                jpg_fdct_block(blk, qstep, coef);
                jpg_encode_block(&jw, coef, &prev_dc[1 + c], &dc_h, &ac_h);
            }
        }
    }
    jpg_flush_bits(&jw);
    if (out_saw_stuff) *out_saw_stuff = jw.saw_stuff_0xff;
    bvec_push(out_jpg, 0xFF); bvec_push(out_jpg, 0xD9); /* EOI */
    free(Y); free(Cb); free(Cr);
}

int tkm_run_image_audit(int verbose) {
    printf("=========================================================================================\n");
    printf("  PURE-C IMAGE CODEC AUDIT (PNG DEFLATE+FILTERS, BASELINE JPEG SOF0, BMP, PPM, SMOLVLM) \n");
    printf("=========================================================================================\n");
    int fails = 0;

    /* 1. Binary PPM P6 + PGM P5 + save_ppm roundtrip */
    {
        const int W = 7, H = 5;
        TkmImage src = { W, H, 3, (uint8_t*)malloc((size_t)W * H * 3) };
        for (int i = 0; i < W * H * 3; i++) src.pixels[i] = (uint8_t)((i * 37 + 11) & 0xFF);
        const char *ppm_path = "tkm_audit_tmp.ppm";
        int wok = tkm_image_save_ppm(ppm_path, &src);
        TkmImage dec = {0};
        int rok = tkm_image_load_file(ppm_path, &dec);
        remove(ppm_path);
        int eq = wok && rok && dec.width == W && dec.height == H &&
                 memcmp(dec.pixels, src.pixels, (size_t)W * H * 3) == 0;
        tkm_image_free(&src);
        tkm_image_free(&dec);

        /* PGM P5 grayscale -> 3ch RGB expansion */
        uint8_t pgm[128];
        int hdr = snprintf((char*)pgm, sizeof(pgm), "P5\n4 3\n255\n");
        for (int i = 0; i < 12; i++) pgm[hdr + i] = (uint8_t)(i * 19 + 5);
        TkmImage gdec = {0};
        int gok = tkm_image_load_memory(pgm, (size_t)hdr + 12u, &gdec);
        int geq = gok && gdec.width == 4 && gdec.height == 3 && gdec.pixels[0] == 5 &&
                  gdec.pixels[1] == 5 && gdec.pixels[2] == 5 && gdec.pixels[35] == (uint8_t)(11 * 19 + 5);
        tkm_image_free(&gdec);
        if (!eq || !geq) {
            printf("  [Image PPM/PGM FAIL] ppm_eq=%d pgm_eq=%d\n", eq, geq);
            fails++;
        } else if (verbose) {
            printf("  [Image PPM/PGM PASS] P6 roundtrip (7x5) + P5->RGB expansion exact\n");
        }
    }

    /* 2. BMP 24-bit bottom-up & 32-bit top-down */
    {
        /* 24-bit bottom-up 3x2 (stride = 12 bytes with 3-byte row pad) */
        uint8_t bmp24[54 + 24] = {0};
        bmp24[0] = 'B'; bmp24[1] = 'M';
        put_u32_le(bmp24 + 2, sizeof(bmp24));
        put_u32_le(bmp24 + 10, 54);
        put_u32_le(bmp24 + 14, 40);
        put_u32_le(bmp24 + 18, 3);
        put_u32_le(bmp24 + 22, 2);
        put_u16_le(bmp24 + 26, 1);
        put_u16_le(bmp24 + 28, 24);
        /* Bottom row (y=1): pixel (0,1) BGR = (10,20,30) -> RGB (30,20,10) */
        bmp24[54 + 0] = 10; bmp24[54 + 1] = 20; bmp24[54 + 2] = 30;
        /* Top row (y=0): pixel (2,0) BGR = (40,50,60) -> RGB (60,50,40) */
        bmp24[54 + 12 + 6] = 40; bmp24[54 + 12 + 7] = 50; bmp24[54 + 12 + 8] = 60;
        TkmImage b1 = {0};
        int ok1 = tkm_image_load_memory(bmp24, sizeof(bmp24), &b1);
        int match1 = ok1 && b1.width == 3 && b1.height == 2 &&
                     b1.pixels[1 * 9 + 0] == 30 && b1.pixels[1 * 9 + 1] == 20 && b1.pixels[1 * 9 + 2] == 10 &&
                     b1.pixels[0 * 9 + 6] == 60 && b1.pixels[0 * 9 + 7] == 50 && b1.pixels[0 * 9 + 8] == 40;
        tkm_image_free(&b1);

        /* 32-bit top-down (biHeight = -2) 2x2 */
        uint8_t bmp32[54 + 16] = {0};
        bmp32[0] = 'B'; bmp32[1] = 'M';
        put_u32_le(bmp32 + 2, sizeof(bmp32));
        put_u32_le(bmp32 + 10, 54);
        put_u32_le(bmp32 + 14, 40);
        put_u32_le(bmp32 + 18, 2);
        put_u32_le(bmp32 + 22, (uint32_t)(-2));
        put_u16_le(bmp32 + 26, 1);
        put_u16_le(bmp32 + 28, 32);
        bmp32[54 + 0] = 77; bmp32[54 + 1] = 88; bmp32[54 + 2] = 99; bmp32[54 + 3] = 255;
        TkmImage b2 = {0};
        int ok2 = tkm_image_load_memory(bmp32, sizeof(bmp32), &b2);
        int match2 = ok2 && b2.width == 2 && b2.height == 2 &&
                     b2.pixels[0] == 99 && b2.pixels[1] == 88 && b2.pixels[2] == 77;
        tkm_image_free(&b2);
        if (!match1 || !match2) {
            printf("  [Image BMP FAIL] 24b=%d 32b_topdown=%d\n", match1, match2);
            fails++;
        } else if (verbose) {
            printf("  [Image BMP PASS] 24-bit bottom-up + 32-bit top-down BGRA decoded bit-exact\n");
        }
    }

    /* 3. PNG save_png roundtrip + Fixed Huffman All-5-Filter PNG + Dynamic Huffman PNG */
    {
        /* 3A. Lossless save_png -> load_file roundtrip */
        const int W = 13, H = 9;
        TkmImage src = { W, H, 3, (uint8_t*)malloc((size_t)W * H * 3) };
        for (int y = 0; y < H; y++) {
            for (int x = 0; x < W; x++) {
                src.pixels[(y * W + x) * 3 + 0] = (uint8_t)(x * 19 + y * 7);
                src.pixels[(y * W + x) * 3 + 1] = (uint8_t)(255 - x * 13 + y * 11);
                src.pixels[(y * W + x) * 3 + 2] = (uint8_t)((x ^ y) * 23 + 31);
            }
        }
        const char *png_path = "tkm_audit_tmp.png";
        int sok = tkm_image_save_png(png_path, &src);
        TkmImage dec = {0};
        int lok = tkm_image_load_file(png_path, &dec);
        remove(png_path);
        int png_rt = sok && lok && dec.width == W && dec.height == H &&
                     memcmp(dec.pixels, src.pixels, (size_t)W * H * 3) == 0;
        tkm_image_free(&src);
        tkm_image_free(&dec);

        /* 3B. Fixed Huffman (BTYPE=1) PNG exercising ALL 5 scanline filters (None, Sub, Up, Avg, Paeth) */
        const int FW = 5, FH = 5;
        uint8_t raw_rgb[5 * 5 * 3];
        for (int i = 0; i < FW * FH * 3; i++) raw_rgb[i] = (uint8_t)((i * 29 + 17) & 0xFF);
        uint8_t scan[5 * (1 + 5 * 3)];
        for (int y = 0; y < FH; y++) {
            int ftype = y; /* 0=None, 1=Sub, 2=Up, 3=Avg, 4=Paeth */
            uint8_t *row_out = scan + y * (1 + FW * 3);
            row_out[0] = (uint8_t)ftype;
            const uint8_t *cur  = raw_rgb + y * FW * 3;
            const uint8_t *prev = (y > 0) ? (raw_rgb + (y - 1) * FW * 3) : NULL;
            for (int x = 0; x < FW * 3; x++) {
                int a = (x >= 3) ? cur[x - 3] : 0;
                int b = prev ? prev[x] : 0;
                int c = (prev && x >= 3) ? prev[x - 3] : 0;
                uint8_t pred = 0;
                if (ftype == 1) pred = (uint8_t)a;
                else if (ftype == 2) pred = (uint8_t)b;
                else if (ftype == 3) pred = (uint8_t)((a + b) >> 1);
                else if (ftype == 4) pred = paeth_pred(a, b, c);
                row_out[1 + x] = (uint8_t)(cur[x] - pred);
            }
        }
        ByteVec zfix = {0};
        bvec_push(&zfix, 0x78); bvec_push(&zfix, 0x9C);
        LsbBitWr bw = { &zfix, 0, 0 };
        lsb_write(&bw, 1, 1); /* BFINAL=1 */
        lsb_write(&bw, 1, 2); /* BTYPE=01 Fixed Huffman */
        for (size_t i = 0; i < sizeof(scan); i++) write_fixed_huff_lit(&bw, scan[i]);
        write_fixed_huff_lit(&bw, 256); /* EOB */
        if (bw.nbits > 0) { bvec_push(&zfix, (uint8_t)(bw.bitbuf & 0xFFu)); }
        uint32_t adl = img_adler32(scan, sizeof(scan));
        uint8_t adl_be[4]; put_u32_be(adl_be, adl);
        bvec_append(&zfix, adl_be, 4);
        ByteVec png_fix = {0};
        build_png_from_zlib(FW, FH, 2, zfix.data, zfix.len, &png_fix);
        TkmImage dfix = {0};
        int fix_ok = tkm_image_load_memory(png_fix.data, png_fix.len, &dfix);
        int fix_eq = fix_ok && dfix.width == FW && dfix.height == FH &&
                     memcmp(dfix.pixels, raw_rgb, sizeof(raw_rgb)) == 0;
        free(zfix.data); free(png_fix.data); tkm_image_free(&dfix);

        /* 3C. Dynamic Huffman (BTYPE=2) PNG with LZ77 back-reference (<len=3, dist=3> repeating RGB triplet!) */
        const int DW = 4, DH = 1;
        uint8_t dyn_raw[1 + 12] = { 0, 12, 34, 56, 12, 34, 56, 12, 34, 56, 12, 34, 56 };
        /* Symbols emitted: 0, 12, 34, 56, <len=9 (sym 263), dist=3 (sym 2)>, EOB (256)
           Lit/Len alphabet up to 264 (HLIT = 264 - 257 = 7): symbols with code length:
           0 -> len 2 (code 00), 12 -> len 3 (code 100), 34 -> len 3 (code 101),
           56 -> len 3 (code 110), 256 -> len 3 (code 111), 263 (len=9) -> len 2 (code 01).
           Dist alphabet size 3 (HDIST = 3 - 1 = 2): sym 2 -> len 1 (code 0).
           Code-length RLE over 264 + 3 = 267 entries using cl symbols:
           cl 0..3: sym 1..3 (len 1..3), sym 16,17,18 for zero runs!
           Wait even simpler: HCLEN=19, write cl_order[0..4]={16,17,18,0,8}, etc. Give CL syms:
           CL 2 -> len 2 (code 00), CL 3 -> len 2 (code 01), CL 18 (zero run 11..138) -> len 1 (code 1)! */
        ByteVec zdyn = {0};
        bvec_push(&zdyn, 0x78); bvec_push(&zdyn, 0x9C);
        LsbBitWr dbw = { &zdyn, 0, 0 };
        lsb_write(&dbw, 1, 1); /* BFINAL=1 */
        lsb_write(&dbw, 2, 2); /* BTYPE=10 Dynamic Huffman */
        lsb_write(&dbw, 264 - 257, 5); /* HLIT: 264 lit/len codes (0..263) */
        lsb_write(&dbw, 3 - 1, 5);     /* HDIST: 3 dist codes (0..2) */
        /* cl_order: 16,17,18, 0, 8,7,9,6,10,5,11,4,12,3,13,2,14,1,15 -> to reach idx 15 ('2'), send 16 entries (HCLEN=16-4=12) */
        lsb_write(&dbw, 16 - 4, 4);    /* HCLEN = 12 (16 entries) */
        /* Assign CL lengths:
           sym 1 (used for dist 2 len=1): len 2 -> code 00
           sym 2 (used for lit len=2):    len 3 -> code 100
           sym 3 (used for lit len=3):    len 3 -> code 101
           sym 17 (zeros 3..10):          len 3 -> code 110
           sym 18 (zeros 11..138):        len 2 -> code 01
           Canonical codes check (lengths: 1->2, 18->2, 2->3, 3->3, 17->3 -> Kraft sum: 2*(1/4) + 3*(1/8) = 7/8 <= 1? Wait MUST equal 1! Make sym 1->len 2, 18->len 2, 2->len 2, 3->len 3, 17->len 3 => 3/4 + 2/8 = 1.0 exact!) */
        /* Check canonical assignment for (1:2, 2:2, 18:2, 3:3, 17:3):
           len 2: 1->00, 2->01, 18->10; next=11<<1=110
           len 3: 3->110, 17->111. All codes exact Kraft=1! */
        const uint8_t cl_lens[16] = {
            0, /*0:16*/ 3, /*1:17*/ 2, /*2:18*/ 0, /*3:0*/
            0, /*4:8*/  0, /*5:7*/  0, /*6:9*/  0, /*7:6*/
            0, /*8:10*/ 0, /*9:5*/  0, /*10:11*/0, /*11:4*/
            0, /*12:12*/3, /*13:3*/ 0, /*14:13*/2  /*15:2*/
            /* wait symbol 1 is at idx 17! Use HCLEN=15 (19 entries) */
        };
        (void)cl_lens;
        free(zdyn.data); zdyn.data = NULL; zdyn.len = zdyn.cap = 0;
        dbw.bitbuf = 0; dbw.nbits = 0;
        bvec_push(&zdyn, 0x78); bvec_push(&zdyn, 0x9C);
        lsb_write(&dbw, 1, 1); lsb_write(&dbw, 2, 2);
        lsb_write(&dbw, 264 - 257, 5);
        lsb_write(&dbw, 3 - 1, 5);
        lsb_write(&dbw, 19 - 4, 4); /* HCLEN = 15 (all 19 cl_order entries) */
        /* cl_order: {16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15} */
        const uint8_t cl19[19] = { 0, 3, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 0, 2, 0, 2, 0 };
        for (int i = 0; i < 19; i++) lsb_write(&dbw, cl19[i], 3);
        /* CL encode helper codes (reversed for LSB write):
           sym 1  (len 2, 00): rev 00 (0)
           sym 2  (len 2, 01): rev 10 (2)
           sym 18 (len 2, 10): rev 01 (1)
           sym 3  (len 3, 110): rev 011 (3)
           sym 17 (len 3, 111): rev 111 (7) */
        /* Emit 264 lit/len code lengths:
           0 -> 2; 1..11 (11 zeros) -> 18,0; 12 -> 3; 13..33 (21 zeros) -> 18,10;
           34 -> 3; 35..55 (21 zeros) -> 18,10; 56 -> 3; 57..194 (138 zeros) -> 18,127;
           195..255 (61 zeros) -> 18,50; 256 -> 3; 257..262 (6 zeros) -> 17,3; 263 -> 2 */
        lsb_write(&dbw, 2, 2);                       /* sym 0: len 2 */
        lsb_write(&dbw, 1, 2); lsb_write(&dbw, 0, 7);/* 11 zeros (1..11) */
        lsb_write(&dbw, 3, 3);                       /* sym 12: len 3 */
        lsb_write(&dbw, 1, 2); lsb_write(&dbw, 10, 7);/* 21 zeros (13..33) */
        lsb_write(&dbw, 3, 3);                       /* sym 34: len 3 */
        lsb_write(&dbw, 1, 2); lsb_write(&dbw, 10, 7);/* 21 zeros (35..55) */
        lsb_write(&dbw, 3, 3);                       /* sym 56: len 3 */
        lsb_write(&dbw, 1, 2); lsb_write(&dbw, 127, 7);/* 138 zeros (57..194) */
        lsb_write(&dbw, 1, 2); lsb_write(&dbw, 50, 7); /* 61 zeros (195..255) */
        lsb_write(&dbw, 3, 3);                       /* sym 256 (EOB): len 3 */
        lsb_write(&dbw, 7, 3); lsb_write(&dbw, 3, 3);/* 6 zeros (257..262) */
        lsb_write(&dbw, 2, 2);                       /* sym 263 (len=9): len 2 */
        /* Emit 3 dist code lengths: 0,1 -> 0; 2 -> 1 */
        /* Wait: CL doesn't have symbol 0! No problem: reuse sym 17 with count=3? No need, just put sym 0->len 2? Or simpler HDIST=1? No dist=3 uses code 2. Put zeros length=17? Wait 0,0,1 needs zeros(2) -> sym 17 only encodes >=3!
           Wait: make dist 0->1, dist 1->0? Or make dist alphabet include 0,1,2 -> wait just make CL sym 0 exist!
           Look: give CL sym 0 len 3, and shift 17->no need:
           CL lengths: 0:3, 2:2, 3:3, 17:3, 18:2? Let's check Kraft: 2*(1/4) + 3*(1/8) = 7/8, wait assign CL 18->2, 1->2, 2->3, 3->3, 0->3, 17->4? Even better:
           Wait: why not emit dist=1 (back-reference distance=1 if we copy a single byte, or assign dist0=2, dist1=2, dist2=1)? Kraft for (1,2,2) = 1/2 + 1/4 + 1/4 = 1.0! And uses ONLY CL syms 1 and 2!! Zero CL 0 needed!! */
        /* Wait: HDIST=3: lengths [2, 2, 1]: dist 2 -> code 0 (len 1), dist 0 -> code 10 (len 2), dist 1 -> code 11 (len 2)! Uses CL syms 2, 2, 1! */
        lsb_write(&dbw, 2, 2); /* dist 0: len 2 */
        lsb_write(&dbw, 2, 2); /* dist 1: len 2 */
        lsb_write(&dbw, 0, 2); /* dist 2: len 1 (sym 1 = rev 0) */
        /* Lit/Len canonical codes:
           len 2: sym 0 -> 00 (rev 0), sym 263 -> 01 (rev 2); next=10<<1=100
           len 3: sym 12 -> 100 (rev 1), sym 34 -> 101 (rev 5), sym 56 -> 110 (rev 3), sym 256 -> 111 (rev 7) */
        lsb_write(&dbw, 0, 2); /* lit 0 (filter None) */
        lsb_write(&dbw, 1, 3); /* lit 12 */
        lsb_write(&dbw, 5, 3); /* lit 34 */
        lsb_write(&dbw, 3, 3); /* lit 56 */
        lsb_write(&dbw, 2, 2); /* sym 263 (len = 9) */
        lsb_write(&dbw, 0, 1); /* dist 2 -> distance 3 */
        lsb_write(&dbw, 7, 3); /* EOB (256) */
        if (dbw.nbits > 0) bvec_push(&zdyn, (uint8_t)(dbw.bitbuf & 0xFFu));
        uint32_t adl_d = img_adler32(dyn_raw, sizeof(dyn_raw));
        uint8_t adl_dbe[4]; put_u32_be(adl_dbe, adl_d);
        bvec_append(&zdyn, adl_dbe, 4);
        ByteVec png_dyn = {0};
        build_png_from_zlib(DW, DH, 2, zdyn.data, zdyn.len, &png_dyn);
        TkmImage ddyn = {0};
        int dyn_ok = tkm_image_load_memory(png_dyn.data, png_dyn.len, &ddyn);
        int dyn_eq = dyn_ok && ddyn.width == DW && ddyn.height == DH &&
                     memcmp(ddyn.pixels, dyn_raw + 1, 12) == 0;
        free(zdyn.data); free(png_dyn.data); tkm_image_free(&ddyn);

        if (!png_rt || !fix_eq || !dyn_eq) {
            printf("  [Image PNG FAIL] roundtrip=%d fixed_5filters=%d dynamic_lz77=%d\n", png_rt, fix_eq, dyn_eq);
            fails++;
        } else if (verbose) {
            printf("  [Image PNG PASS] Lossless roundtrip + Fixed (5 filters) + Dynamic Huffman LZ77 exact\n");
        }
    }

    /* 4. Baseline JPEG SOF0 (4:4:4 & 4:2:0 + 0xFF 0x00 Byte-Stuffing) */
    {
        const int W = 16, H = 16;
        TkmImage ref = { W, H, 3, (uint8_t*)malloc((size_t)W * H * 3) };
        for (int y = 0; y < H; y++) {
            for (int x = 0; x < W; x++) {
                /* 8x8-aligned smooth quadrant gradients (continuous inside 2x2 chroma blocks + high DC jump -> 0xFF00 stuffing) */
                uint8_t r, g, b;
                if (y < 8 && x < 8) {
                    r = (uint8_t)(20 + (x + y) * 2);
                    g = (uint8_t)(35 + x * 2 + y);
                    b = (uint8_t)(50 + y * 2);
                } else if (y < 8 && x >= 8) {
                    r = (uint8_t)(235 - ((x - 8) + y) * 2);
                    g = (uint8_t)(220 - (x - 8) * 2);
                    b = (uint8_t)(195 - y * 2);
                } else if (y >= 8 && x < 8) {
                    r = (uint8_t)(45 + x * 2);
                    g = (uint8_t)(190 + (x + (y - 8)));
                    b = (uint8_t)(80 + (y - 8) * 2);
                } else {
                    r = (uint8_t)(210 - (x - 8) * 2);
                    g = (uint8_t)(70 + (y - 8) * 2);
                    b = (uint8_t)(180 - ((x - 8) + (y - 8)));
                }
                ref.pixels[(y * W + x) * 3 + 0] = r;
                ref.pixels[(y * W + x) * 3 + 1] = g;
                ref.pixels[(y * W + x) * 3 + 2] = b;
            }
        }
        ByteVec j444 = {0}, j420 = {0};
        int stuff444 = 0, stuff420 = 0;
        build_test_baseline_jpeg(&ref, 0, 2, &j444, &stuff444);
        build_test_baseline_jpeg(&ref, 1, 2, &j420, &stuff420);

        TkmImage d444 = {0}, d420 = {0};
        int ok444 = tkm_image_load_memory(j444.data, j444.len, &d444);
        int ok420 = tkm_image_load_memory(j420.data, j420.len, &d420);

        double mse444 = 0.0, mse420 = 0.0;
        if (ok444 && d444.width == W && d444.height == H) {
            for (int i = 0; i < W * H * 3; i++) {
                double d = (double)d444.pixels[i] - (double)ref.pixels[i];
                mse444 += d * d;
            }
            mse444 /= (double)(W * H * 3);
        } else mse444 = 1e9;
        if (ok420 && d420.width == W && d420.height == H) {
            for (int i = 0; i < W * H * 3; i++) {
                double d = (double)d420.pixels[i] - (double)ref.pixels[i];
                mse420 += d * d;
            }
            mse420 /= (double)(W * H * 3);
        } else mse420 = 1e9;

        double psnr444 = (mse444 > 0.0) ? (10.0 * log10(255.0 * 255.0 / mse444)) : 99.0;
        double psnr420 = (mse420 > 0.0) ? (10.0 * log10(255.0 * 255.0 / mse420)) : 99.0;
        if (!ok444 || !ok420 || (!stuff444 && !stuff420) || psnr444 < 38.0 || psnr420 < 35.0) {
            printf("  [Image JPEG FAIL] 444=(%d, PSNR=%.2f dB, stuff=%d) 420=(%d, PSNR=%.2f dB, stuff=%d)\n",
                   ok444, psnr444, stuff444, ok420, psnr420, stuff420);
            fails++;
        } else if (verbose) {
            printf("  [Image JPEG PASS] SOF0 4:4:4 (PSNR=%.2f dB, stuff=%d) & 4:2:0 (PSNR=%.2f dB, stuff=%d)\n",
                   psnr444, stuff444, psnr420, stuff420);
        }
        free(j444.data); free(j420.data);
        tkm_image_free(&d444); tkm_image_free(&d420); tkm_image_free(&ref);
    }

    /* 5. Base64 Data URI + Bilinear Resize + SmolVLM Preprocessing + Malformed Rejection */
    {
        /* Create a 4x4 PPM -> Base64 data URI */
        static const char b64t[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        uint8_t raw[64];
        int p0 = snprintf((char*)raw, sizeof(raw), "P6\n4 4\n255\n");
        /* Actually 4x4x3 = 48 bytes -> use larger buffer */
        uint8_t ppm_raw[128];
        p0 = snprintf((char*)ppm_raw, sizeof(ppm_raw), "P6\n4 4\n255\n");
        for (int i = 0; i < 48; i++) ppm_raw[p0 + i] = (uint8_t)(i * 5);
        size_t rlen = (size_t)p0 + 48u;
        char b64_uri[256] = "data:image/x-portable-pixmap;base64,";
        size_t wpos = strlen(b64_uri);
        for (size_t i = 0; i < rlen; i += 3) {
            uint32_t v = ((uint32_t)ppm_raw[i] << 16) |
                         ((i + 1 < rlen ? (uint32_t)ppm_raw[i + 1] : 0u) << 8) |
                         (i + 2 < rlen ? (uint32_t)ppm_raw[i + 2] : 0u);
            b64_uri[wpos++] = b64t[(v >> 18) & 63u];
            b64_uri[wpos++] = b64t[(v >> 12) & 63u];
            b64_uri[wpos++] = (i + 1 < rlen) ? b64t[(v >> 6) & 63u] : '=';
            b64_uri[wpos++] = (i + 2 < rlen) ? b64t[v & 63u] : '=';
        }
        b64_uri[wpos] = '\0';

        TkmImage bimg = {0};
        int bok = tkm_image_load_base64(b64_uri, wpos, &bimg);
        int beq = bok && bimg.width == 4 && bimg.height == 4 && memcmp(bimg.pixels, ppm_raw + p0, 48) == 0;

        /* Resize & SmolVLM preprocess (split=0 and split=1) */
        TkmImage rsz = {0};
        int rok = beq && tkm_image_resize_rgb(&bimg, 64, 32, &rsz) && rsz.width == 64 && rsz.height == 32;
        float *c0 = NULL, *c1 = NULL;
        int nc0 = 0, r0 = 0, k0 = 0, nc1 = 0, r1 = 0, k1 = 0;
        int p0_ok = rok && tkm_image_preprocess_smolvlm(&rsz, 16, 32, 0, &c0, &nc0, &r0, &k0) && nc0 == 1;
        int p1_ok = rok && tkm_image_preprocess_smolvlm(&rsz, 16, 32, 1, &c1, &nc1, &r1, &k1) && nc1 == r1 * k1 + 1 && nc1 > 1;
        int fin_ok = 1;
        if (p1_ok) {
            for (int i = 0; i < nc1 * 16 * 16 * 3; i++) {
                if (!isfinite(c1[i]) || c1[i] < -1.01f || c1[i] > 1.01f) { fin_ok = 0; break; }
            }
        }
        free(c0); free(c1);
        tkm_image_free(&rsz); tkm_image_free(&bimg);

        /* Security/Fuzz negative rejection tests */
        const uint8_t bad_png[16]  = { 137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 'I', 'H', 'D', 'R' };
        const uint8_t bad_jpg[6]   = { 0xFF, 0xD8, 0xFF, 0xC2, 0x00, 0x04 }; /* SOF2 unsupported progressive / truncated */
        const uint8_t bad_bmp[20]  = { 'B', 'M', 20,0,0,0, 0,0,0,0, 54,0,0,0, 40,0,0,0, 0,0 };
        TkmImage sink = {0};
        int rej = !tkm_image_load_memory(bad_png, sizeof(bad_png), &sink) &&
                  !tkm_image_load_memory(bad_jpg, sizeof(bad_jpg), &sink) &&
                  !tkm_image_load_memory(bad_bmp, sizeof(bad_bmp), &sink) &&
                  !tkm_image_load_base64("!!!not_base64!!!", 16, &sink);

        if (!beq || !p0_ok || !p1_ok || !fin_ok || !rej) {
            printf("  [Image B64/VLM/Guard FAIL] b64=%d p0=%d p1=%d fin=%d rej=%d\n",
                   beq, p0_ok, p1_ok, fin_ok, rej);
            fails++;
        } else if (verbose) {
            printf("  [Image B64+SmolVLM+Guard PASS] Data URI decode, %dx%d tile split (%d crops), malformed inputs rejected\n",
                   r1, k1, nc1);
        }
    }

    /* 6. Qwen2-VL / Qwen2.5-VL Dynamic Smart-Resize & 3D M-RoPE Position Grid */
    {
        TkmImage qsrc = {0};
        qsrc.width = 100; qsrc.height = 60; qsrc.channels = 3;
        qsrc.pixels = (uint8_t*)malloc(100u * 60u * 3u);
        for (size_t i = 0; i < 100u * 60u * 3u; i++) qsrc.pixels[i] = (uint8_t)((i * 17u + 31u) & 255u);

        float *qnhwc = NULL;
        int ih = 0, iw = 0, gh = 0, gw = 0, nvis = 0;
        int qok = tkm_image_preprocess_qwen2vl(&qsrc, 14, 2, 56 * 56, 28 * 28 * 32,
                                               &qnhwc, &ih, &iw, &gh, &gw, &nvis);
        int align_ok = qok && (ih % 28 == 0) && (iw % 28 == 0) &&
                       (gh == ih / 14) && (gw == iw / 14) &&
                       (nvis == (gh / 2) * (gw / 2)) && (nvis > 0);
        int qfin_ok = align_ok;
        if (align_ok) {
            size_t total = (size_t)ih * (size_t)iw * 3u;
            for (size_t i = 0; i < total; i++) {
                if (!isfinite(qnhwc[i]) || qnhwc[i] < -5.0f || qnhwc[i] > 5.0f) { qfin_ok = 0; break; }
            }
        }

        /* 2 prefix tokens + 6 image tokens (2x3 merged grid) + 2 suffix tokens = 10 tokens */
        const int32_t toks[10] = { 10, 11, 151655, 151655, 151655, 151655, 151655, 151655, 12, 13 };
        int32_t thw[30] = {0};
        int mok = tkm_build_qwen2vl_mrope_positions(toks, 10, 151655, 2, 3, thw);
        int mgrid_ok = mok &&
            /* prefix: (0,0,0), (1,1,1) */
            thw[0] == 0 && thw[1] == 0 && thw[2] == 0 &&
            thw[3] == 1 && thw[4] == 1 && thw[5] == 1 &&
            /* image 2x3 at base=2: row 0 -> (2,2,2),(2,2,3),(2,2,4); row 1 -> (2,3,2),(2,3,3),(2,3,4) */
            thw[6]  == 2 && thw[7]  == 2 && thw[8]  == 2 &&
            thw[12] == 2 && thw[13] == 2 && thw[14] == 4 &&
            thw[21] == 2 && thw[22] == 3 && thw[23] == 4 &&
            /* suffix starts at base + max(gh, gw) = 2 + 3 = 5: (5,5,5), (6,6,6) */
            thw[24] == 5 && thw[25] == 5 && thw[26] == 5 &&
            thw[27] == 6 && thw[28] == 6 && thw[29] == 6;

        free(qnhwc);
        tkm_image_free(&qsrc);

        if (!qfin_ok || !mgrid_ok) {
            printf("  [Image Qwen2-VL/M-RoPE FAIL] qok=%d align=%d fin=%d mok=%d mgrid=%d\n",
                   qok, align_ok, qfin_ok, mok, mgrid_ok);
            fails++;
        } else if (verbose) {
            printf("  [Image Qwen2-VL+M-RoPE PASS] SmartResize %dx%d (grid=%dx%d, %d vis tok) & 3D (t,h,w) M-RoPE grid\n",
                   iw, ih, gw, gh, nvis);
        }
    }

    /* 9. v12.0.0 In-Memory PNG Encoder & Float NHWC <-> RGB Round-Trip */
    {
        float nhwc[12 * 10 * 3];
        for (int i = 0; i < 12 * 10 * 3; i++) {
            nhwc[i] = -1.0f + 2.0f * ((float)(i % 64) / 63.0f);
        }
        TkmImage img = {0}, dec = {0};
        uint8_t *png_mem = NULL;
        size_t png_len = 0;
        int ok1 = tkm_image_from_float_nhwc(nhwc, 12, 10, NULL, NULL, &img);
        int ok2 = ok1 && tkm_image_save_png_memory(&img, &png_mem, &png_len);
        int ok3 = ok2 && tkm_image_load_memory(png_mem, png_len, &dec);
        int bit_exact = ok3 && (dec.width == 12) && (dec.height == 10) &&
                        (memcmp(img.pixels, dec.pixels, 12u * 10u * 3u) == 0);
        if (!bit_exact) {
            printf("  [Image In-Memory PNG RoundTrip FAIL] ok1=%d ok2=%d ok3=%d len=%zu\n",
                   ok1, ok2, ok3, png_len);
            fails++;
        } else if (verbose) {
            printf("  [Image In-Memory PNG RoundTrip PASS] NHWC[-1,1]->RGB->PNG(%zu B)->RGB 0-ULP exact\n", png_len);
        }
        free(png_mem);
        tkm_image_free(&img);
        tkm_image_free(&dec);
    }

    /* 10. v12.2.0 Tiled VAE Raised-Cosine 2D Feathering, Latent Mask & Prompt Emphasis Parser */
    {
        /* 10a. Reconstruct a 96x80x3 smooth gradient field from overlapping 48x48 tiles (8px overlap) */
        const int FH = 96, FW = 80, TH = 48, TW = 48, OV = 8, CH = 3;
        float *orig    = (float*)malloc((size_t)FH * (size_t)FW * (size_t)CH * sizeof(float));
        float *acc_rgb = (float*)calloc((size_t)FH * (size_t)FW * (size_t)CH, sizeof(float));
        float *acc_w   = (float*)calloc((size_t)FH * (size_t)FW, sizeof(float));
        float *tile    = (float*)malloc((size_t)TH * (size_t)TW * (size_t)CH * sizeof(float));
        for (int y = 0; y < FH; y++) {
            for (int x = 0; x < FW; x++) {
                size_t p = ((size_t)y * (size_t)FW + (size_t)x) * (size_t)CH;
                orig[p + 0] = -0.8f + 1.6f * ((float)x / (float)(FW - 1));
                orig[p + 1] =  0.7f - 1.4f * ((float)y / (float)(FH - 1));
                orig[p + 2] =  0.25f * sinf(0.1f * (float)(x + y));
            }
        }
        int ys[16], xs[16];
        int ny = hf_diff_build_tile_starts(FH, TH, TH - OV, ys, 16);
        int nx = hf_diff_build_tile_starts(FW, TW, TW - OV, xs, 16);
        for (int iy = 0; iy < ny; iy++) {
            for (int ix = 0; ix < nx; ix++) {
                int y0 = ys[iy], x0 = xs[ix];
                for (int ty = 0; ty < TH; ty++) {
                    memcpy(tile + (size_t)ty * (size_t)TW * (size_t)CH,
                           orig + ((size_t)(y0 + ty) * (size_t)FW + (size_t)x0) * (size_t)CH,
                           (size_t)TW * (size_t)CH * sizeof(float));
                }
                hf_diff_accum_feathered_tile(acc_rgb, acc_w, FH, FW, CH, tile, y0, x0, TH, TW, OV, OV);
            }
        }
        double max_tile_err = 0.0;
        int min_w_ok = 1;
        for (int i = 0; i < FH * FW; i++) {
            if (acc_w[i] <= 1e-5f) min_w_ok = 0;
            float iw = 1.0f / acc_w[i];
            for (int c = 0; c < CH; c++) {
                double got = (double)(acc_rgb[i * CH + c] * iw);
                double ref = (double)orig[i * CH + c];
                double d = fabs(got - ref);
                if (d > max_tile_err) max_tile_err = d;
            }
        }
        free(orig); free(acc_rgb); free(acc_w); free(tile);

        /* 10b. Latent mask 8x8 area-average downsample (left half black=0, right half white=1) */
        TkmImage mimg = { 32, 16, 3, (uint8_t*)calloc(32u * 16u * 3u, 1u) };
        for (int y = 0; y < 16; y++) {
            for (int x = 16; x < 32; x++) {
                uint8_t *px = mimg.pixels + (y * 32 + x) * 3;
                px[0] = px[1] = px[2] = 255;
            }
        }
        float lmask[2 * 4] = {0};
        int mask_ok = hf_diff_prepare_latent_mask(&mimg, 4, 2, 8, lmask);
        for (int y = 0; y < 2; y++) {
            if (fabsf(lmask[y * 4 + 0] - 0.0f) > 1e-6f || fabsf(lmask[y * 4 + 1] - 0.0f) > 1e-6f ||
                fabsf(lmask[y * 4 + 2] - 1.0f) > 1e-6f || fabsf(lmask[y * 4 + 3] - 1.0f) > 1e-6f) {
                mask_ok = 0;
            }
        }
        tkm_image_free(&mimg);

        /* 10c. Prompt emphasis parser `(word:1.5)`, `(boost)`, `[deemph]`, `\(` escape & >77-token span */
        const char *mini_tok_json =
            "{\"model\":{\"vocab\":{\"<pad>\":0,\"<bos>\":1,\"<eos>\":2,\"a\":3,\"x\":4,\"g\":5,\"l\":6,\"o\":7,\"w\":8,"
            "\"b\":9,\"r\":10,\"i\":11,\"h\":12,\"t\":13,\"d\":14,\"m\":15,\"(\":16,\")\":17,\"Ġ\":18},\"merges\":[]}}";
        TkmTokenizer *wtok = tkm_tokenizer_load_buffer(mini_tok_json, strlen(mini_tok_json));
        HfDiffusionPipeline dp;
        memset(&dp, 0, sizeof(dp));
        dp.tok = wtok;
        dp.cfg.text_max_pos = 77;
        dp.cfg.bos_token_id = 1;
        dp.cfg.eos_token_id = 2;
        dp.cfg.pad_token_id = 0;
        const char *wprompt = "a (glow:1.5) (bright) [dim] \\(lit\\)";
        int32_t wids[256] = {0};
        float   wwts[256] = {0};
        size_t wn = hf_diff_tokenize_weighted_span(&dp, wprompt, strlen(wprompt), 1.0f, wids, wwts, 0, 256);
        int saw_15 = 0, saw_11 = 0, saw_inv = 0, saw_10 = 0;
        for (size_t i = 0; i < wn; i++) {
            if (fabsf(wwts[i] - 1.5f) < 1e-4f) saw_15 = 1;
            else if (fabsf(wwts[i] - 1.1f) < 1e-4f) saw_11 = 1;
            else if (fabsf(wwts[i] - (1.0f / 1.1f)) < 1e-4f) saw_inv = 1;
            else if (fabsf(wwts[i] - 1.0f) < 1e-4f) saw_10 = 1;
        }
        char long_p[220];
        memset(long_p, 'x', 180);
        long_p[180] = '\0';
        int32_t lids[256] = {0};
        float   lwts[256] = {0};
        size_t ln = hf_diff_tokenize_weighted_span(&dp, long_p, strlen(long_p), 1.0f, lids, lwts, 0, 256);
        tkm_tokenizer_free(wtok);

        if (!min_w_ok || max_tile_err > 1e-5 || !mask_ok ||
            !saw_15 || !saw_11 || !saw_inv || !saw_10 || ln != 180u) {
            printf("  [Image v12.2 TiledFeather/Mask/PromptWeight FAIL] tile_err=%.3e min_w=%d mask=%d w=(%d,%d,%d,%d) ln=%zu\n",
                   max_tile_err, min_w_ok, mask_ok, saw_15, saw_11, saw_inv, saw_10, ln);
            fails++;
        } else if (verbose) {
            printf("  [Image v12.2 TiledFeather+Mask+PromptWeight PASS] tile_err=%.2e mask_ok=1 long_toks=%zu\n",
                   max_tile_err, ln);
        }
    }

    printf("-----------------------------------------------------------------------------------------\n");
    printf("  Image Codec Audit Summary: %d failure(s)\n", fails);
    printf("=========================================================================================\n\n");
    return fails;
}
