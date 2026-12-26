// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Copyright (c) 2026 BSODsystem32

/*
 * src/tkm_image.c -- Standalone Zero-Dependency Pure-C Image Codec & VLM Preprocessor
 *   Supports:
 *     - PNG (RFC 1950/1951 DEFLATE stored/fixed/dynamic Huffman + 5 scanline unfilters,
 *            color types 0/2/3/4/6, 8/16-bit + PLTE) & PNG serializer
 *     - Baseline JPEG (SOF0 1-ch grayscale & 3-ch YCbCr 4:4:4 / 4:2:2 / 4:2:0,
 *                      DQT, DHT, DRI/RSTn, 0xFF 0x00 unstuffing, float IDCT)
 *     - BMP (24-bit BGR, 32-bit BGRA, top-down and bottom-up)
 *     - PPM / PGM (P6, P5, P3, P2) & PPM serializer
 *     - Base64 & data:image/...;base64 URI decoding
 *     - Bilinear resize, NHWC float <-> RGB conversion, SmolVLM/Qwen2-VL preprocessing & M-RoPE positions
 */
#include "tkm_image.h"
#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint16_t rd_u16_be(const uint8_t *p) {
    return (uint16_t)(((uint16_t)p[0] << 8) | (uint16_t)p[1]);
}
static uint32_t rd_u32_be(const uint8_t *p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) |
           ((uint32_t)p[2] << 8)  | (uint32_t)p[3];
}
static uint16_t rd_u16_le(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}
static uint32_t rd_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static int32_t rd_i32_le(const uint8_t *p) {
    uint32_t u = rd_u32_le(p);
    int32_t s;
    memcpy(&s, &u, sizeof(s));
    return s;
}
static uint8_t clamp_u8(int v) {
    if (v < 0) return 0;
    if (v > 255) return 255;
    return (uint8_t)v;
}

void tkm_image_free(TkmImage *img) {
    if (!img) return;
    free(img->pixels);
    memset(img, 0, sizeof(*img));
}

/* =========================================================================
   PPM / PGM Decoder (P6, P5, P3, P2) & Serializer
   ========================================================================= */
static int pnm_next_tok(const uint8_t *data, size_t len, size_t *pos, char *tok, size_t cap) {
    size_t i = *pos;
    while (i < len) {
        if (data[i] == '#') {
            while (i < len && data[i] != '\n' && data[i] != '\r') i++;
        } else if (isspace(data[i])) {
            i++;
        } else {
            break;
        }
    }
    if (i >= len) return 0;
    size_t w = 0;
    while (i < len && !isspace(data[i]) && data[i] != '#' && w + 1 < cap) {
        tok[w++] = (char)data[i++];
    }
    tok[w] = '\0';
    *pos = i;
    return w > 0;
}

static int decode_pnm(const uint8_t *data, size_t len, TkmImage *out) {
    size_t pos = 0;
    char magic[8], tok[32];
    if (!pnm_next_tok(data, len, &pos, magic, sizeof(magic))) return 0;
    if (magic[0] != 'P' || (magic[1] != '6' && magic[1] != '5' && magic[1] != '3' && magic[1] != '2') || magic[2] != '\0')
        return 0;
    int kind = magic[1] - '0';
    if (!pnm_next_tok(data, len, &pos, tok, sizeof(tok))) return 0;
    int w = (int)strtol(tok, NULL, 10);
    if (!pnm_next_tok(data, len, &pos, tok, sizeof(tok))) return 0;
    int h = (int)strtol(tok, NULL, 10);
    if (!pnm_next_tok(data, len, &pos, tok, sizeof(tok))) return 0;
    int maxv = (int)strtol(tok, NULL, 10);
    if (w <= 0 || h <= 0 || w > 16384 || h > 16384 || maxv <= 0 || maxv > 65535) return 0;

    size_t npix = (size_t)w * (size_t)h;
    uint8_t *rgb = (uint8_t*)malloc(npix * 3);
    if (!rgb) return 0;

    if (kind == 5 || kind == 6) {
        if (pos >= len) { free(rgb); return 0; }
        pos++; /* single whitespace byte after maxval */
        int ch = (kind == 6) ? 3 : 1;
        int bps = (maxv > 255) ? 2 : 1;
        if (len - pos < npix * (size_t)ch * (size_t)bps) { free(rgb); return 0; }
        const uint8_t *src = data + pos;
        for (size_t i = 0; i < npix; i++) {
            if (ch == 3) {
                for (int c = 0; c < 3; c++) {
                    int val = (bps == 2) ? (int)rd_u16_be(src + (i * 3 + (size_t)c) * 2) : src[i * 3 + (size_t)c];
                    rgb[i * 3 + (size_t)c] = (uint8_t)((val * 255 + maxv / 2) / maxv);
                }
            } else {
                int val = (bps == 2) ? (int)rd_u16_be(src + i * 2) : src[i];
                uint8_t g = (uint8_t)((val * 255 + maxv / 2) / maxv);
                rgb[i * 3 + 0] = g; rgb[i * 3 + 1] = g; rgb[i * 3 + 2] = g;
            }
        }
    } else {
        int ch = (kind == 3) ? 3 : 1;
        for (size_t i = 0; i < npix; i++) {
            if (ch == 3) {
                for (int c = 0; c < 3; c++) {
                    if (!pnm_next_tok(data, len, &pos, tok, sizeof(tok))) { free(rgb); return 0; }
                    int val = (int)strtol(tok, NULL, 10);
                    rgb[i * 3 + (size_t)c] = clamp_u8((val * 255 + maxv / 2) / maxv);
                }
            } else {
                if (!pnm_next_tok(data, len, &pos, tok, sizeof(tok))) { free(rgb); return 0; }
                int val = (int)strtol(tok, NULL, 10);
                uint8_t g = clamp_u8((val * 255 + maxv / 2) / maxv);
                rgb[i * 3 + 0] = g; rgb[i * 3 + 1] = g; rgb[i * 3 + 2] = g;
            }
        }
    }

    out->width = w; out->height = h; out->channels = 3; out->pixels = rgb;
    return 1;
}

int tkm_image_save_ppm(const char *path, const TkmImage *img) {
    if (!path || !img || !img->pixels || img->width <= 0 || img->height <= 0) return 0;
    FILE *f = fopen(path, "wb");
    if (!f) return 0;
    fprintf(f, "P6\n%d %d\n255\n", img->width, img->height);
    size_t bytes = (size_t)img->width * (size_t)img->height * 3;
    int ok = (fwrite(img->pixels, 1, bytes, f) == bytes);
    fclose(f);
    return ok;
}

/* =========================================================================
   BMP Decoder (Uncompressed 24-bit BGR / 32-bit BGRA, top-down / bottom-up)
   ========================================================================= */
static int decode_bmp(const uint8_t *data, size_t len, TkmImage *out) {
    if (len < 54 || data[0] != 'B' || data[1] != 'M') return 0;
    uint32_t pix_off = rd_u32_le(data + 10);
    uint32_t dib_sz  = rd_u32_le(data + 14);
    if (dib_sz < 40 || pix_off >= len) return 0;
    int32_t w_i = rd_i32_le(data + 18);
    int32_t h_i = rd_i32_le(data + 22);
    uint16_t planes = rd_u16_le(data + 26);
    uint16_t bpp    = rd_u16_le(data + 28);
    uint32_t comp   = rd_u32_le(data + 30);
    if (planes != 1 || (bpp != 24 && bpp != 32) || (comp != 0 && comp != 3)) return 0;
    if (h_i == INT32_MIN) return 0;
    int top_down = (h_i < 0);
    int w = w_i;
    int h = top_down ? -h_i : h_i;
    if (w <= 0 || h <= 0 || w > 16384 || h > 16384) return 0;
    size_t row_stride = (((size_t)w * (size_t)bpp + 31u) / 32u) * 4u;
    if (len - pix_off < row_stride * (size_t)h) return 0;

    uint8_t *rgb = (uint8_t*)malloc((size_t)w * (size_t)h * 3);
    if (!rgb) return 0;
    int step = bpp / 8;
    for (int y = 0; y < h; y++) {
        int sy = top_down ? y : (h - 1 - y);
        const uint8_t *srow = data + pix_off + (size_t)sy * row_stride;
        uint8_t *drow = rgb + (size_t)y * (size_t)w * 3;
        for (int x = 0; x < w; x++) {
            drow[x * 3 + 0] = srow[x * step + 2];
            drow[x * 3 + 1] = srow[x * step + 1];
            drow[x * 3 + 2] = srow[x * step + 0];
        }
    }
    out->width = w; out->height = h; out->channels = 3; out->pixels = rgb;
    return 1;
}

/* =========================================================================
   RFC 1950 / RFC 1951 Zlib DEFLATE Inflater & PNG Decoder / Encoder
   ========================================================================= */
typedef struct {
    const uint8_t *buf;
    size_t         len;
    size_t         byte_pos;
    uint32_t       bit_buf;
    int            bit_cnt;
} DeflateBits;

static int dbits_ensure(DeflateBits *b, int n) {
    while (b->bit_cnt < n) {
        if (b->byte_pos >= b->len) return 0;
        b->bit_buf |= ((uint32_t)b->buf[b->byte_pos++]) << b->bit_cnt;
        b->bit_cnt += 8;
    }
    return 1;
}
static int dbits_read(DeflateBits *b, int n, uint32_t *out) {
    if (n == 0) { *out = 0; return 1; }
    if (!dbits_ensure(b, n)) return 0;
    *out = b->bit_buf & ((1u << n) - 1u);
    b->bit_buf >>= n;
    b->bit_cnt -= n;
    return 1;
}
static void dbits_align(DeflateBits *b) {
    int drop = b->bit_cnt & 7;
    b->bit_buf >>= drop;
    b->bit_cnt -= drop;
}
static int dbits_read_bytes(DeflateBits *b, uint8_t *dst, size_t n) {
    dbits_align(b);
    while (n > 0 && b->bit_cnt >= 8) {
        *dst++ = (uint8_t)(b->bit_buf & 0xFFu);
        b->bit_buf >>= 8;
        b->bit_cnt -= 8;
        n--;
    }
    if (b->byte_pos + n > b->len) return 0;
    if (n > 0) memcpy(dst, b->buf + b->byte_pos, n);
    b->byte_pos += n;
    return 1;
}

#define INF_MAXBITS 15
#define INF_MAXSYMS 320
typedef struct {
    int      counts[INF_MAXBITS + 1];
    int      offsets[INF_MAXBITS + 1];
    uint16_t symbols[INF_MAXSYMS];
    int      num_syms;
} InfHuff;

static int inf_build_huff(InfHuff *h, const uint8_t *lens, int num_syms) {
    if (num_syms > INF_MAXSYMS) return 0;
    memset(h, 0, sizeof(*h));
    h->num_syms = num_syms;
    for (int i = 0; i < num_syms; i++) {
        if (lens[i] > INF_MAXBITS) return 0;
        h->counts[lens[i]]++;
    }
    if (h->counts[0] == num_syms) return 1;
    int left = 1;
    for (int len = 1; len <= INF_MAXBITS; len++) {
        left <<= 1;
        left -= h->counts[len];
        if (left < 0) return 0;
    }
    int offs[INF_MAXBITS + 1];
    offs[1] = 0;
    for (int len = 1; len < INF_MAXBITS; len++) {
        offs[len + 1] = offs[len] + h->counts[len];
    }
    for (int i = 0; i < num_syms; i++) {
        if (lens[i] != 0) h->symbols[offs[lens[i]]++] = (uint16_t)i;
    }
    return 1;
}

static int inf_decode_sym(DeflateBits *b, const InfHuff *h, int *out_sym) {
    int code = 0, first = 0, index = 0;
    for (int len = 1; len <= INF_MAXBITS; len++) {
        uint32_t bit = 0;
        if (!dbits_read(b, 1, &bit)) return 0;
        code |= (int)bit;
        int count = h->counts[len];
        if (code - count < first) {
            *out_sym = (int)h->symbols[index + (code - first)];
            return 1;
        }
        index += count;
        first += count;
        first <<= 1;
        code <<= 1;
    }
    return 0;
}

static int inflate_zlib(const uint8_t *src, size_t src_len, size_t expected_out,
                        uint8_t **out_buf, size_t *out_len) {
    if (src_len < 6) return 0;
    uint8_t cmf = src[0], flg = src[1];
    if ((cmf & 0x0Fu) != 8u || (((uint16_t)cmf * 256u + (uint16_t)flg) % 31u) != 0u) return 0;
    if (flg & 0x20u) return 0; /* preset FDICT unsupported */

    DeflateBits bs = { src + 2, src_len - 2, 0, 0, 0 };
    const size_t hard_cap = 256u * 1024u * 1024u;
    size_t max_out = (expected_out > 0 && expected_out <= hard_cap - 65536u)
                   ? (expected_out + 65536u) : hard_cap;
    size_t cap = (expected_out > 0 && expected_out <= max_out) ? expected_out : 4096u;
    uint8_t *dst = (uint8_t*)malloc(cap);
    if (!dst) return 0;
    size_t dlen = 0;

    static const uint16_t len_base[29] = {
        3,4,5,6,7,8,9,10,11,13,15,17,19,23,27,31,35,43,51,59,67,83,99,115,131,163,195,227,258
    };
    static const uint8_t len_ext[29] = {
        0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,4,5,5,5,5,0
    };
    static const uint16_t dst_base[30] = {
        1,2,3,4,5,7,9,13,17,25,33,49,65,97,129,193,257,385,513,769,
        1025,1537,2049,3073,4097,6145,8193,12289,16385,24577
    };
    static const uint8_t dst_ext[30] = {
        0,0,0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13
    };
    static const uint8_t cl_order[19] = {
        16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15
    };

    int bfinal = 0;
    do {
        uint32_t bf = 0, btype = 0;
        if (!dbits_read(&bs, 1, &bf) || !dbits_read(&bs, 2, &btype)) { free(dst); return 0; }
        bfinal = (int)bf;
        if (btype == 0) {
            uint8_t hdr4[4];
            if (!dbits_read_bytes(&bs, hdr4, 4)) { free(dst); return 0; }
            uint16_t blen  = rd_u16_le(hdr4);
            uint16_t nblen = rd_u16_le(hdr4 + 2);
            if ((uint16_t)(blen ^ 0xFFFFu) != nblen) { free(dst); return 0; }
            if (blen > max_out - dlen) { free(dst); return 0; }
            while (dlen + blen > cap) {
                size_t ncap = (cap <= max_out / 2u) ? (cap * 2u) : max_out;
                if (ncap < dlen + blen) ncap = dlen + blen;
                uint8_t *nd = (uint8_t*)realloc(dst, ncap);
                if (!nd) { free(dst); return 0; }
                dst = nd;
                cap = ncap;
            }
            if (!dbits_read_bytes(&bs, dst + dlen, blen)) { free(dst); return 0; }
            dlen += blen;
        } else if (btype == 1 || btype == 2) {
            InfHuff lit_h, dst_h;
            if (btype == 1) {
                uint8_t ll[288], dl[32];
                for (int i = 0;   i <= 143; i++) ll[i] = 8;
                for (int i = 144; i <= 255; i++) ll[i] = 9;
                for (int i = 256; i <= 279; i++) ll[i] = 7;
                for (int i = 280; i <= 287; i++) ll[i] = 8;
                for (int i = 0;   i < 32;   i++) dl[i] = 5;
                if (!inf_build_huff(&lit_h, ll, 288) || !inf_build_huff(&dst_h, dl, 32)) { free(dst); return 0; }
            } else {
                uint32_t hlit_r = 0, hdist_r = 0, hclen_r = 0;
                if (!dbits_read(&bs, 5, &hlit_r) || !dbits_read(&bs, 5, &hdist_r) || !dbits_read(&bs, 4, &hclen_r)) {
                    free(dst); return 0;
                }
                int hlit = (int)hlit_r + 257;
                int hdist = (int)hdist_r + 1;
                int hclen = (int)hclen_r + 4;
                if (hlit > 286 || hdist > 30) { free(dst); return 0; }
                uint8_t clens[19];
                memset(clens, 0, sizeof(clens));
                for (int i = 0; i < hclen; i++) {
                    uint32_t v = 0;
                    if (!dbits_read(&bs, 3, &v)) { free(dst); return 0; }
                    clens[cl_order[i]] = (uint8_t)v;
                }
                InfHuff cl_h;
                if (!inf_build_huff(&cl_h, clens, 19)) { free(dst); return 0; }
                uint8_t comb[320];
                memset(comb, 0, sizeof(comb));
                int tot = hlit + hdist, idx = 0;
                while (idx < tot) {
                    int sym = 0;
                    if (!inf_decode_sym(&bs, &cl_h, &sym)) { free(dst); return 0; }
                    if (sym < 16) {
                        comb[idx++] = (uint8_t)sym;
                    } else {
                        int rep = 0;
                        uint8_t val = 0;
                        uint32_t extra = 0;
                        if (sym == 16) {
                            if (idx == 0 || !dbits_read(&bs, 2, &extra)) { free(dst); return 0; }
                            val = comb[idx - 1]; rep = 3 + (int)extra;
                        } else if (sym == 17) {
                            if (!dbits_read(&bs, 3, &extra)) { free(dst); return 0; }
                            val = 0; rep = 3 + (int)extra;
                        } else if (sym == 18) {
                            if (!dbits_read(&bs, 7, &extra)) { free(dst); return 0; }
                            val = 0; rep = 11 + (int)extra;
                        } else {
                            free(dst); return 0;
                        }
                        if (idx + rep > tot) { free(dst); return 0; }
                        while (rep-- > 0) comb[idx++] = val;
                    }
                }
                if (!inf_build_huff(&lit_h, comb, hlit) || !inf_build_huff(&dst_h, comb + hlit, hdist)) {
                    free(dst); return 0;
                }
            }

            for (;;) {
                int sym = 0;
                if (!inf_decode_sym(&bs, &lit_h, &sym)) { free(dst); return 0; }
                if (sym < 256) {
                    if (dlen >= max_out) { free(dst); return 0; }
                    if (dlen >= cap) {
                        size_t ncap = (cap <= max_out / 2u) ? (cap * 2u) : max_out;
                        if (ncap <= dlen) ncap = dlen + 1u;
                        uint8_t *nd = (uint8_t*)realloc(dst, ncap);
                        if (!nd) { free(dst); return 0; }
                        dst = nd;
                        cap = ncap;
                    }
                    dst[dlen++] = (uint8_t)sym;
                } else if (sym == 256) {
                    break;
                } else {
                    int li = sym - 257;
                    if (li < 0 || li >= 29) { free(dst); return 0; }
                    uint32_t lex = 0, dex = 0;
                    if (!dbits_read(&bs, len_ext[li], &lex)) { free(dst); return 0; }
                    size_t match_len = (size_t)len_base[li] + (size_t)lex;
                    int dsym = 0;
                    if (!inf_decode_sym(&bs, &dst_h, &dsym) || dsym < 0 || dsym >= 30) { free(dst); return 0; }
                    if (!dbits_read(&bs, dst_ext[dsym], &dex)) { free(dst); return 0; }
                    size_t match_dst = (size_t)dst_base[dsym] + (size_t)dex;
                    if (match_dst == 0 || match_dst > dlen) { free(dst); return 0; }
                    if (match_len > max_out - dlen) { free(dst); return 0; }
                    while (dlen + match_len > cap) {
                        size_t ncap = (cap <= max_out / 2u) ? (cap * 2u) : max_out;
                        if (ncap < dlen + match_len) ncap = dlen + match_len;
                        uint8_t *nd = (uint8_t*)realloc(dst, ncap);
                        if (!nd) { free(dst); return 0; }
                        dst = nd;
                        cap = ncap;
                    }
                    for (size_t k = 0; k < match_len; k++) {
                        dst[dlen] = dst[dlen - match_dst];
                        dlen++;
                    }
                }
            }
        } else {
            free(dst);
            return 0;
        }
    } while (!bfinal);

    *out_buf = dst;
    *out_len = dlen;
    return 1;
}

static uint8_t png_paeth(int a, int b, int c) {
    int p = a + b - c;
    int pa = abs(p - a), pb = abs(p - b), pc = abs(p - c);
    if (pa <= pb && pa <= pc) return (uint8_t)a;
    if (pb <= pc) return (uint8_t)b;
    return (uint8_t)c;
}

static int decode_png(const uint8_t *data, size_t len, TkmImage *out) {
    static const uint8_t sig[8] = { 137, 80, 78, 71, 13, 10, 26, 10 };
    if (len < 33 || memcmp(data, sig, 8) != 0) return 0;

    int w = 0, h = 0, depth = 0, ctype = 0, interlace = 0;
    int saw_ihdr = 0, saw_iend = 0;
    uint8_t plte[256 * 3];
    int plte_entries = 0;
    memset(plte, 0, sizeof(plte));

    uint8_t *idat = NULL;
    size_t idat_len = 0, idat_cap = 0;
    size_t pos = 8;

    while (pos + 12 <= len) {
        uint32_t clen = rd_u32_be(data + pos);
        const uint8_t *ctype_tag = data + pos + 4;
        if (pos + 12 + (size_t)clen > len) { free(idat); return 0; }
        const uint8_t *cdata = data + pos + 8;

        if (!memcmp(ctype_tag, "IHDR", 4)) {
            if (clen < 13) { free(idat); return 0; }
            w = (int)rd_u32_be(cdata);
            h = (int)rd_u32_be(cdata + 4);
            depth     = cdata[8];
            ctype     = cdata[9];
            interlace = cdata[12];
            if (cdata[10] != 0 || cdata[11] != 0 || interlace != 0) { free(idat); return 0; }
            if (w <= 0 || h <= 0 || w > 16384 || h > 16384) { free(idat); return 0; }
            saw_ihdr = 1;
        } else if (!memcmp(ctype_tag, "PLTE", 4)) {
            if ((clen % 3) != 0 || clen > 768) { free(idat); return 0; }
            memcpy(plte, cdata, clen);
            plte_entries = (int)(clen / 3);
        } else if (!memcmp(ctype_tag, "IDAT", 4)) {
            if (clen > 0) {
                if (idat_len + clen > idat_cap) {
                    idat_cap = (idat_len + clen) * 2;
                    if (idat_cap < 4096) idat_cap = 4096;
                    uint8_t *ni = (uint8_t*)realloc(idat, idat_cap);
                    if (!ni) { free(idat); return 0; }
                    idat = ni;
                }
                memcpy(idat + idat_len, cdata, clen);
                idat_len += clen;
            }
        } else if (!memcmp(ctype_tag, "IEND", 4)) {
            saw_iend = 1;
            break;
        }
        pos += 12 + (size_t)clen;
    }

    if (!saw_ihdr || !saw_iend || !idat || idat_len < 6) { free(idat); return 0; }
    int spp = 0;
    if (ctype == 0) spp = 1;
    else if (ctype == 2) spp = 3;
    else if (ctype == 3) spp = 1;
    else if (ctype == 4) spp = 2;
    else if (ctype == 6) spp = 4;
    else { free(idat); return 0; }
    if (ctype != 3 && depth != 8 && depth != 16) { free(idat); return 0; }
    if (ctype == 3 && depth != 1 && depth != 2 && depth != 4 && depth != 8) { free(idat); return 0; }

    size_t row_bits  = (size_t)w * (size_t)spp * (size_t)depth;
    size_t row_bytes = (row_bits + 7u) / 8u;
    size_t stride    = 1u + row_bytes;
    size_t exp_raw   = stride * (size_t)h;
    int bpp_filter   = (spp * depth + 7) / 8;
    if (bpp_filter < 1) bpp_filter = 1;

    uint8_t *raw = NULL;
    size_t raw_len = 0;
    int inf_ok = inflate_zlib(idat, idat_len, exp_raw, &raw, &raw_len);
    free(idat);
    if (!inf_ok || raw_len < exp_raw) { free(raw); return 0; }

    uint8_t *prev_row = (uint8_t*)calloc(row_bytes, 1);
    uint8_t *cur_row  = (uint8_t*)calloc(row_bytes, 1);
    uint8_t *rgb      = (uint8_t*)malloc((size_t)w * (size_t)h * 3);
    if (!prev_row || !cur_row || !rgb) {
        free(prev_row); free(cur_row); free(rgb); free(raw);
        return 0;
    }

    int ok = 1;
    for (int y = 0; y < h && ok; y++) {
        const uint8_t *in_r = raw + (size_t)y * stride;
        uint8_t ftype = in_r[0];
        const uint8_t *src = in_r + 1;
        for (size_t i = 0; i < row_bytes; i++) {
            uint8_t a = (i >= (size_t)bpp_filter) ? cur_row[i - (size_t)bpp_filter] : 0;
            uint8_t b = prev_row[i];
            uint8_t c = (i >= (size_t)bpp_filter) ? prev_row[i - (size_t)bpp_filter] : 0;
            uint8_t x = src[i];
            if (ftype == 0)      cur_row[i] = x;
            else if (ftype == 1) cur_row[i] = (uint8_t)(x + a);
            else if (ftype == 2) cur_row[i] = (uint8_t)(x + b);
            else if (ftype == 3) cur_row[i] = (uint8_t)(x + ((int)a + (int)b) / 2);
            else if (ftype == 4) cur_row[i] = (uint8_t)(x + png_paeth(a, b, c));
            else { ok = 0; break; }
        }
        if (!ok) break;

        uint8_t *dst_y = rgb + (size_t)y * (size_t)w * 3;
        int bytes_per_ch = (depth == 16) ? 2 : 1;
        for (int x = 0; x < w; x++) {
            if (ctype == 0) {
                uint8_t g = cur_row[x * bytes_per_ch];
                dst_y[x * 3 + 0] = g; dst_y[x * 3 + 1] = g; dst_y[x * 3 + 2] = g;
            } else if (ctype == 2) {
                dst_y[x * 3 + 0] = cur_row[(x * 3 + 0) * bytes_per_ch];
                dst_y[x * 3 + 1] = cur_row[(x * 3 + 1) * bytes_per_ch];
                dst_y[x * 3 + 2] = cur_row[(x * 3 + 2) * bytes_per_ch];
            } else if (ctype == 3) {
                int idx = 0;
                if (depth == 8) idx = cur_row[x];
                else {
                    int ppb = 8 / depth;
                    int b_i = x / ppb;
                    int sh  = (ppb - 1 - (x % ppb)) * depth;
                    idx = (cur_row[b_i] >> sh) & ((1 << depth) - 1);
                }
                if (idx >= plte_entries) idx = 0;
                dst_y[x * 3 + 0] = plte[idx * 3 + 0];
                dst_y[x * 3 + 1] = plte[idx * 3 + 1];
                dst_y[x * 3 + 2] = plte[idx * 3 + 2];
            } else if (ctype == 4) {
                uint8_t g = cur_row[(x * 2 + 0) * bytes_per_ch];
                dst_y[x * 3 + 0] = g; dst_y[x * 3 + 1] = g; dst_y[x * 3 + 2] = g;
            } else {
                dst_y[x * 3 + 0] = cur_row[(x * 4 + 0) * bytes_per_ch];
                dst_y[x * 3 + 1] = cur_row[(x * 4 + 1) * bytes_per_ch];
                dst_y[x * 3 + 2] = cur_row[(x * 4 + 2) * bytes_per_ch];
            }
        }
        memcpy(prev_row, cur_row, row_bytes);
    }

    free(prev_row);
    free(cur_row);
    free(raw);
    if (!ok) { free(rgb); return 0; }
    out->width = w; out->height = h; out->channels = 3; out->pixels = rgb;
    return 1;
}

static uint32_t png_crc32_update(uint32_t crc, const uint8_t *buf, size_t len) {
    uint32_t c = crc ^ 0xFFFFFFFFu;
    for (size_t i = 0; i < len; i++) {
        c ^= buf[i];
        for (int k = 0; k < 8; k++) c = (c & 1u) ? ((c >> 1) ^ 0xEDB88320u) : (c >> 1);
    }
    return c ^ 0xFFFFFFFFu;
}
static void wr_u32_be(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)((v >> 24) & 0xFFu);
    p[1] = (uint8_t)((v >> 16) & 0xFFu);
    p[2] = (uint8_t)((v >>  8) & 0xFFu);
    p[3] = (uint8_t)(v & 0xFFu);
}

static void png_mem_write_chunk(uint8_t **wp_io, const char tag[4], const uint8_t *payload, uint32_t plen) {
    uint8_t *dst = *wp_io;
    wr_u32_be(dst, plen);
    memcpy(dst + 4, tag, 4);
    if (plen > 0 && payload) memcpy(dst + 8, payload, plen);
    uint32_t crc = png_crc32_update(0u, (const uint8_t*)tag, 4);
    if (plen > 0 && payload) crc = png_crc32_update(crc, payload, plen);
    wr_u32_be(dst + 8 + plen, crc);
    *wp_io = dst + 12 + plen;
}

int tkm_image_save_png_memory(const TkmImage *img, uint8_t **out_bytes, size_t *out_len) {
    if (!img || !img->pixels || img->width <= 0 || img->height <= 0 || !out_bytes || !out_len) return 0;
    *out_bytes = NULL;
    *out_len   = 0;

    size_t row_bytes = (size_t)img->width * 3u + 1u;
    size_t raw_len   = row_bytes * (size_t)img->height;
    size_t num_blks  = (raw_len + 65534u) / 65535u;
    if (num_blks == 0) num_blks = 1;
    size_t idat_len  = 2u + num_blks * 5u + raw_len + 4u;
    uint8_t *idat = (uint8_t*)malloc(idat_len);
    uint8_t *raw  = (uint8_t*)malloc(raw_len);
    if (!idat || !raw) { free(idat); free(raw); return 0; }

    for (int y = 0; y < img->height; y++) {
        uint8_t *r = raw + (size_t)y * row_bytes;
        r[0] = 0; /* filter None */
        memcpy(r + 1, img->pixels + (size_t)y * (size_t)img->width * 3u, (size_t)img->width * 3u);
    }

    uint32_t s1 = 1u, s2 = 0u;
    for (size_t i = 0; i < raw_len; i++) {
        s1 = (s1 + raw[i]) % 65521u;
        s2 = (s2 + s1) % 65521u;
    }
    uint32_t adler = (s2 << 16) | s1;

    size_t wp = 0;
    idat[wp++] = 0x78u; idat[wp++] = 0x01u;
    size_t rp = 0;
    while (rp < raw_len || num_blks > 0) {
        size_t chunk = (raw_len - rp > 65535u) ? 65535u : (raw_len - rp);
        int last = (rp + chunk == raw_len);
        idat[wp++] = last ? 1u : 0u;
        idat[wp++] = (uint8_t)(chunk & 0xFFu);
        idat[wp++] = (uint8_t)((chunk >> 8) & 0xFFu);
        uint16_t nlen = (uint16_t)(chunk ^ 0xFFFFu);
        idat[wp++] = (uint8_t)(nlen & 0xFFu);
        idat[wp++] = (uint8_t)((nlen >> 8) & 0xFFu);
        if (chunk > 0) memcpy(idat + wp, raw + rp, chunk);
        wp += chunk;
        rp += chunk;
        num_blks = 0;
        if (last) break;
    }
    wr_u32_be(idat + wp, adler);
    wp += 4;
    free(raw);

    size_t total_png_len = 8u + 25u + (12u + wp) + 12u;
    uint8_t *png_buf = (uint8_t*)malloc(total_png_len);
    if (!png_buf) { free(idat); return 0; }

    static const uint8_t sig[8] = { 137, 80, 78, 71, 13, 10, 26, 10 };
    uint8_t ihdr[13];
    wr_u32_be(ihdr, (uint32_t)img->width);
    wr_u32_be(ihdr + 4, (uint32_t)img->height);
    ihdr[8] = 8; ihdr[9] = 2; ihdr[10] = 0; ihdr[11] = 0; ihdr[12] = 0;

    uint8_t *p = png_buf;
    memcpy(p, sig, 8);
    p += 8;
    png_mem_write_chunk(&p, "IHDR", ihdr, 13);
    png_mem_write_chunk(&p, "IDAT", idat, (uint32_t)wp);
    png_mem_write_chunk(&p, "IEND", NULL, 0);
    free(idat);

    *out_bytes = png_buf;
    *out_len   = (size_t)(p - png_buf);
    return 1;
}

int tkm_image_save_png(const char *path, const TkmImage *img) {
    if (!path) return 0;
    uint8_t *png_bytes = NULL;
    size_t   png_len   = 0;
    if (!tkm_image_save_png_memory(img, &png_bytes, &png_len)) return 0;
    FILE *f = fopen(path, "wb");
    if (!f) { free(png_bytes); return 0; }
    int ok = (fwrite(png_bytes, 1, png_len, f) == png_len);
    fclose(f);
    free(png_bytes);
    return ok;
}

/* =========================================================================
   Baseline JPEG Decoder (SOF0: 1-ch Grayscale, 3-ch YCbCr 4:4:4/4:2:2/4:2:0)
   ========================================================================= */
static const uint8_t JPG_ZZ[64] = {
     0,  1,  8, 16,  9,  2,  3, 10,
    17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63
};

typedef struct {
    int     valid;
    int     counts[17];
    uint8_t syms[256];
    int     mincode[17];
    int     maxcode[17];
    int     valptr[17];
} JpgHuff;

typedef struct {
    uint8_t id;
    uint8_t hs, vs;
    uint8_t qt_id;
    uint8_t dc_id, ac_id;
    int     dc_pred;
} JpgComp;

typedef struct {
    const uint8_t *buf;
    size_t         len;
    size_t         pos;
    uint32_t       bit_buf;
    int            bit_cnt;
    int            marker_seen;
} JpgBits;

static int jbits_fill(JpgBits *jb, int n) {
    while (jb->bit_cnt < n) {
        if (jb->pos >= jb->len || jb->marker_seen) return 0;
        uint8_t b = jb->buf[jb->pos++];
        if (b == 0xFFu) {
            if (jb->pos >= jb->len) return 0;
            uint8_t b2 = jb->buf[jb->pos++];
            if (b2 == 0x00u) {
                /* byte-stuffed literal 0xFF */
            } else if (b2 == 0xFFu) {
                while (jb->pos < jb->len && b2 == 0xFFu) b2 = jb->buf[jb->pos++];
                if (b2 != 0x00u) { jb->marker_seen = b2; return 0; }
            } else {
                jb->marker_seen = b2;
                jb->pos -= 2;
                return 0;
            }
        }
        jb->bit_buf = (jb->bit_buf << 8) | (uint32_t)b;
        jb->bit_cnt += 8;
    }
    return 1;
}

static int jbits_read(JpgBits *jb, int n, int *out) {
    if (n == 0) { *out = 0; return 1; }
    if (!jbits_fill(jb, n)) return 0;
    *out = (int)((jb->bit_buf >> (jb->bit_cnt - n)) & ((1u << n) - 1u));
    jb->bit_cnt -= n;
    return 1;
}

static int jbits_huff_decode(JpgBits *jb, const JpgHuff *h, uint8_t *out_sym) {
    int code = 0;
    for (int l = 1; l <= 16; l++) {
        int bit = 0;
        if (!jbits_read(jb, 1, &bit)) return 0;
        code = (code << 1) | bit;
        if (h->counts[l] > 0 && code <= h->maxcode[l]) {
            int idx = h->valptr[l] + (code - h->mincode[l]);
            if (idx < 0 || idx >= 256) return 0;
            *out_sym = h->syms[idx];
            return 1;
        }
    }
    return 0;
}

static int jpg_extend(int v, int t) {
    if (t <= 0 || t > 16) return 0;
    int vt = 1 << (t - 1);
    return (v < vt) ? (v - (1 << t) + 1) : v;
}

static void jpg_idct_8x8(const float block[64], uint8_t *dst, int dst_stride) {
    static const float c[8][8] = {
        { 0.35355339f,  0.35355339f,  0.35355339f,  0.35355339f,  0.35355339f,  0.35355339f,  0.35355339f,  0.35355339f },
        { 0.49039264f,  0.41573481f,  0.27778512f,  0.09754516f, -0.09754516f, -0.27778512f, -0.41573481f, -0.49039264f },
        { 0.46193977f,  0.19134172f, -0.19134172f, -0.46193977f, -0.46193977f, -0.19134172f,  0.19134172f,  0.46193977f },
        { 0.41573481f, -0.09754516f, -0.49039264f, -0.27778512f,  0.27778512f,  0.49039264f,  0.09754516f, -0.41573481f },
        { 0.35355339f, -0.35355339f, -0.35355339f,  0.35355339f,  0.35355339f, -0.35355339f, -0.35355339f,  0.35355339f },
        { 0.27778512f, -0.49039264f,  0.09754516f,  0.41573481f, -0.41573481f, -0.09754516f,  0.49039264f, -0.27778512f },
        { 0.19134172f, -0.46193977f,  0.46193977f, -0.19134172f, -0.19134172f,  0.46193977f, -0.46193977f,  0.19134172f },
        { 0.09754516f, -0.27778512f,  0.41573481f, -0.49039264f,  0.49039264f, -0.41573481f,  0.27778512f, -0.09754516f }
    };
    float tmp[64];
    for (int y = 0; y < 8; y++) {
        const float *row = block + y * 8;
        for (int x = 0; x < 8; x++) {
            float s = 0.0f;
            for (int u = 0; u < 8; u++) s += row[u] * c[u][x];
            tmp[y * 8 + x] = s;
        }
    }
    for (int x = 0; x < 8; x++) {
        for (int y = 0; y < 8; y++) {
            float s = 0.0f;
            for (int v = 0; v < 8; v++) s += tmp[v * 8 + x] * c[v][y];
            dst[y * dst_stride + x] = clamp_u8((int)lroundf(s + 128.0f));
        }
    }
}

static int decode_jpeg(const uint8_t *data, size_t len, TkmImage *out) {
    if (len < 4 || data[0] != 0xFFu || data[1] != 0xD8u) return 0;

    uint16_t dqt[4][64];
    int      dqt_ok[4] = {0, 0, 0, 0};
    JpgHuff  dht_dc[4], dht_ac[4];
    memset(dqt, 0, sizeof(dqt));
    memset(dht_dc, 0, sizeof(dht_dc));
    memset(dht_ac, 0, sizeof(dht_ac));

    int w = 0, h = 0, ncomp = 0, dri = 0;
    JpgComp comps[3];
    memset(comps, 0, sizeof(comps));
    int saw_sof = 0;

    size_t pos = 2;
    while (pos < len) {
        while (pos < len && data[pos] != 0xFFu) pos++;
        while (pos < len && data[pos] == 0xFFu) pos++;
        if (pos >= len) break;
        uint8_t mk = data[pos++];
        if (mk == 0xD9u) break; /* EOI */
        if (mk == 0x00u || (mk >= 0xD0u && mk <= 0xD8u)) continue;

        if (pos + 2 > len) return 0;
        uint16_t seglen = rd_u16_be(data + pos);
        if (seglen < 2 || pos + seglen > len) return 0;
        const uint8_t *seg = data + pos + 2;
        size_t slen = (size_t)seglen - 2u;
        pos += seglen;

        if (mk == 0xDBu) { /* DQT */
            size_t sp = 0;
            while (sp < slen) {
                uint8_t info = seg[sp++];
                int prec = info >> 4;
                int id   = info & 0x0F;
                if (id >= 4) return 0;
                size_t need = prec ? 128u : 64u;
                if (sp + need > slen) return 0;
                for (int k = 0; k < 64; k++) {
                    dqt[id][k] = prec ? rd_u16_be(seg + sp + k * 2) : (uint16_t)seg[sp + k];
                }
                dqt_ok[id] = 1;
                sp += need;
            }
        } else if (mk == 0xC4u) { /* DHT */
            size_t sp = 0;
            while (sp < slen) {
                if (sp + 17 > slen) return 0;
                uint8_t info = seg[sp++];
                int tc = info >> 4;
                int th = info & 0x0F;
                if (tc > 1 || th >= 4) return 0;
                JpgHuff *ht = (tc == 0) ? &dht_dc[th] : &dht_ac[th];
                memset(ht, 0, sizeof(*ht));
                int tot = 0;
                for (int l = 1; l <= 16; l++) {
                    ht->counts[l] = seg[sp++];
                    tot += ht->counts[l];
                }
                if (tot > 256 || sp + (size_t)tot > slen) return 0;
                if (tot > 0) memcpy(ht->syms, seg + sp, (size_t)tot);
                sp += (size_t)tot;
                int code = 0, ptr = 0;
                for (int l = 1; l <= 16; l++) {
                    if (ht->counts[l] > 0) {
                        ht->valptr[l]  = ptr;
                        ht->mincode[l] = code;
                        ptr  += ht->counts[l];
                        code += ht->counts[l];
                        ht->maxcode[l] = code - 1;
                    } else {
                        ht->maxcode[l] = -1;
                    }
                    code <<= 1;
                }
                ht->valid = 1;
            }
        } else if (mk == 0xDDu) { /* DRI */
            if (slen >= 2) dri = (int)rd_u16_be(seg);
        } else if (mk == 0xC0u) { /* SOF0 */
            if (slen < 6) return 0;
            uint8_t prec = seg[0];
            h = (int)rd_u16_be(seg + 1);
            w = (int)rd_u16_be(seg + 3);
            ncomp = seg[5];
            if (prec != 8 || w <= 0 || h <= 0 || w > 16384 || h > 16384) return 0;
            if ((ncomp != 1 && ncomp != 3) || slen < 6u + (size_t)ncomp * 3u) return 0;
            for (int c = 0; c < ncomp; c++) {
                comps[c].id    = seg[6 + c * 3 + 0];
                comps[c].hs    = seg[6 + c * 3 + 1] >> 4;
                comps[c].vs    = seg[6 + c * 3 + 1] & 0x0F;
                comps[c].qt_id = seg[6 + c * 3 + 2];
                if (comps[c].hs < 1 || comps[c].hs > 2 || comps[c].vs < 1 || comps[c].vs > 2 ||
                    comps[c].qt_id >= 4 || !dqt_ok[comps[c].qt_id]) return 0;
            }
            saw_sof = 1;
        } else if (mk == 0xC1u || mk == 0xC2u) { /* Extended / Progressive unsupported */
            return 0;
        } else if (mk == 0xDAu) { /* SOS */
            if (!saw_sof || slen < 1u) return 0;
            int ns = seg[0];
            if (ns != ncomp || slen < 4u + (size_t)ns * 2u) return 0;
            int scan_order[3] = {0, 1, 2};
            for (int s = 0; s < ns; s++) {
                uint8_t cid = seg[1 + s * 2];
                uint8_t tbl = seg[1 + s * 2 + 1];
                int ci = -1;
                for (int c = 0; c < ncomp; c++) if (comps[c].id == cid) { ci = c; break; }
                if (ci < 0) return 0;
                scan_order[s] = ci;
                comps[ci].dc_id = tbl >> 4;
                comps[ci].ac_id = tbl & 0x0F;
                if (comps[ci].dc_id >= 4 || comps[ci].ac_id >= 4 ||
                    !dht_dc[comps[ci].dc_id].valid || !dht_ac[comps[ci].ac_id].valid) return 0;
            }

            int h_max = 1, v_max = 1;
            for (int c = 0; c < ncomp; c++) {
                if (comps[c].hs > h_max) h_max = comps[c].hs;
                if (comps[c].vs > v_max) v_max = comps[c].vs;
            }
            int mcu_w = h_max * 8, mcu_h = v_max * 8;
            int mcus_x = (w + mcu_w - 1) / mcu_w;
            int mcus_y = (h + mcu_h - 1) / mcu_h;
            int stride_w = mcus_x * mcu_w;
            int stride_h = mcus_y * mcu_h;

            uint8_t *planes[3] = {NULL, NULL, NULL};
            for (int c = 0; c < ncomp; c++) {
                planes[c] = (uint8_t*)calloc((size_t)(mcus_x * comps[c].hs * 8) *
                                             (size_t)(mcus_y * comps[c].vs * 8), 1);
                if (!planes[c]) {
                    for (int j = 0; j < ncomp; j++) free(planes[j]);
                    return 0;
                }
            }

            JpgBits jb = { data, len, pos, 0, 0, 0 };
            int mcu_cnt = 0;
            int dec_ok = 1;
            for (int my = 0; my < mcus_y && dec_ok; my++) {
                for (int mx = 0; mx < mcus_x && dec_ok; mx++) {
                    if (dri > 0 && mcu_cnt > 0 && (mcu_cnt % dri) == 0) {
                        jb.bit_buf = 0; jb.bit_cnt = 0; jb.marker_seen = 0;
                        if (jb.pos + 2 <= jb.len && jb.buf[jb.pos] == 0xFFu &&
                            jb.buf[jb.pos + 1] >= 0xD0u && jb.buf[jb.pos + 1] <= 0xD7u) {
                            jb.pos += 2;
                        }
                        for (int c = 0; c < ncomp; c++) comps[c].dc_pred = 0;
                    }
                    for (int s = 0; s < ns && dec_ok; s++) {
                        int c = scan_order[s];
                        int comp_stride = mcus_x * comps[c].hs * 8;
                        for (int vy = 0; vy < comps[c].vs && dec_ok; vy++) {
                            for (int vx = 0; vx < comps[c].hs && dec_ok; vx++) {
                                float blk[64];
                                memset(blk, 0, sizeof(blk));
                                uint8_t dc_cat = 0;
                                if (!jbits_huff_decode(&jb, &dht_dc[comps[c].dc_id], &dc_cat)) { dec_ok = 0; break; }
                                if (dc_cat > 11) { dec_ok = 0; break; }
                                int bits = 0;
                                if (!jbits_read(&jb, dc_cat, &bits)) { dec_ok = 0; break; }
                                int dc_diff = jpg_extend(bits, dc_cat);
                                comps[c].dc_pred += dc_diff;
                                blk[0] = (float)comps[c].dc_pred * (float)dqt[comps[c].qt_id][0];

                                for (int k = 1; k < 64; ) {
                                    uint8_t rs = 0;
                                    if (!jbits_huff_decode(&jb, &dht_ac[comps[c].ac_id], &rs)) { dec_ok = 0; break; }
                                    if (rs == 0) break; /* EOB */
                                    int run = rs >> 4;
                                    int sz  = rs & 0x0F;
                                    if (sz == 0) {
                                        if (run == 15) { k += 16; continue; } /* ZRL */
                                        break;
                                    }
                                    k += run;
                                    if (k >= 64) { dec_ok = 0; break; }
                                    if (!jbits_read(&jb, sz, &bits)) { dec_ok = 0; break; }
                                    int val = jpg_extend(bits, sz);
                                    blk[JPG_ZZ[k]] = (float)val * (float)dqt[comps[c].qt_id][k];
                                    k++;
                                }
                                if (!dec_ok) break;
                                int bx = (mx * comps[c].hs + vx) * 8;
                                int by = (my * comps[c].vs + vy) * 8;
                                jpg_idct_8x8(blk, planes[c] + (size_t)by * (size_t)comp_stride + (size_t)bx, comp_stride);
                            }
                        }
                    }
                    mcu_cnt++;
                }
            }

            if (!dec_ok) {
                for (int c = 0; c < ncomp; c++) free(planes[c]);
                return 0;
            }
            (void)stride_w; (void)stride_h;

            uint8_t *rgb = (uint8_t*)malloc((size_t)w * (size_t)h * 3);
            if (!rgb) {
                for (int c = 0; c < ncomp; c++) free(planes[c]);
                return 0;
            }
            if (ncomp == 1) {
                int ys = mcus_x * comps[0].hs * 8;
                for (int y = 0; y < h; y++) {
                    for (int x = 0; x < w; x++) {
                        uint8_t g = planes[0][(size_t)y * (size_t)ys + (size_t)x];
                        rgb[((size_t)y * (size_t)w + (size_t)x) * 3 + 0] = g;
                        rgb[((size_t)y * (size_t)w + (size_t)x) * 3 + 1] = g;
                        rgb[((size_t)y * (size_t)w + (size_t)x) * 3 + 2] = g;
                    }
                }
            } else {
                int s0 = mcus_x * comps[0].hs * 8;
                int s1 = mcus_x * comps[1].hs * 8;
                int s2 = mcus_x * comps[2].hs * 8;
                for (int y = 0; y < h; y++) {
                    int y0 = (y * comps[0].vs) / v_max;
                    int y1 = (y * comps[1].vs) / v_max;
                    int y2 = (y * comps[2].vs) / v_max;
                    for (int x = 0; x < w; x++) {
                        int x0 = (x * comps[0].hs) / h_max;
                        int x1 = (x * comps[1].hs) / h_max;
                        int x2 = (x * comps[2].hs) / h_max;
                        float Y  = (float)planes[0][(size_t)y0 * (size_t)s0 + (size_t)x0];
                        float Cb = (float)planes[1][(size_t)y1 * (size_t)s1 + (size_t)x1] - 128.0f;
                        float Cr = (float)planes[2][(size_t)y2 * (size_t)s2 + (size_t)x2] - 128.0f;
                        size_t o = ((size_t)y * (size_t)w + (size_t)x) * 3;
                        rgb[o + 0] = clamp_u8((int)lroundf(Y + 1.402000f * Cr));
                        rgb[o + 1] = clamp_u8((int)lroundf(Y - 0.344136f * Cb - 0.714136f * Cr));
                        rgb[o + 2] = clamp_u8((int)lroundf(Y + 1.772000f * Cb));
                    }
                }
            }
            for (int c = 0; c < ncomp; c++) free(planes[c]);
            out->width = w; out->height = h; out->channels = 3; out->pixels = rgb;
            return 1;
        }
    }
    return 0;
}

/* =========================================================================
   Unified Memory / File / Base64 Image Loaders
   ========================================================================= */
int tkm_image_load_memory(const uint8_t *data, size_t len, TkmImage *out_img) {
    if (!data || len < 4 || !out_img) return 0;
    memset(out_img, 0, sizeof(*out_img));
    if (len >= 8 && data[0] == 137 && data[1] == 'P' && data[2] == 'N' && data[3] == 'G') {
        return decode_png(data, len, out_img);
    }
    if (data[0] == 0xFFu && data[1] == 0xD8u) {
        return decode_jpeg(data, len, out_img);
    }
    if (data[0] == 'B' && data[1] == 'M') {
        return decode_bmp(data, len, out_img);
    }
    if (data[0] == 'P' && (data[1] == '6' || data[1] == '5' || data[1] == '3' || data[1] == '2')) {
        return decode_pnm(data, len, out_img);
    }
    return 0;
}

int tkm_image_load_file(const char *path, TkmImage *out_img) {
    if (!path || !out_img) return 0;
    memset(out_img, 0, sizeof(*out_img));
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return 0; }
    long sz = ftell(f);
    if (sz <= 0 || sz > 256L * 1024L * 1024L || fseek(f, 0, SEEK_SET) != 0) { fclose(f); return 0; }
    uint8_t *buf = (uint8_t*)malloc((size_t)sz);
    if (!buf) { fclose(f); return 0; }
    size_t nread = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    if (nread != (size_t)sz) { free(buf); return 0; }
    int ok = tkm_image_load_memory(buf, (size_t)sz, out_img);
    free(buf);
    return ok;
}

static int b64_val(unsigned char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+' || c == '-') return 62;
    if (c == '/' || c == '_') return 63;
    return -1;
}

int tkm_image_load_base64(const char *b64_or_data_uri, size_t len, TkmImage *out_img) {
    if (!b64_or_data_uri || !out_img) return 0;
    memset(out_img, 0, sizeof(*out_img));
    if (len == 0) len = strlen(b64_or_data_uri);
    const char *p = b64_or_data_uri;
    const char *end = p + len;
    if (len >= 5 && !strncmp(p, "data:", 5)) {
        const char *comma = (const char*)memchr(p, ',', len);
        if (!comma) return 0;
        p = comma + 1;
    }
    size_t rem = (size_t)(end - p);
    uint8_t *raw = (uint8_t*)malloc((rem * 3) / 4 + 8);
    if (!raw) return 0;
    size_t w = 0;
    uint32_t acc = 0;
    int bits = 0;
    for (const char *q = p; q < end; q++) {
        unsigned char ch = (unsigned char)*q;
        if (isspace(ch) || ch == '=') continue;
        int v = b64_val(ch);
        if (v < 0) { free(raw); return 0; }
        acc = (acc << 6) | (uint32_t)v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            raw[w++] = (uint8_t)((acc >> bits) & 0xFFu);
        }
    }
    int ok = tkm_image_load_memory(raw, w, out_img);
    free(raw);
    return ok;
}

/* =========================================================================
   Bilinear Resizing, Float NHWC Conversion & SmolVLM / Qwen2-VL Preprocessing
   ========================================================================= */
int tkm_image_resize_rgb(const TkmImage *src, int dst_w, int dst_h, TkmImage *out_dst) {
    if (!src || !src->pixels || src->width <= 0 || src->height <= 0 ||
        dst_w <= 0 || dst_h <= 0 || !out_dst) return 0;
    uint8_t *dst = (uint8_t*)malloc((size_t)dst_w * (size_t)dst_h * 3);
    if (!dst) return 0;
    if (src->width == dst_w && src->height == dst_h) {
        memcpy(dst, src->pixels, (size_t)dst_w * (size_t)dst_h * 3);
        out_dst->width = dst_w; out_dst->height = dst_h; out_dst->channels = 3; out_dst->pixels = dst;
        return 1;
    }
    float sx = (float)src->width  / (float)dst_w;
    float sy = (float)src->height / (float)dst_h;
    for (int y = 0; y < dst_h; y++) {
        float fy = ((float)y + 0.5f) * sy - 0.5f;
        if (fy < 0.0f) fy = 0.0f;
        int y0 = (int)floorf(fy);
        int y1 = y0 + 1;
        if (y0 >= src->height) y0 = src->height - 1;
        if (y1 >= src->height) y1 = src->height - 1;
        float wy = fy - (float)y0;
        for (int x = 0; x < dst_w; x++) {
            float fx = ((float)x + 0.5f) * sx - 0.5f;
            if (fx < 0.0f) fx = 0.0f;
            int x0 = (int)floorf(fx);
            int x1 = x0 + 1;
            if (x0 >= src->width) x0 = src->width - 1;
            if (x1 >= src->width) x1 = src->width - 1;
            float wx = fx - (float)x0;
            const uint8_t *p00 = src->pixels + ((size_t)y0 * (size_t)src->width + (size_t)x0) * 3;
            const uint8_t *p01 = src->pixels + ((size_t)y0 * (size_t)src->width + (size_t)x1) * 3;
            const uint8_t *p10 = src->pixels + ((size_t)y1 * (size_t)src->width + (size_t)x0) * 3;
            const uint8_t *p11 = src->pixels + ((size_t)y1 * (size_t)src->width + (size_t)x1) * 3;
            uint8_t *dp = dst + ((size_t)y * (size_t)dst_w + (size_t)x) * 3;
            for (int c = 0; c < 3; c++) {
                float v = (1.0f - wy) * ((1.0f - wx) * p00[c] + wx * p01[c]) +
                          wy          * ((1.0f - wx) * p10[c] + wx * p11[c]);
                dp[c] = clamp_u8((int)lroundf(v));
            }
        }
    }
    out_dst->width = dst_w; out_dst->height = dst_h; out_dst->channels = 3; out_dst->pixels = dst;
    return 1;
}

void tkm_image_to_float_nhwc(const TkmImage *img, const float mean[3], const float stdv[3], float *out_nhwc) {
    if (!img || !img->pixels || !out_nhwc) return;
    float m[3] = { mean ? mean[0] : 0.5f, mean ? mean[1] : 0.5f, mean ? mean[2] : 0.5f };
    float s[3] = { (stdv && stdv[0] > 0.f) ? stdv[0] : 0.5f,
                   (stdv && stdv[1] > 0.f) ? stdv[1] : 0.5f,
                   (stdv && stdv[2] > 0.f) ? stdv[2] : 0.5f };
    size_t npix = (size_t)img->width * (size_t)img->height;
    for (size_t i = 0; i < npix; i++) {
        out_nhwc[i * 3 + 0] = (img->pixels[i * 3 + 0] / 255.0f - m[0]) / s[0];
        out_nhwc[i * 3 + 1] = (img->pixels[i * 3 + 1] / 255.0f - m[1]) / s[1];
        out_nhwc[i * 3 + 2] = (img->pixels[i * 3 + 2] / 255.0f - m[2]) / s[2];
    }
}

int tkm_image_from_float_nhwc(const float *nhwc, int width, int height,
                              const float mean[3], const float stdv[3], TkmImage *out_img) {
    if (!nhwc || width <= 0 || height <= 0 || !out_img) return 0;
    float m[3] = { mean ? mean[0] : 0.5f, mean ? mean[1] : 0.5f, mean ? mean[2] : 0.5f };
    float s[3] = { (stdv && stdv[0] > 0.f) ? stdv[0] : 0.5f,
                   (stdv && stdv[1] > 0.f) ? stdv[1] : 0.5f,
                   (stdv && stdv[2] > 0.f) ? stdv[2] : 0.5f };
    size_t npix = (size_t)width * (size_t)height;
    uint8_t *px = (uint8_t*)malloc(npix * 3u);
    if (!px) return 0;
    for (size_t i = 0; i < npix; i++) {
        for (int c = 0; c < 3; c++) {
            float v = (nhwc[i * 3u + (size_t)c] * s[c] + m[c]) * 255.0f;
            if (!(v == v)) v = 0.0f; /* NaN guard */
            if (v < 0.0f)   v = 0.0f;
            if (v > 255.0f) v = 255.0f;
            px[i * 3u + (size_t)c] = (uint8_t)(v + 0.5f);
        }
    }
    out_img->width    = width;
    out_img->height   = height;
    out_img->channels = 3;
    out_img->pixels   = px;
    return 1;
}

int tkm_image_preprocess_smolvlm(
    const TkmImage *src,
    int             patch_img_size,
    int             max_longest_edge,
    int             do_split,
    float         **out_crops_nhwc,
    int            *out_num_crops,
    int            *out_rows,
    int            *out_cols) {
    if (!src || !src->pixels || src->width <= 0 || src->height <= 0 ||
        patch_img_size <= 0 || !out_crops_nhwc || !out_num_crops || !out_rows || !out_cols) return 0;
    *out_crops_nhwc = NULL;
    *out_num_crops = 0;
    *out_rows = 0;
    *out_cols = 0;

    static const float mean[3] = { 0.5f, 0.5f, 0.5f };
    static const float stdv[3] = { 0.5f, 0.5f, 0.5f };
    size_t crop_elems = (size_t)patch_img_size * (size_t)patch_img_size * 3u;

    int rows = 0, cols = 0;
    if (do_split && (src->width > patch_img_size || src->height > patch_img_size)) {
        int lim = (max_longest_edge > patch_img_size) ? max_longest_edge : (patch_img_size * 4);
        int longest = (src->width > src->height) ? src->width : src->height;
        double scale = (longest > lim) ? ((double)lim / (double)longest) : 1.0;
        int tw = (int)lround(src->width * scale);
        int th = (int)lround(src->height * scale);
        cols = (tw + patch_img_size - 1) / patch_img_size;
        rows = (th + patch_img_size - 1) / patch_img_size;
        if (cols < 1) cols = 1;
        if (rows < 1) rows = 1;
        if (cols > 6) cols = 6;
        if (rows > 6) rows = 6;
        if (rows == 1 && cols == 1) { rows = 0; cols = 0; }
    }

    int num_crops = (rows > 0 && cols > 0) ? (rows * cols + 1) : 1;
    float *crops = (float*)malloc((size_t)num_crops * crop_elems * sizeof(float));
    if (!crops) return 0;

    if (rows > 0 && cols > 0) {
        int full_w = cols * patch_img_size;
        int full_h = rows * patch_img_size;
        TkmImage full_res = {0, 0, 0, NULL};
        if (!tkm_image_resize_rgb(src, full_w, full_h, &full_res)) { free(crops); return 0; }
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {
                float *dst_c = crops + (size_t)(r * cols + c) * crop_elems;
                for (int py = 0; py < patch_img_size; py++) {
                    const uint8_t *sp = full_res.pixels +
                        (((size_t)(r * patch_img_size + py)) * (size_t)full_w + (size_t)(c * patch_img_size)) * 3u;
                    float *dp = dst_c + (size_t)py * (size_t)patch_img_size * 3u;
                    for (int px = 0; px < patch_img_size * 3; px++) {
                        dp[px] = (sp[px] / 255.0f - 0.5f) / 0.5f;
                    }
                }
            }
        }
        tkm_image_free(&full_res);
    }

    TkmImage glob = {0, 0, 0, NULL};
    if (!tkm_image_resize_rgb(src, patch_img_size, patch_img_size, &glob)) { free(crops); return 0; }
    tkm_image_to_float_nhwc(&glob, mean, stdv, crops + (size_t)(num_crops - 1) * crop_elems);
    tkm_image_free(&glob);

    *out_crops_nhwc = crops;
    *out_num_crops = num_crops;
    *out_rows = rows;
    *out_cols = cols;
    return 1;
}

static int round_to_factor(double v, int factor) {
    int r = (int)lround(v / (double)factor) * factor;
    return (r < factor) ? factor : r;
}

int tkm_image_preprocess_qwen2vl(
    const TkmImage *src,
    int             patch_size,
    int             merge_size,
    int             min_pixels,
    int             max_pixels,
    float         **out_nhwc,
    int            *out_img_h,
    int            *out_img_w,
    int            *out_grid_h,
    int            *out_grid_w,
    int            *out_num_vis_tokens) {
    if (!src || !src->pixels || src->width <= 0 || src->height <= 0 ||
        patch_size <= 0 || merge_size <= 0 || !out_nhwc) return 0;
    *out_nhwc = NULL;
    if (out_img_h) *out_img_h = 0;
    if (out_img_w) *out_img_w = 0;
    if (out_grid_h) *out_grid_h = 0;
    if (out_grid_w) *out_grid_w = 0;
    if (out_num_vis_tokens) *out_num_vis_tokens = 0;

    int factor = patch_size * merge_size;
    if (min_pixels <= 0) min_pixels = 56 * 56;
    if (max_pixels < min_pixels) max_pixels = 28 * 28 * 256;

    int h = src->height;
    int w = src->width;
    int h_bar = round_to_factor((double)h, factor);
    int w_bar = round_to_factor((double)w, factor);
    double pix = (double)h_bar * (double)w_bar;
    if (pix > (double)max_pixels) {
        double beta = sqrt((double)(h * w) / (double)max_pixels);
        h_bar = ((int)floor((double)h / beta / (double)factor)) * factor;
        w_bar = ((int)floor((double)w / beta / (double)factor)) * factor;
        if (h_bar < factor) h_bar = factor;
        if (w_bar < factor) w_bar = factor;
    } else if (pix < (double)min_pixels) {
        double beta = sqrt((double)min_pixels / (double)(h * w));
        h_bar = ((int)ceil((double)h * beta / (double)factor)) * factor;
        w_bar = ((int)ceil((double)w * beta / (double)factor)) * factor;
    }

    TkmImage resized = {0, 0, 0, NULL};
    if (!tkm_image_resize_rgb(src, w_bar, h_bar, &resized)) return 0;

    static const float clip_mean[3] = { 0.48145466f, 0.4578275f, 0.40821073f };
    static const float clip_std[3]  = { 0.26862954f, 0.26130258f, 0.27577711f };
    size_t elems = (size_t)h_bar * (size_t)w_bar * 3u;
    float *nhwc = (float*)malloc(elems * sizeof(float));
    if (!nhwc) {
        tkm_image_free(&resized);
        return 0;
    }
    tkm_image_to_float_nhwc(&resized, clip_mean, clip_std, nhwc);
    tkm_image_free(&resized);

    int gh = h_bar / patch_size;
    int gw = w_bar / patch_size;
    int nvis = (gh / merge_size) * (gw / merge_size);

    *out_nhwc = nhwc;
    if (out_img_h) *out_img_h = h_bar;
    if (out_img_w) *out_img_w = w_bar;
    if (out_grid_h) *out_grid_h = gh;
    if (out_grid_w) *out_grid_w = gw;
    if (out_num_vis_tokens) *out_num_vis_tokens = nvis;
    return 1;
}

int tkm_build_qwen2vl_mrope_positions(
    const int32_t  *tokens,
    int             seq_len,
    int32_t         image_token_id,
    int             merged_grid_h,
    int             merged_grid_w,
    int32_t        *out_pos_thw) {
    if (!tokens || seq_len <= 0 || !out_pos_thw) return 0;
    int pos = 0;
    int i = 0;
    int nvis = merged_grid_h * merged_grid_w;
    while (i < seq_len) {
        if (tokens[i] == image_token_id && nvis > 0 && i + nvis <= seq_len) {
            int base = pos;
            for (int r = 0; r < merged_grid_h; r++) {
                for (int c = 0; c < merged_grid_w; c++) {
                    int idx = i + r * merged_grid_w + c;
                    out_pos_thw[idx * 3 + 0] = base;
                    out_pos_thw[idx * 3 + 1] = base + r;
                    out_pos_thw[idx * 3 + 2] = base + c;
                }
            }
            int adv = (merged_grid_h > merged_grid_w) ? merged_grid_h : merged_grid_w;
            pos = base + (adv > 0 ? adv : 1);
            i += nvis;
        } else {
            out_pos_thw[i * 3 + 0] = pos;
            out_pos_thw[i * 3 + 1] = pos;
            out_pos_thw[i * 3 + 2] = pos;
            pos++;
            i++;
        }
    }
    return 1;
}
