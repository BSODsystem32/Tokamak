// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Copyright (c) 2026 BSODsystem32

/*
 * include/tkm_image.h -- Standalone Zero-Dependency Pure-C Image Codec & VLM Preprocessor
 *   Optional companion module (NOT compiled into libtkm.so / tkm.dll):
 *     1. Native Pure-C decoders for PNG (RFC 1950/1951 DEFLATE + filters),
 *        Baseline JPEG (SOF0 1-ch / 3-ch YCbCr 4:4:4, 4:2:2, 4:2:0), BMP (24/32-bit), & PPM/PGM
 *     2. Base64 / data:image/...;base64 URI decoding & PNG/PPM serialization
 *     3. Bilinear RGB resizing, NHWC float <-> RGB conversion, SmolVLM/Qwen2-VL preprocessing & M-RoPE positions
 */
#ifndef TKM_IMAGE_H
#define TKM_IMAGE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int      width;
    int      height;
    int      channels; /* Always 3 (RGB uint8_t row-major HxWx3) */
    uint8_t *pixels;
} TkmImage;

int  tkm_image_load_memory(const uint8_t *data, size_t len, TkmImage *out_img);
int  tkm_image_load_file(const char *path, TkmImage *out_img);
int  tkm_image_load_base64(const char *b64_or_data_uri, size_t len, TkmImage *out_img);
void tkm_image_free(TkmImage *img);

int  tkm_image_save_ppm(const char *path, const TkmImage *img);
int  tkm_image_save_png(const char *path, const TkmImage *img);
int  tkm_image_save_png_memory(const TkmImage *img, uint8_t **out_bytes, size_t *out_len);

int  tkm_image_resize_rgb(const TkmImage *src, int dst_w, int dst_h, TkmImage *out_dst);
void tkm_image_to_float_nhwc(const TkmImage *img, const float mean[3], const float stdv[3], float *out_nhwc);
int  tkm_image_from_float_nhwc(const float *nhwc, int width, int height,
                               const float mean[3], const float stdv[3], TkmImage *out_img);

int  tkm_image_preprocess_smolvlm(
    const TkmImage *src,
    int             patch_img_size,
    int             max_longest_edge,
    int             do_split,
    float         **out_crops_nhwc,
    int            *out_num_crops,
    int            *out_rows,
    int            *out_cols);

int  tkm_image_preprocess_qwen2vl(
    const TkmImage *src,
    int             patch_size,        /* default 14 */
    int             merge_size,        /* default 2 */
    int             min_pixels,        /* default 56*56 */
    int             max_pixels,        /* default 28*28*256 */
    float         **out_nhwc,
    int            *out_img_h,
    int            *out_img_w,
    int            *out_grid_h,
    int            *out_grid_w,
    int            *out_num_vis_tokens);

int  tkm_build_qwen2vl_mrope_positions(
    const int32_t  *tokens,
    int             seq_len,
    int32_t         image_token_id,
    int             merged_grid_h,
    int             merged_grid_w,
    int32_t        *out_pos_thw);      /* [seq_len * 3]: (t, h, w) per token */

#ifdef __cplusplus
}
#endif

#endif /* TKM_IMAGE_H */
