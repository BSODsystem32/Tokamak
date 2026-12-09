// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Copyright (c) 2026 BSODsystem32
// tests/tkm_audit_audio.c -- First-Principles Pure-C Audio Codec, Resampler, N=400 RFFT & Whisper Mel Audit

#include "tkm_audit.h"
#include "tkm_audio.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static void aud_put_u16(uint8_t *p, uint16_t v) { p[0] = (uint8_t)(v & 0xFFu); p[1] = (uint8_t)((v >> 8) & 0xFFu); }
static void aud_put_u32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu); p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu); p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static void encode_base64_str(const uint8_t *src, size_t len, char *out) {
    static const char tbl[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    size_t j = 0;
    for (size_t i = 0; i < len; i += 3) {
        uint32_t v = ((uint32_t)src[i] << 16) |
                     ((i + 1 < len ? (uint32_t)src[i + 1] : 0u) << 8) |
                     (i + 2 < len ? (uint32_t)src[i + 2] : 0u);
        out[j++] = tbl[(v >> 18) & 63];
        out[j++] = tbl[(v >> 12) & 63];
        out[j++] = (i + 1 < len) ? tbl[(v >> 6) & 63] : '=';
        out[j++] = (i + 2 < len) ? tbl[v & 63] : '=';
    }
    out[j] = '\0';
}

int tkm_run_audio_audit(int verbose) {
    int fails = 0;
    printf("=========================================================================================\n");
    printf("  PURE-C AUDIO & WHISPER FRONTEND AUDIT (WAV Codecs, Resampler, RFFT-400, Slaney Mel)    \n");
    printf("=========================================================================================\n");

    /* 1. 16-bit & 32-bit float WAV memory round-trip + Base64 data URI */
    {
        size_t N = 1600;
        TkmAudio orig = { 16000, 1, N, (float*)malloc(N * sizeof(float)) };
        for (size_t i = 0; i < N; i++) {
            orig.samples[i] = 0.7f * sinf((float)(2.0 * M_PI * 440.0 * (double)i / 16000.0));
        }
        uint8_t *wav16 = NULL, *wav32 = NULL;
        size_t len16 = 0, len32 = 0;
        int ok16 = tkm_audio_save_wav_memory(&orig, 16, &wav16, &len16);
        int ok32 = tkm_audio_save_wav_memory(&orig, 32, &wav32, &len32);
        TkmAudio dec16 = {0}, dec32 = {0}, dec_b64 = {0};
        if (!ok16 || !ok32 ||
            !tkm_audio_load_wav_memory(wav16, len16, &dec16) ||
            !tkm_audio_load_wav_memory(wav32, len32, &dec32)) {
            printf("  [FAIL] Audio 1: WAV 16-bit/32-bit round-trip decode failed\n");
            fails++;
        } else {
            float err16 = 0.0f, err32 = 0.0f;
            for (size_t i = 0; i < N; i++) {
                float d1 = fabsf(orig.samples[i] - dec16.samples[i]);
                float d2 = fabsf(orig.samples[i] - dec32.samples[i]);
                if (d1 > err16) err16 = d1;
                if (d2 > err32) err32 = d2;
            }
            size_t b64_cap = (len16 * 4u) / 3u + 64u;
            char *uri = (char*)malloc(b64_cap);
            strcpy(uri, "data:audio/wav;base64,");
            encode_base64_str(wav16, len16, uri + strlen(uri));
            int ok_uri = tkm_audio_load_wav_base64(uri, strlen(uri), &dec_b64);
            free(uri);
            if (!ok_uri || err16 > 5e-5f || err32 > 1e-7f || dec_b64.num_samples != N) {
                printf("  [FAIL] Audio 1: err16=%.2e err32=%.2e ok_uri=%d\n", err16, err32, ok_uri);
                fails++;
            } else if (verbose) {
                printf("  [PASS] Audio 1: WAV PCM16 (max_err=%.2e), Float32 (max_err=%.2e) & Base64 URI\n", err16, err32);
            }
        }
        free(wav16); free(wav32);
        tkm_audio_free(&orig); tkm_audio_free(&dec16); tkm_audio_free(&dec32); tkm_audio_free(&dec_b64);
    }

    /* 2. Stereo 24-bit PCM with JUNK chunk -> mono downmix */
    {
        size_t N = 256;
        size_t data_sz = N * 2u * 3u;
        size_t junk_sz = 12u;
        size_t tot_sz  = 12u + (8u + junk_sz) + (8u + 16u) + (8u + data_sz);
        uint8_t *buf = (uint8_t*)calloc(tot_sz, 1);
        memcpy(buf, "RIFF", 4); aud_put_u32(buf + 4, (uint32_t)(tot_sz - 8u)); memcpy(buf + 8, "WAVE", 4);
        memcpy(buf + 12, "JUNK", 4); aud_put_u32(buf + 16, (uint32_t)junk_sz);
        uint8_t *fmt = buf + 12 + 8 + junk_sz;
        memcpy(fmt, "fmt ", 4); aud_put_u32(fmt + 4, 16u);
        aud_put_u16(fmt + 8, 1u); aud_put_u16(fmt + 10, 2u);
        aud_put_u32(fmt + 12, 44100u); aud_put_u32(fmt + 16, 44100u * 6u);
        aud_put_u16(fmt + 20, 6u); aud_put_u16(fmt + 22, 24u);
        uint8_t *dc = fmt + 24;
        memcpy(dc, "data", 4); aud_put_u32(dc + 4, (uint32_t)data_sz);
        uint8_t *dp = dc + 8;
        for (size_t i = 0; i < N; i++) {
            int32_t l =  2097152; /* +0.25 */
            int32_t r = -6291456; /* -0.75 -> mono average = -0.25 */
            dp[i * 6 + 0] = (uint8_t)(l & 0xFF); dp[i * 6 + 1] = (uint8_t)((l >> 8) & 0xFF); dp[i * 6 + 2] = (uint8_t)((l >> 16) & 0xFF);
            dp[i * 6 + 3] = (uint8_t)(r & 0xFF); dp[i * 6 + 4] = (uint8_t)((r >> 8) & 0xFF); dp[i * 6 + 5] = (uint8_t)((r >> 16) & 0xFF);
        }
        TkmAudio a24 = {0};
        if (!tkm_audio_load_wav_memory(buf, tot_sz, &a24) || a24.sample_rate != 44100 ||
            a24.num_samples != N || fabsf(a24.samples[10] - (-0.25f)) > 1e-5f) {
            printf("  [FAIL] Audio 2: Stereo 24-bit + JUNK chunk decode mismatch\n");
            fails++;
        } else if (verbose) {
            printf("  [PASS] Audio 2: Stereo 24-bit PCM + JUNK chunk mono downmix exact (-0.25)\n");
        }
        tkm_audio_free(&a24);
        free(buf);
    }

    /* 3. Exact N=400 Stockham Mixed-Radix RFFT vs O(N^2) FP64 Direct DFT */
    {
        float x[400], fre[201], fim[201];
        for (int n = 0; n < 400; n++) {
            x[n] = 0.6f * cosf((float)(2.0 * M_PI * 13.0 * n / 400.0))
                 - 0.35f * sinf((float)(2.0 * M_PI * 77.0 * n / 400.0))
                 + 0.15f * cosf((float)(2.0 * M_PI * 199.0 * n / 400.0 + 0.37));
        }
        tkm_audio_rfft400(x, fre, fim);
        double max_err = 0.0;
        for (int k = 0; k <= 200; k++) {
            double dre = 0.0, dim = 0.0;
            for (int n = 0; n < 400; n++) {
                double ang = -2.0 * M_PI * (double)(k * n) / 400.0;
                dre += (double)x[n] * cos(ang);
                dim += (double)x[n] * sin(ang);
            }
            double er = fabs((double)fre[k] - dre);
            double ei = fabs((double)fim[k] - dim);
            if (er > max_err) max_err = er;
            if (ei > max_err) max_err = ei;
        }
        if (max_err > 5e-5) {
            printf("  [FAIL] Audio 3: Stockham RFFT-400 vs FP64 DFT max_err=%.3e\n", max_err);
            fails++;
        } else if (verbose) {
            printf("  [PASS] Audio 3: Stockham RFFT-400 vs O(N^2) FP64 DFT (max_err=%.3e)\n", max_err);
        }
    }

    /* 4. Windowed-Sinc Resampler (48 kHz -> 16 kHz) preserves 1 kHz tone & suppresses 12 kHz alias */
    {
        size_t N48 = 4800; /* 0.1 s @ 48 kHz */
        TkmAudio s48 = { 48000, 1, N48, (float*)malloc(N48 * sizeof(float)) };
        for (size_t i = 0; i < N48; i++) {
            double t = (double)i / 48000.0;
            s48.samples[i] = (float)(0.5 * sin(2.0 * M_PI * 1000.0 * t) + 0.5 * sin(2.0 * M_PI * 12000.0 * t));
        }
        TkmAudio d16 = {0};
        if (!tkm_audio_resample(&s48, 16000, &d16) || d16.num_samples != 1600) {
            printf("  [FAIL] Audio 4: Resampler 48k->16k failed\n");
            fails++;
        } else {
            double max_interior_err = 0.0;
            for (size_t i = 64; i < 1600 - 64; i++) {
                double t = (double)i / 16000.0;
                double ref = 0.5 * sin(2.0 * M_PI * 1000.0 * t);
                double e = fabs((double)d16.samples[i] - ref);
                if (e > max_interior_err) max_interior_err = e;
            }
            if (max_interior_err > 1.5e-2) {
                printf("  [FAIL] Audio 4: Resampler 48k->16k anti-alias err=%.4f\n", max_interior_err);
                fails++;
            } else if (verbose) {
                printf("  [PASS] Audio 4: Blackman-Sinc Resampler 48k->16k (1kHz pass + 12kHz stop max_err=%.4f)\n", max_interior_err);
            }
        }
        tkm_audio_free(&s48);
        tkm_audio_free(&d16);
    }

    /* 5. Slaney 80/128-bin Mel Filterbank & Whisper Log-Mel Spectrogram Invariants */
    {
        size_t N16 = 16000; /* 1.0 s @ 16 kHz -> 100 frames */
        TkmAudio tone = { 16000, 1, N16, (float*)malloc(N16 * sizeof(float)) };
        for (size_t i = 0; i < N16; i++) {
            tone.samples[i] = 0.8f * sinf((float)(2.0 * M_PI * 1000.0 * (double)i / 16000.0));
        }
        float *mel80 = NULL, *mel128 = NULL;
        int f80 = 0, f128 = 0;
        int ok80  = tkm_audio_whisper_log_mel(&tone, 80,  100, &mel80,  &f80);
        int ok128 = tkm_audio_whisper_log_mel(&tone, 128, 100, &mel128, &f128);
        if (!ok80 || !ok128 || f80 != 100 || f128 != 100) {
            printf("  [FAIL] Audio 5: Whisper log-Mel extraction failed\n");
            fails++;
        } else {
            float min80 = 1e30f, max80 = -1e30f;
            int peak_bin = 0;
            float peak_val = -1e30f;
            for (int i = 0; i < 100 * 80; i++) {
                if (mel80[i] < min80) min80 = mel80[i];
                if (mel80[i] > max80) max80 = mel80[i];
            }
            for (int m = 0; m < 80; m++) {
                float v = mel80[50 * 80 + m];
                if (v > peak_val) { peak_val = v; peak_bin = m; }
            }
            /* Dynamic range after clamp(max - 8.0) and (x + 4)/4 is bounded by 8.0 / 4.0 = 2.0,
               and 1000 Hz on Slaney 80-mel [0..8000 Hz] sits right around mel bin 25..28 */
            if (!isfinite(min80) || !isfinite(max80) || fabsf((max80 - min80) - 2.0f) > 1e-4f ||
                peak_bin < 23 || peak_bin > 30) {
                printf("  [FAIL] Audio 5: Log-Mel invariants span=%.4f peak_bin=%d\n", max80 - min80, peak_bin);
                fails++;
            } else if (verbose) {
                printf("  [PASS] Audio 5: Whisper 80/128-Mel Slaney Spectrogram (span=%.4f, 1kHz peak_bin=%d)\n",
                       max80 - min80, peak_bin);
            }
        }
        free(mel80); free(mel128);
        tkm_audio_free(&tone);
    }

    printf("-----------------------------------------------------------------------------------------\n");
    printf("  Pure-C Audio & Whisper Frontend Summary: %d failure(s)\n", fails);
    printf("=========================================================================================\n\n");
    return fails;
}
