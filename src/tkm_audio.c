// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Copyright (c) 2026 BSODsystem32

/*
 * src/tkm_audio.c -- Standalone Zero-Dependency Pure-C Audio Codec & Whisper Mel Frontend
 */
#include "tkm_audio.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static uint16_t aud_rd_u16(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static uint32_t aud_rd_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static void aud_wr_u16(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static void aud_wr_u32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

void tkm_audio_free(TkmAudio *audio) {
    if (!audio) return;
    free(audio->samples);
    memset(audio, 0, sizeof(*audio));
}

/* =========================================================================
   1. Pure-C RIFF/WAVE Decoder, Base64 URI Loader & WAV Serializer
   ========================================================================= */
int tkm_audio_load_wav_memory(const uint8_t *data, size_t len, TkmAudio *out_audio) {
    if (!data || len < 44 || !out_audio) return 0;
    memset(out_audio, 0, sizeof(*out_audio));

    if (memcmp(data, "RIFF", 4) != 0 || memcmp(data + 8, "WAVE", 4) != 0) return 0;

    int fmt_tag = 0, channels = 0, sample_rate = 0, bits_per_sample = 0;
    const uint8_t *pcm_ptr = NULL;
    size_t pcm_bytes = 0;

    size_t pos = 12;
    while (pos + 8 <= len) {
        const uint8_t *cid = data + pos;
        uint32_t csz = aud_rd_u32(data + pos + 4);
        pos += 8;
        size_t avail = len - pos;
        size_t body_sz = (csz <= avail) ? (size_t)csz : avail;

        if (memcmp(cid, "fmt ", 4) == 0 && body_sz >= 16) {
            fmt_tag         = (int)aud_rd_u16(data + pos + 0);
            channels        = (int)aud_rd_u16(data + pos + 2);
            sample_rate     = (int)aud_rd_u32(data + pos + 4);
            bits_per_sample = (int)aud_rd_u16(data + pos + 14);
            if (fmt_tag == 0xFFFE && body_sz >= 40) {
                /* WAVE_FORMAT_EXTENSIBLE: subformat GUID first uint16_t */
                fmt_tag = (int)aud_rd_u16(data + pos + 24);
            }
            if (pcm_ptr) break;
        } else if (memcmp(cid, "data", 4) == 0) {
            pcm_ptr   = data + pos;
            pcm_bytes = body_sz;
            if (fmt_tag != 0) break;
        }
        size_t adv = (size_t)csz + ((csz & 1u) ? 1u : 0u);
        if (adv > len - pos) break;
        pos += adv;
    }

    if (!pcm_ptr || channels <= 0 || channels > 32 || sample_rate <= 0) return 0;
    if (!((fmt_tag == 1 && (bits_per_sample == 8 || bits_per_sample == 16 || bits_per_sample == 24 || bits_per_sample == 32)) ||
          (fmt_tag == 3 && (bits_per_sample == 32 || bits_per_sample == 64)))) {
        return 0;
    }

    size_t bytes_per_smp = (size_t)(bits_per_sample / 8);
    size_t frame_bytes   = bytes_per_smp * (size_t)channels;
    size_t num_frames    = pcm_bytes / frame_bytes;
    if (num_frames == 0) return 0;

    float *mono = (float*)malloc(num_frames * sizeof(float));
    if (!mono) return 0;

    float inv_ch = 1.0f / (float)channels;
    for (size_t i = 0; i < num_frames; i++) {
        const uint8_t *fp = pcm_ptr + i * frame_bytes;
        double acc = 0.0;
        for (int c = 0; c < channels; c++) {
            const uint8_t *sp = fp + (size_t)c * bytes_per_smp;
            double v = 0.0;
            if (fmt_tag == 1) {
                if (bits_per_sample == 8) {
                    v = ((double)sp[0] - 128.0) / 128.0;
                } else if (bits_per_sample == 16) {
                    int16_t s16 = (int16_t)aud_rd_u16(sp);
                    v = (double)s16 / 32768.0;
                } else if (bits_per_sample == 24) {
                    int32_t s24 = (int32_t)((uint32_t)sp[0] | ((uint32_t)sp[1] << 8) | ((uint32_t)sp[2] << 16));
                    if (s24 & 0x800000) s24 |= ~0xFFFFFF;
                    v = (double)s24 / 8388608.0;
                } else {
                    int32_t s32 = (int32_t)aud_rd_u32(sp);
                    v = (double)s32 / 2147483648.0;
                }
            } else {
                if (bits_per_sample == 32) {
                    float vf = 0.0f;
                    uint32_t u = aud_rd_u32(sp);
                    memcpy(&vf, &u, sizeof(float));
                    v = isfinite(vf) ? (double)vf : 0.0;
                } else {
                    double vd = 0.0;
                    uint64_t u = (uint64_t)aud_rd_u32(sp) | ((uint64_t)aud_rd_u32(sp + 4) << 32);
                    memcpy(&vd, &u, sizeof(double));
                    v = isfinite(vd) ? vd : 0.0;
                }
            }
            acc += v;
        }
        float m = (float)(acc * (double)inv_ch);
        if (m >  1.0f) m =  1.0f;
        if (m < -1.0f) m = -1.0f;
        mono[i] = m;
    }

    out_audio->sample_rate = sample_rate;
    out_audio->channels    = 1;
    out_audio->num_samples = num_frames;
    out_audio->samples     = mono;
    return 1;
}

int tkm_audio_load_wav_file(const char *path, TkmAudio *out_audio) {
    if (!path || !out_audio) return 0;
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return 0; }
    long sz = ftell(f);
    if (sz < 44 || fseek(f, 0, SEEK_SET) != 0) { fclose(f); return 0; }
    uint8_t *buf = (uint8_t*)malloc((size_t)sz);
    if (!buf) { fclose(f); return 0; }
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) { free(buf); fclose(f); return 0; }
    fclose(f);
    int ok = tkm_audio_load_wav_memory(buf, (size_t)sz, out_audio);
    free(buf);
    return ok;
}

static int aud_b64_val(unsigned char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+' || c == '-') return 62;
    if (c == '/' || c == '_') return 63;
    return -1;
}

int tkm_audio_load_wav_base64(const char *b64_or_data_uri, size_t len, TkmAudio *out_audio) {
    if (!b64_or_data_uri || !out_audio) return 0;
    if (len == 0) len = strlen(b64_or_data_uri);
    const char *p = b64_or_data_uri;
    const char *end = b64_or_data_uri + len;
    const char *comma = (const char*)memchr(p, ',', len < 128 ? len : 128);
    if (comma && strncmp(p, "data:", 5) == 0) p = comma + 1;

    size_t max_out = ((size_t)(end - p) * 3u) / 4u + 4u;
    uint8_t *raw = (uint8_t*)malloc(max_out);
    if (!raw) return 0;
    size_t out_n = 0;
    uint32_t acc = 0;
    int bits = 0;
    for (; p < end; p++) {
        unsigned char ch = (unsigned char)*p;
        if (ch == '=' || ch == '\0') break;
        int v = aud_b64_val(ch);
        if (v < 0) continue;
        acc = (acc << 6) | (uint32_t)v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            raw[out_n++] = (uint8_t)((acc >> bits) & 0xFFu);
        }
    }
    int ok = tkm_audio_load_wav_memory(raw, out_n, out_audio);
    free(raw);
    return ok;
}

int tkm_audio_save_wav_memory(const TkmAudio *audio, int bits_per_sample,
                              uint8_t **out_bytes, size_t *out_len) {
    if (!audio || !audio->samples || audio->num_samples == 0 || audio->sample_rate <= 0 || !out_bytes || !out_len) return 0;
    if (bits_per_sample != 16 && bits_per_sample != 32) bits_per_sample = 16;
    uint16_t fmt_tag = (bits_per_sample == 32) ? 3u : 1u;
    size_t bps       = (size_t)(bits_per_sample / 8);
    size_t data_sz   = audio->num_samples * bps;
    if (data_sz > 0x7FFFFFF0u) return 0;
    size_t total_sz  = 44u + data_sz;

    uint8_t *buf = (uint8_t*)malloc(total_sz);
    if (!buf) return 0;
    memcpy(buf + 0, "RIFF", 4);
    aud_wr_u32(buf + 4, (uint32_t)(total_sz - 8u));
    memcpy(buf + 8, "WAVE", 4);
    memcpy(buf + 12, "fmt ", 4);
    aud_wr_u32(buf + 16, 16u);
    aud_wr_u16(buf + 20, fmt_tag);
    aud_wr_u16(buf + 22, 1u);
    aud_wr_u32(buf + 24, (uint32_t)audio->sample_rate);
    aud_wr_u32(buf + 28, (uint32_t)((size_t)audio->sample_rate * bps));
    aud_wr_u16(buf + 32, (uint16_t)bps);
    aud_wr_u16(buf + 34, (uint16_t)bits_per_sample);
    memcpy(buf + 36, "data", 4);
    aud_wr_u32(buf + 40, (uint32_t)data_sz);

    uint8_t *dp = buf + 44;
    for (size_t i = 0; i < audio->num_samples; i++) {
        float s = audio->samples[i];
        if (s >  1.0f) s =  1.0f;
        if (s < -1.0f) s = -1.0f;
        if (bits_per_sample == 16) {
            int iv = (int)lrintf(s * 32767.0f);
            if (iv >  32767) iv =  32767;
            if (iv < -32768) iv = -32768;
            aud_wr_u16(dp + i * 2u, (uint16_t)(int16_t)iv);
        } else {
            uint32_t u = 0;
            memcpy(&u, &s, sizeof(float));
            aud_wr_u32(dp + i * 4u, u);
        }
    }
    *out_bytes = buf;
    *out_len   = total_sz;
    return 1;
}

int tkm_audio_save_wav_file(const char *path, const TkmAudio *audio, int bits_per_sample) {
    if (!path) return 0;
    uint8_t *bytes = NULL;
    size_t len = 0;
    if (!tkm_audio_save_wav_memory(audio, bits_per_sample, &bytes, &len)) return 0;
    FILE *f = fopen(path, "wb");
    if (!f) { free(bytes); return 0; }
    int ok = (fwrite(bytes, 1, len, f) == len);
    fclose(f);
    free(bytes);
    return ok;
}

/* =========================================================================
   2. Anti-Aliased Windowed-Sinc Polyphase Resampler
   ========================================================================= */
int tkm_audio_resample(const TkmAudio *src, int target_sample_rate, TkmAudio *out_dst) {
    if (!src || !src->samples || src->num_samples == 0 || src->sample_rate <= 0 ||
        target_sample_rate <= 0 || !out_dst) return 0;
    memset(out_dst, 0, sizeof(*out_dst));

    if (src->sample_rate == target_sample_rate) {
        float *cp = (float*)malloc(src->num_samples * sizeof(float));
        if (!cp) return 0;
        memcpy(cp, src->samples, src->num_samples * sizeof(float));
        out_dst->sample_rate = target_sample_rate;
        out_dst->channels    = 1;
        out_dst->num_samples = src->num_samples;
        out_dst->samples     = cp;
        return 1;
    }

    double ratio = (double)target_sample_rate / (double)src->sample_rate;
    size_t dst_n = (size_t)llround((double)src->num_samples * ratio);
    if (dst_n == 0) dst_n = 1;
    float *dst = (float*)malloc(dst_n * sizeof(float));
    if (!dst) return 0;

    double cutoff = (ratio < 1.0) ? (ratio * 0.94) : 0.94;
    int half_win  = (ratio < 1.0) ? (int)ceil(16.0 / ratio) : 16;
    if (half_win > 256) half_win = 256;
    double inv_ratio = (double)src->sample_rate / (double)target_sample_rate;
    size_t src_n = src->num_samples;

    for (size_t i = 0; i < dst_n; i++) {
        double src_pos = (double)i * inv_ratio;
        long center    = (long)floor(src_pos);
        long k0        = center - half_win + 1;
        long k1        = center + half_win;
        double sum     = 0.0;
        double wsum    = 0.0;
        for (long k = k0; k <= k1; k++) {
            double x = src_pos - (double)k;
            double u = x / (double)half_win;
            if (fabs(u) >= 1.0) continue;
            /* Blackman window */
            double win = 0.42 + 0.5 * cos(M_PI * u) + 0.08 * cos(2.0 * M_PI * u);
            double px  = M_PI * cutoff * x;
            double snc = (fabs(px) < 1e-9) ? cutoff : (sin(px) / (M_PI * x));
            double w   = win * snc;
            wsum += w;
            if (k >= 0 && (size_t)k < src_n) {
                sum += (double)src->samples[k] * w;
            }
        }
        dst[i] = (wsum > 1e-12) ? (float)(sum / wsum) : 0.0f;
    }

    out_dst->sample_rate = target_sample_rate;
    out_dst->channels    = 1;
    out_dst->num_samples = dst_n;
    out_dst->samples     = dst;
    return 1;
}

/* =========================================================================
   3. Exact N=400 Stockham Mixed-Radix (4x4x5x5) RFFT & Slaney Mel Filterbank
   ========================================================================= */
typedef struct {
    int    init;
    double w_re[400];
    double w_im[400];
    float  hann[400];
} TkmRfft400Tables;

static TkmRfft400Tables g_rfft400;
#ifdef _WIN32
static volatile LONG g_rfft400_state = 0; /* 0=uninit, 1=init, 2=ready */
#else
static int g_rfft400_state = 0;
#endif

static void ensure_rfft400_tables(void) {
#ifdef _WIN32
    if (InterlockedCompareExchange(&g_rfft400_state, 0, 0) == 2) return;
    if (InterlockedCompareExchange(&g_rfft400_state, 1, 0) == 0) {
        for (int k = 0; k < 400; k++) {
            double ang = -2.0 * M_PI * (double)k / 400.0;
            g_rfft400.w_re[k] = cos(ang);
            g_rfft400.w_im[k] = sin(ang);
            g_rfft400.hann[k] = (float)(0.5 * (1.0 - cos(2.0 * M_PI * (double)k / 400.0)));
        }
        g_rfft400.init = 1;
        InterlockedExchange(&g_rfft400_state, 2);
    } else {
        while (InterlockedCompareExchange(&g_rfft400_state, 0, 0) != 2) {
            SwitchToThread();
        }
    }
#else
    if (__atomic_load_n(&g_rfft400_state, __ATOMIC_ACQUIRE) == 2) return;
    int expected = 0;
    if (__atomic_compare_exchange_n(&g_rfft400_state, &expected, 1, 0,
                                    __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
        for (int k = 0; k < 400; k++) {
            double ang = -2.0 * M_PI * (double)k / 400.0;
            g_rfft400.w_re[k] = cos(ang);
            g_rfft400.w_im[k] = sin(ang);
            g_rfft400.hann[k] = (float)(0.5 * (1.0 - cos(2.0 * M_PI * (double)k / 400.0)));
        }
        g_rfft400.init = 1;
        __atomic_store_n(&g_rfft400_state, 2, __ATOMIC_RELEASE);
    } else {
        while (__atomic_load_n(&g_rfft400_state, __ATOMIC_ACQUIRE) != 2) {
        }
    }
#endif
}

static void stockham_stage_400(const double *src_re, const double *src_im,
                               double *dst_re, double *dst_im,
                               int radix, int L_in) {
    int L_out = L_in * radix;
    int M     = 400 / L_out;
    int r_step = 400 / radix;
    for (int m = 0; m < M; m++) {
        for (int k = 0; k < L_in; k++) {
            double tre[5], tim[5];
            for (int p = 0; p < radix; p++) {
                int idx = (m + p * M) * L_in + k;
                double xr = src_re[idx], xi = src_im[idx];
                int tw = (p * k * M) % 400;
                if (tw == 0) {
                    tre[p] = xr;
                    tim[p] = xi;
                } else {
                    double wr = g_rfft400.w_re[tw], wi = g_rfft400.w_im[tw];
                    tre[p] = xr * wr - xi * wi;
                    tim[p] = xr * wi + xi * wr;
                }
            }
            if (radix == 4) {
                /* Exact radix-4 butterfly: W_4^1 = -i, W_4^2 = -1, W_4^3 = +i */
                double s0r = tre[0] + tre[2], s0i = tim[0] + tim[2];
                double d0r = tre[0] - tre[2], d0i = tim[0] - tim[2];
                double s1r = tre[1] + tre[3], s1i = tim[1] + tim[3];
                double d1r = tre[1] - tre[3], d1i = tim[1] - tim[3];
                int base = m * L_out + k;
                dst_re[base + 0 * L_in] = s0r + s1r; dst_im[base + 0 * L_in] = s0i + s1i;
                dst_re[base + 1 * L_in] = d0r + d1i; dst_im[base + 1 * L_in] = d0i - d1r;
                dst_re[base + 2 * L_in] = s0r - s1r; dst_im[base + 2 * L_in] = s0i - s1i;
                dst_re[base + 3 * L_in] = d0r - d1i; dst_im[base + 3 * L_in] = d0i + d1r;
            } else {
                int base = m * L_out + k;
                for (int q = 0; q < 5; q++) {
                    double sr = tre[0], si = tim[0];
                    for (int p = 1; p < 5; p++) {
                        int tw = ((p * q) % 5) * r_step;
                        double wr = g_rfft400.w_re[tw], wi = g_rfft400.w_im[tw];
                        sr += tre[p] * wr - tim[p] * wi;
                        si += tre[p] * wi + tim[p] * wr;
                    }
                    dst_re[base + q * L_in] = sr;
                    dst_im[base + q * L_in] = si;
                }
            }
        }
    }
}

void tkm_audio_rfft400(const float in_time[400], float out_re[201], float out_im[201]) {
    ensure_rfft400_tables();
    double re0[400], im0[400], re1[400], im1[400];
    for (int i = 0; i < 400; i++) {
        re0[i] = (double)in_time[i];
        im0[i] = 0.0;
    }
    stockham_stage_400(re0, im0, re1, im1, 4, 1);
    stockham_stage_400(re1, im1, re0, im0, 4, 4);
    stockham_stage_400(re0, im0, re1, im1, 5, 16);
    stockham_stage_400(re1, im1, re0, im0, 5, 80);
    for (int k = 0; k <= 200; k++) {
        out_re[k] = (float)re0[k];
        out_im[k] = (float)im0[k];
    }
}

static double slaney_hz_to_mel(double hz) {
    const double f_sp = 200.0 / 3.0;
    const double min_log_hz = 1000.0;
    const double min_log_mel = min_log_hz / f_sp;
    const double logstep = log(6.4) / 27.0;
    if (hz < min_log_hz) return hz / f_sp;
    return min_log_mel + log(hz / min_log_hz) / logstep;
}

static double slaney_mel_to_hz(double mel) {
    const double f_sp = 200.0 / 3.0;
    const double min_log_hz = 1000.0;
    const double min_log_mel = min_log_hz / f_sp;
    const double logstep = log(6.4) / 27.0;
    if (mel < min_log_mel) return f_sp * mel;
    return min_log_hz * exp(logstep * (mel - min_log_mel));
}

int tkm_audio_slaney_mel_filters(int n_mels, int sample_rate, int n_fft, float *out_filters) {
    if ((n_mels <= 0 || n_mels > 256) || sample_rate <= 0 || n_fft <= 0 || !out_filters) return 0;
    int n_freqs = n_fft / 2 + 1;
    double f_min = 0.0;
    double f_max = 0.5 * (double)sample_rate;
    double mel_min = slaney_hz_to_mel(f_min);
    double mel_max = slaney_hz_to_mel(f_max);

    double f_pts[260];
    for (int i = 0; i < n_mels + 2; i++) {
        double m = mel_min + (mel_max - mel_min) * (double)i / (double)(n_mels + 1);
        f_pts[i] = slaney_mel_to_hz(m);
    }

    for (int m = 0; m < n_mels; m++) {
        double f_left   = f_pts[m];
        double f_center = f_pts[m + 1];
        double f_right  = f_pts[m + 2];
        double d_down   = f_center - f_left;
        double d_up     = f_right  - f_center;
        double enorm    = 2.0 / (f_right - f_left);
        float *row      = out_filters + (size_t)m * (size_t)n_freqs;
        for (int k = 0; k < n_freqs; k++) {
            double fk    = (double)k * (double)sample_rate / (double)n_fft;
            double lower = (d_down > 0.0) ? ((fk - f_left) / d_down) : 0.0;
            double upper = (d_up   > 0.0) ? ((f_right - fk) / d_up)  : 0.0;
            double w     = (lower < upper) ? lower : upper;
            if (w < 0.0) w = 0.0;
            row[k] = (float)(w * enorm);
        }
    }
    return 1;
}

/* =========================================================================
   4. OpenAI Whisper Log-Mel Spectrogram Extractor ([n_frames, n_mels])
   ========================================================================= */
int tkm_audio_whisper_log_mel(
    const TkmAudio *src,
    int             n_mels,
    int             n_frames_target,
    float         **out_mel_tm,
    int            *out_frames) {
    if (!src || !src->samples || src->num_samples == 0 || !out_mel_tm || !out_frames) return 0;
    if (n_mels <= 0) n_mels = 80;
    if (n_frames_target <= 0) n_frames_target = TKM_WHISPER_N_FRAMES;

    ensure_rfft400_tables();

    TkmAudio resampled = {0};
    const float *wav_16k = src->samples;
    size_t wav_len       = src->num_samples;
    if (src->sample_rate != TKM_WHISPER_SAMPLE_RATE) {
        if (!tkm_audio_resample(src, TKM_WHISPER_SAMPLE_RATE, &resampled)) return 0;
        wav_16k = resampled.samples;
        wav_len = resampled.num_samples;
    }

    size_t target_samples = (size_t)n_frames_target * (size_t)TKM_WHISPER_HOP_LENGTH;
    if (target_samples < 400) target_samples = 400;
    int pad = TKM_WHISPER_N_FFT / 2; /* 200 */
    size_t padded_len = target_samples + (size_t)(2 * pad);

    float *x_pad = (float*)calloc(padded_len, sizeof(float));
    float *fb    = (float*)malloc((size_t)n_mels * 201u * sizeof(float));
    float *mel   = (float*)malloc((size_t)n_frames_target * (size_t)n_mels * sizeof(float));
    if (!x_pad || !fb || !mel) {
        free(x_pad); free(fb); free(mel);
        tkm_audio_free(&resampled);
        return 0;
    }

    size_t copy_n = (wav_len < target_samples) ? wav_len : target_samples;
    memcpy(x_pad + pad, wav_16k, copy_n * sizeof(float));
    tkm_audio_free(&resampled);

    /* Center reflect padding of 200 samples on both ends */
    for (int i = 0; i < pad; i++) {
        size_t l_idx = (size_t)(pad - i);
        if (l_idx >= target_samples) l_idx = target_samples - 1;
        x_pad[i] = x_pad[pad + l_idx];

        long r_off = (long)target_samples - 2 - i;
        if (r_off < 0) r_off = 0;
        x_pad[pad + target_samples + (size_t)i] = x_pad[pad + (size_t)r_off];
    }

    if (!tkm_audio_slaney_mel_filters(n_mels, TKM_WHISPER_SAMPLE_RATE, TKM_WHISPER_N_FFT, fb)) {
        free(x_pad); free(fb); free(mel);
        return 0;
    }

    float global_max = -1e30f;
    float win_frame[400], fre[201], fim[201], pwr[201];
    for (int t = 0; t < n_frames_target; t++) {
        const float *seg = x_pad + (size_t)t * (size_t)TKM_WHISPER_HOP_LENGTH;
        for (int n = 0; n < 400; n++) {
            win_frame[n] = seg[n] * g_rfft400.hann[n];
        }
        tkm_audio_rfft400(win_frame, fre, fim);
        for (int k = 0; k <= 200; k++) {
            pwr[k] = fre[k] * fre[k] + fim[k] * fim[k];
        }
        float *mrow = mel + (size_t)t * (size_t)n_mels;
        for (int m = 0; m < n_mels; m++) {
            const float *f_m = fb + (size_t)m * 201u;
            double e = 0.0;
            for (int k = 0; k <= 200; k++) e += (double)f_m[k] * (double)pwr[k];
            if (e < 1e-10) e = 1e-10;
            float lv = (float)log10(e);
            mrow[m] = lv;
            if (lv > global_max) global_max = lv;
        }
    }

    float floor_val = global_max - 8.0f;
    size_t tot = (size_t)n_frames_target * (size_t)n_mels;
    for (size_t i = 0; i < tot; i++) {
        float v = mel[i];
        if (v < floor_val) v = floor_val;
        mel[i] = (v + 4.0f) * 0.25f;
    }

    free(x_pad);
    free(fb);
    *out_mel_tm = mel;
    *out_frames = n_frames_target;
    return 1;
}
