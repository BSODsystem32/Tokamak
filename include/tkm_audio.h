// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Copyright (c) 2026 BSODsystem32

/*
 * include/tkm_audio.h -- Standalone Zero-Dependency Pure-C Audio Codec & Whisper Mel Frontend
 *   Optional companion module (NOT compiled into libtkm.so / tkm.dll):
 *     1. Native Pure-C RIFF/WAVE decoder & encoder (8/16/24/32-bit PCM, 32/64-bit IEEE Float,
 *        WAVE_FORMAT_EXTENSIBLE, multi-channel mono downmix, Base64 / data:audio/wav URI)
 *     2. Anti-aliased Blackman-Harris windowed-sinc polyphase resampler (arbitrary SR -> 16 kHz)
 *     3. Exact N=400 Stockham mixed-radix (4x4x5x5) RFFT/STFT & 80/128-bin Slaney Mel Filterbank
 *     4. OpenAI Whisper log-Mel spectrogram extractor ([T, n_mels] row-major for DSL Conv1D)
 */
#ifndef TKM_AUDIO_H
#define TKM_AUDIO_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TKM_WHISPER_SAMPLE_RATE  16000
#define TKM_WHISPER_N_FFT        400
#define TKM_WHISPER_HOP_LENGTH   160
#define TKM_WHISPER_CHUNK_SEC    30
#define TKM_WHISPER_N_SAMPLES    480000
#define TKM_WHISPER_N_FRAMES     3000

typedef struct {
    int     sample_rate; /* Hz (e.g. 16000, 44100, 48000) */
    int     channels;    /* Always 1 after load (mono downmixed) */
    size_t  num_samples; /* Number of mono float samples in [-1.0, 1.0] */
    float  *samples;
} TkmAudio;

int  tkm_audio_load_wav_memory(const uint8_t *data, size_t len, TkmAudio *out_audio);
int  tkm_audio_load_wav_file(const char *path, TkmAudio *out_audio);
int  tkm_audio_load_wav_base64(const char *b64_or_data_uri, size_t len, TkmAudio *out_audio);
void tkm_audio_free(TkmAudio *audio);

int  tkm_audio_save_wav_memory(const TkmAudio *audio, int bits_per_sample,
                               uint8_t **out_bytes, size_t *out_len);
int  tkm_audio_save_wav_file(const char *path, const TkmAudio *audio, int bits_per_sample);

int  tkm_audio_resample(const TkmAudio *src, int target_sample_rate, TkmAudio *out_dst);

void tkm_audio_rfft400(const float in_time[400], float out_re[201], float out_im[201]);

int  tkm_audio_slaney_mel_filters(int n_mels, int sample_rate, int n_fft, float *out_filters);

int  tkm_audio_whisper_log_mel(
    const TkmAudio *src,
    int             n_mels,          /* 80 (Whisper v1/v2/tiny/base/small/medium) or 128 (large-v3/turbo) */
    int             n_frames_target, /* <= 0 defaults to 3000 (30.0s Whisper chunk) */
    float         **out_mel_tm,      /* Caller frees; row-major [n_frames, n_mels] */
    int            *out_frames);

#ifdef __cplusplus
}
#endif

#endif /* TKM_AUDIO_H */
