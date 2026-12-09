// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Copyright (c) 2026 BSODsystem32

/*
 * examples/hf_whisper_asr.c -- Pure-C OpenAI Whisper Speech-to-Text Runner
 *   Zero Python, Zero librosa/ffmpeg, Pure-C RIFF/WAVE + Slaney Mel Frontend +
 *   CUDA-Graph Accelerated Conv1D Audio Encoder & CrossGQA Text Decoder.
 */
#include "hf_whisper_common.h"

static void print_whisper_usage(const char *prog) {
    printf("Tokamak Pure-C OpenAI Whisper Speech-to-Text Runner (v11.0.0)\n"
           "Usage: %s --model <whisper_dir_or_gguf> --audio <speech.wav> [options]\n\n"
           "Options:\n"
           "  --model <path>        HuggingFace Whisper directory or .gguf file\n"
           "  --audio <wav_path>    Input WAV audio file (8/16/24/32-bit PCM or IEEE float, any sample rate)\n"
           "  --lang <code>         Language code for multilingual Whisper (default: en)\n"
           "  --translate           Translate speech to English instead of transcribing\n"
           "  --timestamps          Allow Whisper timestamp tokens in output\n"
           "  --quant <mode>        Weight precision: fp16 (default) | w8a16 | w4a16\n"
           "  --kv-quant <mode>     Decoder KV-Cache precision: fp16 (default) | int8\n"
           "  --group-size <N>      Quantization group size (default 128)\n"
           "  --temp <float>        Sampling temperature (default 0.0 greedy)\n"
           "  --max-tokens <N>      Max generated tokens per 30s chunk (default 224)\n"
           "  --json                Emit OpenAI /v1/audio/transcriptions compatible JSON\n"
           "  --emit-dsl <prefix>   Save synthesized <prefix>_encoder.tkm and <prefix>_decoder.tkm\n",
           prog);
}

static void print_json_escaped(const char *s) {
    putchar('"');
    for (; s && *s; s++) {
        unsigned char c = (unsigned char)*s;
        if (c == '"') fputs("\\\"", stdout);
        else if (c == '\\') fputs("\\\\", stdout);
        else if (c == '\n') fputs("\\n", stdout);
        else if (c == '\r') fputs("\\r", stdout);
        else if (c == '\t') fputs("\\t", stdout);
        else if (c < 0x20) printf("\\u%04x", (unsigned)c);
        else putchar((int)c);
    }
    putchar('"');
}

int main(int argc, char **argv) {
    hf_setup_utf8_console(&argc, &argv);

    const char *model_path = NULL;
    const char *audio_path = NULL;
    const char *lang_code  = "en";
    const char *quant_cli  = "fp16";
    const char *kv_cli     = "fp16";
    const char *emit_dsl   = NULL;
    int translate          = 0;
    int timestamps         = 0;
    int group_ovr          = 0;
    int max_tokens         = 224;
    int json_out           = 0;
    float temp             = 0.0f;

    for (int i = 1; i < argc; i++) {
        if ((!strcmp(argv[i], "--model") || !strcmp(argv[i], "--model-dir")) && i + 1 < argc) model_path = argv[++i];
        else if ((!strcmp(argv[i], "--audio") || !strcmp(argv[i], "--file") || !strcmp(argv[i], "-f")) && i + 1 < argc) audio_path = argv[++i];
        else if ((!strcmp(argv[i], "--lang") || !strcmp(argv[i], "--language")) && i + 1 < argc) lang_code = argv[++i];
        else if (!strcmp(argv[i], "--translate")) translate = 1;
        else if (!strcmp(argv[i], "--timestamps")) timestamps = 1;
        else if (!strcmp(argv[i], "--quant") && i + 1 < argc) quant_cli = argv[++i];
        else if (!strcmp(argv[i], "--kv-quant") && i + 1 < argc) kv_cli = argv[++i];
        else if (!strcmp(argv[i], "--group-size") && i + 1 < argc) group_ovr = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--temp") && i + 1 < argc) temp = strtof(argv[++i], NULL);
        else if (!strcmp(argv[i], "--max-tokens") && i + 1 < argc) max_tokens = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--json")) json_out = 1;
        else if (!strcmp(argv[i], "--emit-dsl") && i + 1 < argc) emit_dsl = argv[++i];
        else if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) {
            print_whisper_usage(argv[0]);
            return 0;
        }
    }

    if (!model_path || !audio_path) {
        print_whisper_usage(argv[0]);
        return 1;
    }

    TkmAudio wav;
    if (!tkm_audio_load_wav_file(audio_path, &wav)) {
        fprintf(stderr, "[Whisper Error] Failed to load WAV file: %s\n", audio_path);
        return 1;
    }
    double dur_sec = (double)wav.num_samples / (double)wav.sample_rate;

    double t_init0 = hf_now_ms();
    HfWhisperContext ctx;
    if (!hf_whisper_init(model_path, quant_cli, kv_cli, group_ovr, emit_dsl, &ctx)) {
        fprintf(stderr, "[Whisper Error] Failed to initialize Whisper Encoder+Decoder from %s\n", model_path);
        tkm_audio_free(&wav);
        return 1;
    }
    double init_ms = hf_now_ms() - t_init0;

    if (!json_out) {
        printf("=== [Tokamak v11.0.0 Pure-C OpenAI Whisper ASR] ===\n");
        printf("  Model : d_model=%d | enc=%dL/%dH | dec=%dL/%dH | mels=%d | vocab=%d | init=%.1f ms\n",
               ctx.cfg.d_model, ctx.cfg.encoder_layers, ctx.cfg.encoder_heads,
               ctx.cfg.decoder_layers, ctx.cfg.decoder_heads,
               ctx.cfg.num_mel_bins, ctx.cfg.vocab_size, init_ms);
        printf("  Audio : %s (%.2f s @ %d Hz, %zu samples)\n",
               audio_path, dur_sec, wav.sample_rate, wav.num_samples);
    }

    char *transcript = (char*)malloc(65536u);
    if (!transcript) {
        hf_whisper_free(&ctx);
        tkm_audio_free(&wav);
        return 1;
    }

    double mel_ms = 0.0, enc_ms = 0.0, dec_ms = 0.0;
    int gen_toks = 0;
    int ok = hf_whisper_transcribe_audio(&ctx, &wav, lang_code, translate, timestamps,
                                         temp, max_tokens, transcript, 65536u,
                                         &mel_ms, &enc_ms, &dec_ms, &gen_toks);
    if (!ok) {
        fprintf(stderr, "[Whisper Error] Transcription failed.\n");
        free(transcript);
        hf_whisper_free(&ctx);
        tkm_audio_free(&wav);
        return 1;
    }

    double total_ms = mel_ms + enc_ms + dec_ms;
    double rtf = (dur_sec > 0.0) ? ((total_ms / 1000.0) / dur_sec) : 0.0;

    if (json_out) {
        printf("{\"text\":");
        print_json_escaped(transcript);
        printf(",\"duration\":%.3f,\"rtf\":%.5f}\n", dur_sec, rtf);
    } else {
        printf("\nTranscript:\n%s\n\n", transcript);
        printf("[Perf] Mel: %.2f ms | Encoder: %.2f ms | Decoder: %.2f ms (%d tok, %.1f tok/s) | Total: %.2f ms (RTF=%.4fx)\n",
               mel_ms, enc_ms, dec_ms, gen_toks,
               (dec_ms > 0.0 && gen_toks > 0) ? ((double)gen_toks * 1000.0 / dec_ms) : 0.0,
               total_ms, rtf);
    }

    free(transcript);
    hf_whisper_free(&ctx);
    tkm_audio_free(&wav);
    return 0;
}
