// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Copyright (c) 2026 BSODsystem32

/*
 * include/tkm_tokenizer.h -- Standalone Zero-Dependency Pure-C BPE Tokenizer
 *   Optional companion module (NOT compiled into libtkm.so / tkm.dll) for:
 *     1. Direct HuggingFace tokenizer.json & .gguf tokenizer parsing (ByteLevel & SentencePiece BPE + added_tokens)
 *     2. Lossless UTF-8 ByteLevel / SentencePiece encoding & priority-ranked BPE merging
 *     3. Stateful streaming UTF-8 decoding (safe for multi-byte CJK / emoji tokens)
 *     4. ChatML (<|im_start|>), Llama-3 (<|begin_of_text|>), & Idefics3/SmolVLM prompt formatting
 */
#ifndef TKM_TOKENIZER_H
#define TKM_TOKENIZER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct TkmTokenizer TkmTokenizer;

typedef enum {
    TKM_CHAT_AUTO = 0,
    TKM_CHAT_RAW,
    TKM_CHAT_CHATML,   /* Qwen2.5 / SmolLM2: <|im_start|>role\ncontent<|im_end|>\n */
    TKM_CHAT_LLAMA3,   /* Llama-3 / 3.2: <|begin_of_text|><|start_header_id|>role<|end_header_id|>\n\n... */
    TKM_CHAT_IDEFICS3  /* SmolVLM / Idefics3: <|im_start|>User: ...<end_of_utterance>\nAssistant: */
} TkmChatTemplate;

typedef struct {
    uint8_t pending[8];
    int     pending_len;
} TkmUtf8Stream;

/* Lifecycle & Introspection */
TkmTokenizer   *tkm_tokenizer_load(const char *tokenizer_json_path);
TkmTokenizer   *tkm_tokenizer_load_buffer(const char *json_data, size_t json_len);
TkmTokenizer   *tkm_tokenizer_from_arrays(
    const char         *tokenizer_model, /* "gpt2" (ByteLevel BPE) or "llama" (SentencePiece BPE) */
    const char         *pre_type,        /* optional "qwen2", "llama3", "smollm", etc. */
    const char * const *tokens,
    const size_t       *token_lens,
    const int32_t      *token_types,     /* optional GGUF token_type: 1=normal, 3=control, 4=user_defined, 6=byte */
    const float        *token_scores,    /* optional GGUF scores for SentencePiece BPE when merges==NULL */
    size_t              num_tokens,
    const char * const *merges,
    const size_t       *merge_lens,
    size_t              num_merges,
    int32_t             bos_id,
    int32_t             eos_id);
TkmTokenizer   *tkm_tokenizer_load_gguf(const char *gguf_path);
void            tkm_tokenizer_free(TkmTokenizer *tok);

int             tkm_tokenizer_vocab_size(const TkmTokenizer *tok);
int32_t         tkm_tokenizer_bos_id(const TkmTokenizer *tok);
int32_t         tkm_tokenizer_eos_id(const TkmTokenizer *tok);
int32_t         tkm_tokenizer_token_to_id(const TkmTokenizer *tok, const char *literal_str);
int             tkm_tokenizer_is_special(const TkmTokenizer *tok, int32_t id);
const uint8_t  *tkm_tokenizer_token_bytes(const TkmTokenizer *tok, int32_t id, size_t *out_len);
TkmChatTemplate tkm_tokenizer_detect_chat_template(const TkmTokenizer *tok);

/* Encoding & Decoding */
size_t          tkm_tokenizer_encode(const TkmTokenizer *tok, const char *text,
                                     int add_bos, int parse_special,
                                     int32_t *out_ids, size_t max_ids);

size_t          tkm_tokenizer_decode(const TkmTokenizer *tok, const int32_t *ids, size_t num_ids,
                                     int skip_special, char *out_utf8, size_t out_cap);

/* Stateful Streaming UTF-8 Token-by-Token Decoder */
void            tkm_utf8_stream_init(TkmUtf8Stream *st);
size_t          tkm_tokenizer_decode_stream(const TkmTokenizer *tok, TkmUtf8Stream *st,
                                            int32_t id, int skip_special,
                                            char *out_utf8, size_t out_cap);
size_t          tkm_utf8_stream_flush(TkmUtf8Stream *st, char *out_utf8, size_t out_cap);

/* Chat Prompt Formatting Helper */
size_t          tkm_chat_format_turn(const TkmTokenizer *tok, TkmChatTemplate tmpl,
                                     const char *system_prompt, const char *user_prompt,
                                     int is_first_turn, char *out_buf, size_t out_cap);

#ifdef __cplusplus
}
#endif

#endif /* TKM_TOKENIZER_H */
