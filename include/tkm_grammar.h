// SPDX-License-Identifier: MPL-2.0-no-copyleft-exception
// Copyright (c) 2026 BSODsystem32

/*
 * include/tkm_grammar.h -- Standalone Pure-C EBNF & JSON Schema Constrained Decoding Engine
 *   Optional companion module (NOT compiled into libtkm.so / tkm.dll) for:
 *     1. Compiling JSON Schema (OpenAI response_format: json_object / json_schema) or EBNF
 *        grammars into a byte-level pushdown automaton
 *     2. Fast Vocabulary Byte-Trie + 64-entry state-hash LRU bitmask generation aligned with TkmTokenizer IDs
 *     3. Zero-rebuild GPU logits masking via tkm_runtime_set_vocab_bitmask()
 */
#ifndef TKM_GRAMMAR_H
#define TKM_GRAMMAR_H

#include "tkm_tokenizer.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct TkmGrammar         TkmGrammar;
typedef struct TkmVocabTrie       TkmVocabTrie;
typedef struct TkmGrammarSnapshot TkmGrammarSnapshot;

TkmVocabTrie *tkm_vocab_trie_build(const TkmTokenizer *tok);
void          tkm_vocab_trie_free(TkmVocabTrie *trie);

TkmGrammar *tkm_grammar_from_ebnf(const TkmTokenizer *tok, const char *ebnf_text);
TkmGrammar *tkm_grammar_from_json_schema(const TkmTokenizer *tok,
                                         const char *schema_json, size_t schema_len);
TkmGrammar *tkm_grammar_json_object(const TkmTokenizer *tok);

TkmGrammar *tkm_grammar_from_ebnf_with_trie(const TkmTokenizer *tok,
                                            const TkmVocabTrie *shared_trie,
                                            const char *ebnf_text);
TkmGrammar *tkm_grammar_from_json_schema_with_trie(const TkmTokenizer *tok,
                                                   const TkmVocabTrie *shared_trie,
                                                   const char *schema_json, size_t schema_len);
TkmGrammar *tkm_grammar_json_object_with_trie(const TkmTokenizer *tok,
                                              const TkmVocabTrie *shared_trie);

void        tkm_grammar_free(TkmGrammar *g);
void        tkm_grammar_reset(TkmGrammar *g);

int         tkm_grammar_compute_bitmask(TkmGrammar *g, uint32_t *out_bitmask, int vocab_size);
int         tkm_grammar_accept_token(TkmGrammar *g, int32_t token_id);
int         tkm_grammar_is_complete(const TkmGrammar *g);

/* v12.3.0 Lightweight Snapshot / Restore & Speculative Draft Filtering */
TkmGrammarSnapshot *tkm_grammar_snapshot_create(const TkmGrammar *g);
void                tkm_grammar_snapshot_capture(const TkmGrammar *g, TkmGrammarSnapshot *snap);
void                tkm_grammar_snapshot_restore(TkmGrammar *g, const TkmGrammarSnapshot *snap);
void                tkm_grammar_snapshot_free(TkmGrammarSnapshot *snap);
int                 tkm_grammar_filter_spec_draft(TkmGrammar *g,
                                                  const int32_t *draft_tokens, int num_draft,
                                                  uint32_t *out_step_bitmasks, int vocab_size);

#ifdef __cplusplus
}
#endif

#endif /* TKM_GRAMMAR_H */
