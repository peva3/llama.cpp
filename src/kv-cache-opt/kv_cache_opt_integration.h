#pragma once
/**
 * KV Cache Optimizations - Integration Helpers
 * 
 * This file provides integration points for MiniCache, Q-Filters,
 * LagKV, and AsymKV into llama.cpp's KV cache system.
 */

#include "minicache.h"
#include "qfilters.h"
#include "lagkv.h"
#include "asymkv.h"
#include <cstdint>

namespace kv_cache_opt {

/**
 * Check if token should be kept based on Q-Filters
 * Returns true if token should be written to cache
 */
inline bool should_keep_token(
    const float* query,
    const float* key,
    int n_embd,
    QFilter* qfilter,
    float threshold = 0.5f
) {
    if (!qfilter) return true;
    return qfilter->should_keep(query, key, n_embd, threshold);
}

/**
 * Apply MiniCache layer merging to KV cache
 * Merges KV states from adjacent layers
 */
inline void apply_minicache_merge(
    MiniCacheMerger* merger,
    const float* keys[],
    const float* values[],
    int n_layers,
    int n_tokens,
    int n_embd,
    float* merged_keys,
    float* merged_values
) {
    if (!merger) return;
    merger->merge_kv_layers(
        keys, values, n_layers, n_tokens, n_embd,
        merged_keys, merged_values
    );
}

/**
 * Apply LagKV selection to determine which tokens to keep
 * Returns number of tokens to keep
 */
inline int apply_lagkv_select(
    LagKVSelector* selector,
    const float* keys,
    int n_tokens,
    int n_embd,
    int max_tokens,
    uint32_t* keep_indices
) {
    if (!selector) return n_tokens;
    return selector->select_tokens(keys, n_tokens, n_embd, max_tokens, keep_indices);
}

/**
 * Apply AsymKV compression to KV cache
 * Compresses keys and values using asymmetry exploitation
 */
inline void apply_asymkv_compress(
    AsymKVCompressor* compressor,
    const float* keys,
    const float* values,
    int n_tokens,
    int n_embd,
    float* compressed_keys,
    float* compressed_values
) {
    if (!compressor) return;
    compressor->compress_kv(keys, values, n_tokens, n_embd, compressed_keys, compressed_values);
}

} // namespace kv_cache_opt

/**
 * INTEGRATION EXAMPLE: Hooking into KV Cache Operations
 * 
 * To apply optimizations in actual KV cache operations:
 * 
 * 1. Q-Filters in cpy_k/cpy_v:
 *    - Before writing KV to cache, call QFilter::should_keep()
 *    - Skip tokens that don't pass filter
 * 
 * 2. MiniCache in get_k/get_v:
 *    - When reading KV, merge adjacent layers if use_minicache
 *    - Call MiniCacheMerger::merge_kv_layers()
 * 
 * 3. LagKV in token eviction:
 *    - During eviction, use LagKVSelector to choose tokens
 *    - Call LagKVSelector::select_tokens()
 * 
 * 4. AsymKV in compression:
 *    - After writing, compress using AsymKVCompressor
 *    - Call AsymKVCompressor::compress_kv()
 */
