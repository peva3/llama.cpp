/**
 * MiniCache: Layer Merging for KV Cache Compression
 * Based on arXiv:2405.14366
 * 
 * Core Idea: Compress KV cache across adjacent layers using similarity
 * - Exploits high similarity between KV states in middle-to-deep layers
 * - Disentangles magnitude and direction components for merging
 * - Token retention strategy preserves distinct state pairs
 * - Training-free, complements quantization and sparsity
 * 
 * Expected Benefits:
 * - 5.02× compression ratio
 * - 5× throughput improvement
 * - 41% memory reduction on LLaMA-2-7B
 */

#pragma once

#include <vector>
#include <cstdint>
#include <cmath>
#include <algorithm>

namespace kv_cache_opt {

/**
 * MiniCache configuration parameters
 */
struct MiniCacheConfig {
    // Number of layers to merge (typically 2-4)
    int merge_window = 2;
    
    // Start merging from this layer (skip early layers)
    int start_layer = 4;
    
    // End merging at this layer (preserve late layers)
    int end_layer = -1;  // -1 means all layers up to end
    
    // Merge strategy
    enum MergeStrategy {
        AVERAGE,      // Simple average of KV states
        WEIGHTED,     // Weighted by layer depth
        MAGNITUDE,    // Preserve magnitude, average direction
        DIRECTION     // Preserve direction, average magnitude
    } strategy = MAGNITUDE;
    
    // Enable token retention for distinct states
    bool retain_distinct = true;
    
    // Threshold for considering tokens as distinct (cosine similarity)
    float distinct_threshold = 0.7f;
};

/**
 * MiniCache KV Cache Merger
 * 
 * Merges KV cache from multiple layers by exploiting similarity
 * between adjacent layers in the depth dimension.
 */
class MiniCacheMerger {
public:
    MiniCacheMerger() = default;
public:
    MiniCacheMerger(const MiniCacheConfig& config);
    ~MiniCacheMerger();
    
    /**
     * Merge KV cache from multiple layers
     * 
     * @param keys Array of key tensors from each layer [n_layers][n_tokens][n_embd]
     * @param values Array of value tensors from each layer
     * @param n_layers Number of layers to merge
     * @param n_tokens Number of tokens
     * @param n_embd Embedding dimension
     * @return Merged KV cache (compressed representation)
     */
    void merge_kv_layers(
        const float* keys[],
        const float* values[],
        int n_layers,
        int n_tokens,
        int n_embd,
        float* merged_keys,
        float* merged_values
    );
    
    /**
     * Reconstruct KV cache for a specific layer from merged representation
     * 
     * @param merged_keys Merged key tensor
     * @param merged_values Merged value tensor
     * @param layer_idx Target layer index
     * @param n_tokens Number of tokens
     * @param n_embd Embedding dimension
     * @param out_keys Output reconstructed keys
     * @param out_values Output reconstructed values
     */
    void reconstruct_layer(
        const float* merged_keys,
        const float* merged_values,
        int layer_idx,
        int n_tokens,
        int n_embd,
        float* out_keys,
        float* out_values
    );
    
    /**
     * Check if two token states are distinct enough to preserve separately
     */
    bool are_states_distinct(
        const float* state1,
        const float* state2,
        int n_embd
    );
    
    /**
     * Compute cosine similarity between two states
     */
    float cosine_similarity(
        const float* state1,
        const float* state2,
        int n_embd
    );
    
    /**
     * Get compression ratio achieved
     */
    float get_compression_ratio() const;

private:
    MiniCacheConfig config_;
    int n_merged_layers_ = 0;
    int original_layers_ = 0;
    
    /**
     * Merge strategy implementations
     */
    void merge_average(
        const float* keys[],
        int n_layers,
        int n_tokens,
        int n_embd,
        float* merged_keys
    );
    
    void merge_weighted(
        const float* keys[],
        int n_layers,
        int n_tokens,
        int n_embd,
        float* merged_keys
    );
    
    void merge_magnitude_direction(
        const float* keys[],
        int n_layers,
        int n_tokens,
        int n_embd,
        float* merged_keys,
        float* merged_magnitudes
    );
};

/**
 * Helper functions for MiniCache operations
 */
namespace MiniCacheUtil {
    /**
     * Compute layer similarity matrix
     * Returns similarity[i][j] = similarity between layer i and j
     */
    std::vector<std::vector<float>> compute_layer_similarity(
        const float* keys[],
        int n_layers,
        int n_tokens,
        int n_embd
    );
    
    /**
     * Determine optimal merge groups based on similarity
     */
    std::vector<std::vector<int>> determine_merge_groups(
        const std::vector<std::vector<float>>& similarity,
        float threshold = 0.8f
    );
    
    /**
     * Extract magnitude (L2 norm) of KV states
     */
    void extractmagnitudes(
        const float* kv_states,
        int n_tokens,
        int n_embd,
        float* magnitudes
    );
    
    /**
     * Extract direction (normalized) of KV states
     */
    void extract_directions(
        const float* kv_states,
        int n_tokens,
        int n_embd,
        float* directions
    );
}

} // namespace kv_cache_opt
