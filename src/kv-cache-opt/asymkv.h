/**
 * AsymKV: Key-Value Asymmetry Exploitation
 * Based on arXiv:2506.05410
 * 
 * Core Idea: Exploit asymmetry in KV cache - keys are homogeneous (similar across adjacent tokens),
 * values are heterogeneous (distinct). Merge similar keys, preserve distinct values.
 * 
 * Key Insights:
 * - Adjacent keys have similar attention patterns (homogeneous)
 * - Values carry distinct semantic information (heterogeneous)
 * - Training-free compression framework
 * - Outperforms H2O by significant margin (43.95 vs 38.89 LongBench)
 * 
 * Expected Benefits:
 * - Training-free, works with existing models
 * - Complements quantization (TurboQuant)
 * - Significant quality improvement over H2O
 */

#pragma once

#include <vector>
#include <cstdint>
#include <cmath>
#include <algorithm>

namespace kv_cache_opt {

/**
 * AsymKV configuration parameters
 */
struct AsymKVConfig {
    // Compression ratio (target: keep top-K% of keys)
    float key_compression_ratio = 0.3f;  // Merge similar keys
    
    // Value compression ratio (usually higher than keys)
    float value_compression_ratio = 0.8f;  // Keep most values
    
    // Minimum tokens to keep (attention sinks)
    int min_keep_tokens = 4;
    
    // Maximum tokens to keep
    int max_keep_tokens = 4096;
    
    // Key merging strategy
    enum KeyMergeStrategy {
        SIMILARITY_BASED,   // Merge based on key similarity
        CLUSTERING,        // Cluster similar keys
        ADAPTIVE           // Adaptive based on homogeneity
    } key_strategy = SIMILARITY_BASED;
    
    // Value preservation strategy
    enum ValuePreserveStrategy {
        ALL_DISTINCT,      // Keep all distinct values
        TOP_K,            // Keep top-K values by importance
        CLUSTER_CENTROIDS // Keep cluster centroids
    } value_strategy = ALL_DISTINCT;
    
    // Similarity threshold for key merging (cosine similarity)
    float key_similarity_threshold = 0.95f;
    
    // Enable adaptive threshold based on key distribution
    bool adaptive_threshold = true;
};

/**
 * AsymKV: Asymmetric Key-Value Cache Compressor
 * 
 * Exploits the asymmetry between keys (homogeneous) and values (heterogeneous)
 * to achieve better compression with quality preservation.
 */
class AsymKVCompressor {
public:
    AsymKVCompressor() = default;
public:
    AsymKVCompressor(const AsymKVConfig& config);
    ~AsymKVCompressor();
    
    /**
     * Initialize compressor (allocate buffers)
     */
    void init(int n_embd_k, int n_embd_v);
    
    /**
     * Compress KV cache using asymmetric strategy
     * 
     * @param keys Key cache [n_tokens][n_embd_k]
     * @param values Value cache [n_tokens][n_embd_v]
     * @param n_tokens Number of tokens
     * @param compressed_keys Output: compressed keys
     * @param compressed_values Output: compressed values
     * @param kept_indices Output: indices of kept tokens
     */
    void compress(
        const float* keys,
        const float* values,
        int n_tokens,
        float* compressed_keys,
        float* compressed_values,
        std::vector<int>& kept_indices
    );
    
    /**
     * Compute key similarity matrix
     * 
     * @param keys Key cache [n_tokens][n_embd_k]
     * @param n_tokens Number of tokens
     * @param similarity Output: similarity matrix [n_tokens][n_tokens]
     */
    void compute_key_similarity(
        const float* keys,
        int n_tokens,
        float* similarity
    );
    
    /**
     * Merge similar keys based on homogeneity
     * 
     * @param keys Key cache [n_tokens][n_embd_k]
     * @param n_tokens Number of tokens
     * @param merged_keys Output: merged keys
     * @param kept_indices Output: indices of kept keys
     */
    void merge_similar_keys(
        const float* keys,
        int n_tokens,
        float* merged_keys,
        std::vector<int>& kept_indices
    );
    
    /**
     * Get compression statistics
     */
    int get_n_kept_tokens() const { return n_kept_tokens_; }
    float get_key_compression() const;
    float get_value_compression() const;
    
    /**
     * Set compression ratios dynamically
     */
    void set_key_compression_ratio(float ratio) { config_.key_compression_ratio = ratio; }
    void set_value_compression_ratio(float ratio) { config_.value_compression_ratio = ratio; }

private:
    AsymKVConfig config_;
    int n_embd_k_ = 0;
    int n_embd_v_ = 0;
    int n_kept_tokens_ = 0;
    
    // Working buffers
    std::vector<float> similarity_buffer_;
    std::vector<float> key_importance_;
    
    /**
     * Compute cosine similarity between two keys
     */
    float cosine_similarity(
        const float* key1,
        const float* key2,
        int n_embd
    );
    
    /**
     * Cluster similar keys using similarity threshold
     */
    void cluster_keys(
        const float* keys,
        int n_tokens,
        float threshold,
        std::vector<std::vector<int>>& clusters
    );
    
    /**
     * Merge keys within a cluster
     */
    void merge_cluster(
        const float* keys,
        const std::vector<int>& cluster,
        int n_embd,
        float* merged_key
    );
    
    /**
     * Compute importance score for each token
     */
    void compute_importance(
        const float* keys,
        const float* values,
        int n_tokens,
        float* importance
    );
};

/**
 * Helper functions for AsymKV operations
 */
namespace AsymKVUtil {
    /**
     * Compute key homogeneity score
     */
    float compute_key_homogeneity(
        const float* keys,
        int n_tokens,
        int n_embd,
        int window_size = 4
    );
    
    /**
     * Compute value heterogeneity score
     */
    float compute_value_heterogeneity(
        const float* values,
        int n_tokens,
        int n_embd
    );
    
    /**
     * Detect key-value asymmetry degree
     */
    float detect_asymmetry_degree(
        const float* keys,
        const float* values,
        int n_tokens,
        int n_embd
    );
}

} // namespace kv_cache_opt
