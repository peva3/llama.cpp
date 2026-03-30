/**
 * Q-Filters: Query-Key Geometry-Based Filtering
 * Based on arXiv:2503.02812
 * 
 * Core Idea: Filter KV pairs using Query-Key geometry without computing attention maps
 * - Single context-agnostic projection for filtering
 * - FlashAttention compatible (no direct attention weight access needed)
 * - 32× compression with 99% accuracy on needle-in-haystack
 * - 65% perplexity drop reduction vs. StreamingLLM
 * 
 * Expected Benefits:
 * - Training-free, works with existing models
 * - Compatible with quantization (TurboQuant)
 * - Significant memory reduction
 */

#pragma once

#include <vector>
#include <cstdint>
#include <cmath>
#include <random>

namespace kv_cache_opt {

/**
 * Q-Filters configuration
 */
struct QFilterConfig {
    // Compression ratio (target: keep top-K% of tokens)
    float compression_ratio = 0.1f;  // Keep top 10%
    
    // Minimum tokens to keep (attention sinks)
    int min_keep_tokens = 4;
    
    // Maximum tokens to keep per query
    int max_keep_per_query = 256;
    
    // Use learned projection (if false, use random projection)
    bool use_learned_projection = false;
    
    // Projection dimension (reduced dimension for QK geometry)
    int projection_dim = 64;
    
    // Filter strategy
    enum FilterStrategy {
        TOP_K,           // Keep top-K tokens by score
        THRESHOLD,       // Keep tokens above threshold
        BUDGET,          // Keep fixed budget per query
        ADAPTIVE         // Adaptive based on query difficulty
    } strategy = TOP_K;
    
    // Score threshold (for THRESHOLD strategy)
    float score_threshold = 0.5f;
    
    // Enable FlashAttention compatibility mode
    bool flash_attention_compatible = true;
};

/**
 * Q-Filter: Query-Key Geometry Filter
 * 
 * Filters KV cache based on QK geometry without computing full attention.
 */
class QFilter {
public:
    QFilter() = default;
public:
    QFilter(const QFilterConfig& config);
    ~QFilter();
    
    /**
     * Initialize filter (allocate buffers, setup projections)
     */
    void init(int n_embd, int n_heads, int head_dim);
    
    /**
     * Filter KV pairs for a single query
     * 
     * @param query Query vector [n_embd]
     * @param keys Key cache [n_tokens][n_embd]
     * @param values Value cache [n_tokens][n_embd]
     * @param n_tokens Number of tokens in cache
     * @param filtered_indices Output: indices of kept tokens
     * @param filtered_scores Output: scores for kept tokens (optional)
     */
    void filter_kv(
        const float* query,
        const float* keys,
        const float* values,
        int n_tokens,
        std::vector<int>& filtered_indices,
        std::vector<float>* filtered_scores = nullptr
    );
    
    /**
     * Batch filtering for multiple queries
     * 
     * @param queries Query vectors [n_queries][n_embd]
     * @param keys Key cache [n_tokens][n_embd]
     * @param n_tokens Number of tokens
     * @param n_queries Number of queries
     * @param filtered_indices Output: indices for each query
     * @param filtered_scores Output: scores for each query (optional)
     */
    void filter_kv_batch(
        const float* queries,
        const float* keys,
        int n_tokens,
        int n_queries,
        std::vector<std::vector<int>>& filtered_indices,
        std::vector<std::vector<float>>* filtered_scores = nullptr
    );
    
    /**
     * Compute QK geometry scores without full attention
     * 
     * @param query Query vector [n_embd]
     * @param keys Key cache [n_tokens][n_embd]
     * @param n_tokens Number of tokens
     * @param scores Output scores [n_tokens]
     */
    void compute_geometry_scores(
        const float* query,
        const float* keys,
        int n_tokens,
        float* scores
    );
    
    /**
     * Get the number of tokens kept after filtering
     */
    int get_n_kept_tokens() const { return n_kept_tokens_; }
    
    /**
     * Get compression ratio achieved
     */
    float get_actual_compression() const;
    
    /**
     * Set current cache size for adaptive strategies
     */
    void set_cache_size(int n_tokens) { n_cache_tokens_ = n_tokens; }

private:
    QFilterConfig config_;
    
    int n_embd_ = 0;
    int n_heads_ = 0;
    int head_dim_ = 0;
    int n_cache_tokens_ = 0;
    int n_kept_tokens_ = 0;
    
    // Projection matrix for QK geometry
    std::vector<float> projection_matrix_;
    std::mt19937 rng_;
    
    /**
     * Project query and keys to reduced dimension
     */
    void project_qk(
        const float* query,
        const float* keys,
        int n_tokens,
        float* proj_query,
        float* proj_keys
    );
    
    /**
     * Compute geometry-based scores in projected space
     */
    void compute_projected_scores(
        const float* proj_query,
        const float* proj_keys,
        int n_tokens,
        float* scores
    );
    
    /**
     * Select top-K tokens by score
     */
    void select_top_k(
        const float* scores,
        int n_tokens,
        int k,
        std::vector<int>& indices
    );
    
    /**
     * Select tokens above threshold
     */
    void select_threshold(
        const float* scores,
        int n_tokens,
        float threshold,
        std::vector<int>& indices
    );
    
    /**
     * Initialize random projection matrix
     */
    void init_random_projection();
};

/**
 * Helper functions for Q-Filter operations
 */
namespace QFilterUtil {
    /**
     * Compute cosine similarity between query and keys
     */
    void cosine_similarity(
        const float* query,
        const float* keys,
        int n_tokens,
        int n_embd,
        float* similarities
    );
    
    /**
     * Compute dot product similarity
     */
    void dot_product_similarity(
        const float* query,
        const float* keys,
        int n_tokens,
        int n_embd,
        float* similarities
    );
    
    /**
     * L2 distance between query and keys
     */
    void l2_distance(
        const float* query,
        const float* keys,
        int n_tokens,
        int n_embd,
        float* distances
    );
}

} // namespace kv_cache_opt
