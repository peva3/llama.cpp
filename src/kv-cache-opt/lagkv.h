/**
 * LagKV: Lag-Relative KV Cache Compression
 * Based on arXiv:2504.04704
 * 
 * Core Idea: Attention-free KV compression using straightforward KV comparisons
 * - Compares current KV with lag-relative (past) KV states
 * - Retains tokens that differ significantly from lag position
 * - Totally attention-free, no attention weights needed
 * - 50%+ improvement over H2O on 64-digit passkey retrieval
 * 
 * Expected Benefits:
 * - Training-free, works with existing models
 * - Easy integration with mainstream inference platforms
 * - Outperforms SnapKV and StreamingLLM on RULER benchmark
 */

#pragma once

#include <vector>
#include <cstdint>
#include <cmath>
#include <algorithm>

namespace kv_cache_opt {

/**
 * LagKV configuration parameters
 */
struct LagKVConfig {
    // Lag distance (how far back to compare)
    int lag_distance = 64;
    
    // Compression ratio (target: keep top-K% of tokens)
    float compression_ratio = 0.2f;  // Keep top 20%
    
    // Minimum tokens to keep (attention sinks)
    int min_keep_tokens = 4;
    
    // Maximum tokens to keep
    int max_keep_tokens = 2048;
    
    // Comparison strategy
    enum ComparisonStrategy {
        L2_DISTANCE,     // Euclidean distance
        COSINE_SIMILARITY,  // Cosine similarity
        DOT_PRODUCT,   // Dot product
        ADAPTIVE       // Adaptive based on variance
    } strategy = L2_DISTANCE;
    
    // Threshold multiplier (keep tokens with distance > threshold * mean_distance)
    float threshold_multiplier = 1.0f;
    
    // Enable adaptive threshold based on token position
    bool adaptive_threshold = true;
    
    // Decay factor for position-based weighting
    float position_decay = 0.99f;
};

/**
 * LagKV: Lag-Relative KV Selector
 * 
 * Selects KV cache tokens based on comparison with lag-relative positions.
 * Tokens that differ significantly from their lag counterparts are retained.
 */
class LagKVSelector {
public:
    LagKVSelector() = default;
public:
    LagKVSelector(const LagKVConfig& config);
    ~LagKVSelector();
    
    /**
     * Initialize selector (allocate buffers)
     */
    void init(int n_embd);
    
    /**
     * Select important tokens based on lag-relative comparison
     * 
     * @param keys Key cache [n_tokens][n_embd]
     * @param values Value cache [n_tokens][n_embd]
     * @param n_tokens Number of tokens in cache
     * @param selected_indices Output: indices of selected tokens
     */
    void select_tokens(
        const float* keys,
        const float* values,
        int n_tokens,
        std::vector<int>& selected_indices
    );
    
    /**
     * Compute lag-relative scores for all tokens
     * 
     * @param keys Key cache [n_tokens][n_embd]
     * @param n_tokens Number of tokens
     * @param scores Output: lag-relative scores [n_tokens]
     */
    void compute_lag_scores(
        const float* keys,
        int n_tokens,
        float* scores
    );
    
    /**
     * Get the number of tokens selected
     */
    int get_n_selected_tokens() const { return n_selected_tokens_; }
    
    /**
     * Set compression ratio dynamically
     */
    void set_compression_ratio(float ratio) { config_.compression_ratio = ratio; }
    
    /**
     * Set lag distance dynamically
     */
    void set_lag_distance(int lag) { config_.lag_distance = lag; }

private:
    LagKVConfig config_;
    int n_embd_ = 0;
    int n_selected_tokens_ = 0;
    
    // Working buffers
    std::vector<float> scores_buffer_;
    
    /**
     * Compute L2 distance between token and its lag-relative counterpart
     */
    float compute_l2_distance(
        const float* current,
        const float* lag,
        int n_embd
    );
    
    /**
     * Compute cosine similarity between token and its lag-relative counterpart
     */
    float compute_cosine_similarity(
        const float* current,
        const float* lag,
        int n_embd
    );
    
    /**
     * Compute dot product between token and its lag-relative counterpart
     */
    float compute_dot_product(
        const float* current,
        const float* lag,
        int n_embd
    );
    
    /**
     * Compute adaptive threshold based on score distribution
     */
    float compute_adaptive_threshold(
        const float* scores,
        int n_tokens
    );
};

/**
 * Helper functions for LagKV operations
 */
namespace LagKVUtil {
    /**
     * Compute token importance based on lag-relative difference
     */
    void compute_importance(
        const float* keys,
        int n_tokens,
        int n_embd,
        int lag_distance,
        float* importance
    );
    
    /**
     * Select top-K tokens by importance
     */
    void select_top_k(
        const float* importance,
        int n_tokens,
        int k,
        std::vector<int>& indices
    );
}

} // namespace kv_cache_opt
