/**
 * Q-Filters Implementation
 * Based on arXiv:2503.02812
 */

#include "qfilters.h"
#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <numeric>

namespace kv_cache_opt {

QFilter::QFilter(const QFilterConfig& config)
    : config_(config)
    , rng_(42)  // Fixed seed for reproducibility
{
}

QFilter::~QFilter() = default;

void QFilter::init(int n_embd, int n_heads, int head_dim) {
    n_embd_ = n_embd;
    n_heads_ = n_heads;
    head_dim_ = head_dim;
    
    // Initialize projection matrix if using learned or random projection
    if (!config_.use_learned_projection) {
        init_random_projection();
    }
}

void QFilter::filter_kv(
    const float* query,
    const float* keys,
    const float* values,
    int n_tokens,
    std::vector<int>& filtered_indices,
    std::vector<float>* filtered_scores
) {
    if (n_tokens == 0) {
        n_kept_tokens_ = 0;
        return;
    }
    
    // Always keep attention sinks (first few tokens)
    const int n_sinks = std::min(config_.min_keep_tokens, n_tokens);
    
    // Compute target number of tokens to keep
    int target_keep = static_cast<int>(n_tokens * config_.compression_ratio);
    target_keep = std::max(target_keep, n_sinks);
    target_keep = std::min(target_keep, config_.max_keep_per_query);
    target_keep = std::min(target_keep, n_tokens);
    
    filtered_indices.clear();
    filtered_indices.reserve(target_keep);
    
    // Keep attention sinks
    for (int i = 0; i < n_sinks; ++i) {
        filtered_indices.push_back(i);
    }
    
    if (n_tokens <= n_sinks) {
        n_kept_tokens_ = n_sinks;
        return;
    }
    
    // Compute geometry scores
    std::vector<float> scores(n_tokens);
    compute_geometry_scores(query, keys, n_tokens, scores.data());
    
    // Store scores if requested
    if (filtered_scores) {
        *filtered_scores = scores;
    }
    
    // Select remaining tokens based on strategy
    std::vector<int> selected;
    
    switch (config_.strategy) {
        case QFilterConfig::TOP_K:
            select_top_k(scores.data(), n_tokens, target_keep - n_sinks, selected);
            break;
            
        case QFilterConfig::THRESHOLD:
            select_threshold(scores.data(), n_tokens, config_.score_threshold, selected);
            break;
            
        case QFilterConfig::BUDGET:
        case QFilterConfig::ADAPTIVE:
            // For now, use TOP_K as fallback
            select_top_k(scores.data(), n_tokens, target_keep - n_sinks, selected);
            break;
    }
    
    // Merge sink indices with selected indices
    filtered_indices.insert(filtered_indices.end(), selected.begin(), selected.end());
    
    // Remove duplicates and sort
    std::sort(filtered_indices.begin(), filtered_indices.end());
    filtered_indices.erase(std::unique(filtered_indices.begin(), filtered_indices.end()), 
                          filtered_indices.end());
    
    n_kept_tokens_ = filtered_indices.size();
}

void QFilter::filter_kv_batch(
    const float* queries,
    const float* keys,
    int n_tokens,
    int n_queries,
    std::vector<std::vector<int>>& filtered_indices,
    std::vector<std::vector<float>>* filtered_scores
) {
    filtered_indices.resize(n_queries);
    
    for (int q = 0; q < n_queries; ++q) {
        const float* query = queries + q * n_embd_;
        
        std::vector<float> scores;
        filter_kv(query, keys, nullptr, n_tokens, filtered_indices[q], 
                 filtered_scores ? &(*filtered_scores)[q] : nullptr);
    }
}

void QFilter::compute_geometry_scores(
    const float* query,
    const float* keys,
    int n_tokens,
    float* scores
) {
    // Simple dot-product based scoring
    // This is FlashAttention compatible as it doesn't require full attention matrix
    
    for (int t = 0; t < n_tokens; ++t) {
        const float* key = keys + t * n_embd_;
        float score = 0.0f;
        
        for (int d = 0; d < n_embd_; ++d) {
            score += query[d] * key[d];
        }
        
        scores[t] = score;
    }
}

float QFilter::get_actual_compression() const {
    if (n_cache_tokens_ == 0) return 1.0f;
    return (float)n_kept_tokens_ / n_cache_tokens_;
}

void QFilter::project_qk(
    const float* query,
    const float* keys,
    int n_tokens,
    float* proj_query,
    float* proj_keys
) {
    // Project to reduced dimension
    const int proj_dim = config_.projection_dim;
    
    // Query projection
    for (int i = 0; i < proj_dim; ++i) {
        proj_query[i] = 0.0f;
        for (int d = 0; d < n_embd_; ++d) {
            proj_query[i] += projection_matrix_[i * n_embd_ + d] * query[d];
        }
    }
    
    // Key projection
    for (int t = 0; t < n_tokens; ++t) {
        const float* key = keys + t * n_embd_;
        for (int i = 0; i < proj_dim; ++i) {
            proj_keys[t * proj_dim + i] = 0.0f;
            for (int d = 0; d < n_embd_; ++d) {
                proj_keys[t * proj_dim + i] += projection_matrix_[i * n_embd_ + d] * key[d];
            }
        }
    }
}

void QFilter::compute_projected_scores(
    const float* proj_query,
    const float* proj_keys,
    int n_tokens,
    float* scores
) {
    const int proj_dim = config_.projection_dim;
    
    for (int t = 0; t < n_tokens; ++t) {
        const float* key = proj_keys + t * proj_dim;
        float score = 0.0f;
        
        for (int i = 0; i < proj_dim; ++i) {
            score += proj_query[i] * key[i];
        }
        
        scores[t] = score;
    }
}

void QFilter::select_top_k(
    const float* scores,
    int n_tokens,
    int k,
    std::vector<int>& indices
) {
    if (k >= n_tokens) {
        for (int i = 0; i < n_tokens; ++i) {
            indices.push_back(i);
        }
        return;
    }
    
    // Create index-score pairs
    std::vector<std::pair<float, int>> scored_indices(n_tokens);
    for (int i = 0; i < n_tokens; ++i) {
        scored_indices[i] = {scores[i], i};
    }
    
    // Partial sort to get top-k
    std::partial_sort(scored_indices.begin(), 
                     scored_indices.begin() + k,
                     scored_indices.end(),
                     [](const auto& a, const auto& b) {
                         return a.first > b.first;
                     });
    
    // Extract indices
    for (int i = 0; i < k; ++i) {
        indices.push_back(scored_indices[i].second);
    }
}

void QFilter::select_threshold(
    const float* scores,
    int n_tokens,
    float threshold,
    std::vector<int>& indices
) {
    for (int i = 0; i < n_tokens; ++i) {
        if (scores[i] >= threshold) {
            indices.push_back(i);
        }
    }
}

void QFilter::init_random_projection() {
    // Initialize random projection matrix (Johnson-Lindenstrauss)
    std::normal_distribution<float> dist(0.0f, 1.0f);
    
    const int proj_dim = config_.projection_dim;
    projection_matrix_.resize(proj_dim * n_embd_);
    
    for (int i = 0; i < proj_dim * n_embd_; ++i) {
        projection_matrix_[i] = dist(rng_);
    }
    
    // Normalize columns
    for (int d = 0; d < n_embd_; ++d) {
        float norm = 0.0f;
        for (int i = 0; i < proj_dim; ++i) {
            norm += projection_matrix_[i * n_embd_ + d] * 
                   projection_matrix_[i * n_embd_ + d];
        }
        norm = std::sqrt(norm);
        
        if (norm > 1e-6f) {
            for (int i = 0; i < proj_dim; ++i) {
                projection_matrix_[i * n_embd_ + d] /= norm;
            }
        }
    }
}

// Helper functions
namespace QFilterUtil {

void cosine_similarity(
    const float* query,
    const float* keys,
    int n_tokens,
    int n_embd,
    float* similarities
) {
    // Compute query norm
    float query_norm = 0.0f;
    for (int d = 0; d < n_embd; ++d) {
        query_norm += query[d] * query[d];
    }
    query_norm = std::sqrt(query_norm);
    
    if (query_norm < 1e-10f) {
        std::fill(similarities, similarities + n_tokens, 0.0f);
        return;
    }
    
    // Compute cosine similarity for each key
    for (int t = 0; t < n_tokens; ++t) {
        const float* key = keys + t * n_embd;
        
        float dot = 0.0f;
        float key_norm = 0.0f;
        
        for (int d = 0; d < n_embd; ++d) {
            dot += query[d] * key[d];
            key_norm += key[d] * key[d];
        }
        
        key_norm = std::sqrt(key_norm);
        
        if (key_norm < 1e-10f) {
            similarities[t] = 0.0f;
        } else {
            similarities[t] = dot / (query_norm * key_norm);
        }
    }
}

void dot_product_similarity(
    const float* query,
    const float* keys,
    int n_tokens,
    int n_embd,
    float* similarities
) {
    for (int t = 0; t < n_tokens; ++t) {
        const float* key = keys + t * n_embd;
        float score = 0.0f;
        
        for (int d = 0; d < n_embd; ++d) {
            score += query[d] * key[d];
        }
        
        similarities[t] = score;
    }
}

void l2_distance(
    const float* query,
    const float* keys,
    int n_tokens,
    int n_embd,
    float* distances
) {
    for (int t = 0; t < n_tokens; ++t) {
        const float* key = keys + t * n_embd;
        float dist = 0.0f;
        
        for (int d = 0; d < n_embd; ++d) {
            float diff = query[d] - key[d];
            dist += diff * diff;
        }
        
        distances[t] = std::sqrt(dist);
    }
}

} // namespace QFilterUtil

} // namespace kv_cache_opt
