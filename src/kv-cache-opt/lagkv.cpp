/**
 * LagKV Implementation
 * Based on arXiv:2504.04704
 */

#include "lagkv.h"
#include <cstring>
#include <stdexcept>
#include <numeric>

namespace kv_cache_opt {

LagKVSelector::LagKVSelector(const LagKVConfig& config)
    : config_(config) {
}

LagKVSelector::~LagKVSelector() = default;

void LagKVSelector::init(int n_embd) {
    n_embd_ = n_embd;
    
    // Allocate working buffer
    const int max_tokens = 32768;  // Support up to 32K context
    scores_buffer_.resize(max_tokens);
}

void LagKVSelector::select_tokens(
    const float* keys,
    const float* values,
    int n_tokens,
    std::vector<int>& selected_indices
) {
    if (n_tokens == 0) {
        n_selected_tokens_ = 0;
        return;
    }
    
    // Always keep attention sinks (first few tokens)
    const int n_sinks = std::min(config_.min_keep_tokens, n_tokens);
    
    // Compute target number of tokens to keep
    int target_keep = static_cast<int>(n_tokens * config_.compression_ratio);
    target_keep = std::max(target_keep, n_sinks);
    target_keep = std::min(target_keep, config_.max_keep_tokens);
    target_keep = std::min(target_keep, n_tokens);
    
    selected_indices.clear();
    selected_indices.reserve(target_keep);
    
    // Keep attention sinks
    for (int i = 0; i < n_sinks; ++i) {
        selected_indices.push_back(i);
    }
    
    if (n_tokens <= n_sinks) {
        n_selected_tokens_ = n_sinks;
        return;
    }
    
    // Compute lag-relative scores
    std::vector<float> scores(n_tokens);
    compute_lag_scores(keys, n_tokens, scores.data());
    
    // Select tokens based on strategy
    std::vector<int> additional_indices;
    
    // Compute threshold
    float threshold = 0.0f;
    if (config_.adaptive_threshold) {
        threshold = compute_adaptive_threshold(scores.data(), n_tokens);
    } else {
        // Use fixed threshold based on mean score
        float mean_score = 0.0f;
        for (int i = n_sinks; i < n_tokens; ++i) {
            mean_score += scores[i];
        }
        mean_score /= (n_tokens - n_sinks);
        threshold = mean_score * config_.threshold_multiplier;
    }
    
    // Select tokens above threshold
    for (int i = n_sinks; i < n_tokens; ++i) {
        if (scores[i] >= threshold && static_cast<int>(selected_indices.size()) < target_keep) {
            selected_indices.push_back(i);
        }
    }
    
    // If we haven't reached target, add more tokens by score
    if (selected_indices.size() < target_keep) {
        // Create score-index pairs for remaining tokens
        std::vector<std::pair<float, int>> scored_tokens;
        scored_tokens.reserve(n_tokens - n_sinks);
        
        for (int i = n_sinks; i < n_tokens; ++i) {
            // Check if already selected
            bool already_selected = false;
            for (int idx : selected_indices) {
                if (idx == i) {
                    already_selected = true;
                    break;
                }
            }
            
            if (!already_selected) {
                scored_tokens.push_back({scores[i], i});
            }
        }
        
        // Sort by score descending
        std::sort(scored_tokens.begin(), scored_tokens.end(),
                 [](const auto& a, const auto& b) {
                     return a.first > b.first;
                 });
        
        // Add remaining tokens up to target
        int remaining = target_keep - selected_indices.size();
        for (int i = 0; i < std::min(remaining, static_cast<int>(scored_tokens.size())); ++i) {
            selected_indices.push_back(scored_tokens[i].second);
        }
    }
    
    // Sort indices
    std::sort(selected_indices.begin(), selected_indices.end());
    
    n_selected_tokens_ = selected_indices.size();
}

void LagKVSelector::compute_lag_scores(
    const float* keys,
    int n_tokens,
    float* scores
) {
    const int lag = config_.lag_distance;
    
    // Initialize scores
    for (int i = 0; i < n_tokens; ++i) {
        scores[i] = 0.0f;
    }
    
    // Compute lag-relative scores for tokens beyond lag distance
    for (int i = lag; i < n_tokens; ++i) {
        const float* current = keys + i * n_embd_;
        const float* lag_ptr = keys + (i - lag) * n_embd_;
        
        float score = 0.0f;
        
        switch (config_.strategy) {
            case LagKVConfig::L2_DISTANCE:
                score = compute_l2_distance(current, lag_ptr, n_embd_);
                break;
                
            case LagKVConfig::COSINE_SIMILARITY:
                score = compute_cosine_similarity(current, lag_ptr, n_embd_);
                break;
                
            case LagKVConfig::DOT_PRODUCT:
                score = compute_dot_product(current, lag_ptr, n_embd_);
                break;
                
            case LagKVConfig::ADAPTIVE:
                // Use L2 distance with adaptive scaling
                score = compute_l2_distance(current, lag_ptr, n_embd_);
                break;
        }
        
        // Apply position-based weighting (recent tokens weighted higher)
        if (config_.adaptive_threshold) {
            float position_weight = std::pow(config_.position_decay, n_tokens - i);
            score *= position_weight;
        }
        
        scores[i] = score;
    }
    
    // For tokens within lag distance, use interpolated scores
    for (int i = 0; i < lag && i < n_tokens; ++i) {
        // Interpolate from later tokens or use average
        if (n_tokens > lag * 2) {
            float avg_score = 0.0f;
            int count = 0;
            for (int j = lag; j < std::min(lag * 2, n_tokens); ++j) {
                avg_score += scores[j];
                count++;
            }
            scores[i] = (count > 0) ? avg_score / count : 1.0f;
        } else {
            scores[i] = 1.0f;  // Default high score for early tokens
        }
    }
}

float LagKVSelector::compute_l2_distance(
    const float* current,
    const float* lag,
    int n_embd
) {
    float distance = 0.0f;
    
    for (int d = 0; d < n_embd; ++d) {
        float diff = current[d] - lag[d];
        distance += diff * diff;
    }
    
    return std::sqrt(distance);
}

float LagKVSelector::compute_cosine_similarity(
    const float* current,
    const float* lag,
    int n_embd
) {
    float dot = 0.0f;
    float norm_current = 0.0f;
    float norm_lag = 0.0f;
    
    for (int d = 0; d < n_embd; ++d) {
        dot += current[d] * lag[d];
        norm_current += current[d] * current[d];
        norm_lag += lag[d] * lag[d];
    }
    
    if (norm_current < 1e-10f || norm_lag < 1e-10f) {
        return 0.0f;
    }
    
    return dot / (std::sqrt(norm_current) * std::sqrt(norm_lag));
}

float LagKVSelector::compute_dot_product(
    const float* current,
    const float* lag,
    int n_embd
) {
    float dot = 0.0f;
    
    for (int d = 0; d < n_embd; ++d) {
        dot += current[d] * lag[d];
    }
    
    return dot;
}

float LagKVSelector::compute_adaptive_threshold(
    const float* scores,
    int n_tokens
) {
    // Compute mean and standard deviation
    float mean = 0.0f;
    for (int i = 0; i < n_tokens; ++i) {
        mean += scores[i];
    }
    mean /= n_tokens;
    
    float variance = 0.0f;
    for (int i = 0; i < n_tokens; ++i) {
        float diff = scores[i] - mean;
        variance += diff * diff;
    }
    variance /= n_tokens;
    
    float std_dev = std::sqrt(variance);
    
    // Threshold = mean + threshold_multiplier * std_dev
    return mean + config_.threshold_multiplier * std_dev;
}

// Helper functions
namespace LagKVUtil {

void compute_importance(
    const float* keys,
    int n_tokens,
    int n_embd,
    int lag_distance,
    float* importance
) {
    for (int i = 0; i < n_tokens; ++i) {
        if (i < lag_distance) {
            // Early tokens: high importance by default
            importance[i] = 1.0f;
        } else {
            // Compute distance from lag-relative token
            const float* current = keys + i * n_embd;
            const float* lag = keys + (i - lag_distance) * n_embd;
            
            float distance = 0.0f;
            for (int d = 0; d < n_embd; ++d) {
                float diff = current[d] - lag[d];
                distance += diff * diff;
            }
            importance[i] = std::sqrt(distance);
        }
    }
}

void select_top_k(
    const float* importance,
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
    
    // Create index-importance pairs
    std::vector<std::pair<float, int>> scored_indices(n_tokens);
    for (int i = 0; i < n_tokens; ++i) {
        scored_indices[i] = {importance[i], i};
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

} // namespace LagKVUtil

} // namespace kv_cache_opt
