/**
 * MiniCache Implementation
 * Based on arXiv:2405.14366
 */

#include "minicache.h"
#include <cstring>
#include <stdexcept>

namespace kv_cache_opt {

MiniCacheMerger::MiniCacheMerger(const MiniCacheConfig& config)
    : config_(config) {
}

MiniCacheMerger::~MiniCacheMerger() = default;

void MiniCacheMerger::merge_kv_layers(
    const float* keys[],
    const float* values[],
    int n_layers,
    int n_tokens,
    int n_embd,
    float* merged_keys,
    float* merged_values
) {
    if (n_layers < 2) {
        // No merging needed for single layer
        if (n_layers == 1 && keys[0] != nullptr) {
            std::memcpy(merged_keys, keys[0], n_tokens * n_embd * sizeof(float));
            std::memcpy(merged_values, values[0], n_tokens * n_embd * sizeof(float));
        }
        return;
    }
    
    original_layers_ = n_layers;
    
    // Apply merging strategy
    switch (config_.strategy) {
        case MiniCacheConfig::AVERAGE:
            merge_average(keys, n_layers, n_tokens, n_embd, merged_keys);
            merge_average(values, n_layers, n_tokens, n_embd, merged_values);
            break;
            
        case MiniCacheConfig::WEIGHTED:
            merge_weighted(keys, n_layers, n_tokens, n_embd, merged_keys);
            merge_weighted(values, n_layers, n_tokens, n_embd, merged_values);
            break;
            
        case MiniCacheConfig::MAGNITUDE: {
            // For magnitude-direction strategy
            std::vector<float> magnitudes(n_tokens * n_embd);
            std::vector<float> dummy_magnitudes(n_tokens * n_embd);
            
            merge_magnitude_direction(keys, n_layers, n_tokens, n_embd, 
                                     merged_keys, magnitudes.data());
            merge_magnitude_direction(values, n_layers, n_tokens, n_embd, 
                                     merged_values, dummy_magnitudes.data());
            break;
        }
        
        case MiniCacheConfig::DIRECTION:
            // Similar to MAGNITUDE but preserve direction instead
            merge_magnitude_direction(keys, n_layers, n_tokens, n_embd, 
                                     merged_keys, merged_keys);
            merge_magnitude_direction(values, n_layers, n_tokens, n_embd, 
                                     merged_values, merged_values);
            break;
    }
    
    n_merged_layers_ = (n_layers + config_.merge_window - 1) / config_.merge_window;
}

void MiniCacheMerger::merge_average(
    const float* keys[],
    int n_layers,
    int n_tokens,
    int n_embd,
    float* merged_keys
) {
    const int total_size = n_tokens * n_embd;
    
    // Initialize output to zero
    std::memset(merged_keys, 0, total_size * sizeof(float));
    
    // Sum all layers
    for (int l = 0; l < n_layers; ++l) {
        if (keys[l] == nullptr) continue;
        
        for (int i = 0; i < total_size; ++i) {
            merged_keys[i] += keys[l][i];
        }
    }
    
    // Average
    const float scale = 1.0f / n_layers;
    for (int i = 0; i < total_size; ++i) {
        merged_keys[i] *= scale;
    }
}

void MiniCacheMerger::merge_weighted(
    const float* keys[],
    int n_layers,
    int n_tokens,
    int n_embd,
    float* merged_keys
) {
    const int total_size = n_tokens * n_embd;
    
    // Initialize output to zero
    std::memset(merged_keys, 0, total_size * sizeof(float));
    
    // Compute weights (linear increase with depth)
    std::vector<float> weights(n_layers);
    float weight_sum = 0.0f;
    
    for (int l = 0; l < n_layers; ++l) {
        weights[l] = 1.0f + (float)l / n_layers;
        weight_sum += weights[l];
    }
    
    // Weighted sum
    for (int l = 0; l < n_layers; ++l) {
        if (keys[l] == nullptr) continue;
        
        for (int i = 0; i < total_size; ++i) {
            merged_keys[i] += weights[l] * keys[l][i];
        }
    }
    
    // Normalize
    for (int i = 0; i < total_size; ++i) {
        merged_keys[i] /= weight_sum;
    }
}

void MiniCacheMerger::merge_magnitude_direction(
    const float* keys[],
    int n_layers,
    int n_tokens,
    int n_embd,
    float* merged_keys,
    float* merged_magnitudes
) {
    const int total_size = n_tokens * n_embd;
    
    // First, compute average (direction)
    merge_average(keys, n_layers, n_tokens, n_embd, merged_keys);
    
    // Compute magnitudes for each layer
    std::vector<float> magnitudes(n_layers * n_tokens);
    
    for (int l = 0; l < n_layers; ++l) {
        if (keys[l] == nullptr) continue;
        
        for (int t = 0; t < n_tokens; ++t) {
            const float* token_ptr = keys[l] + t * n_embd;
            float norm = 0.0f;
            
            for (int d = 0; d < n_embd; ++d) {
                norm += token_ptr[d] * token_ptr[d];
            }
            magnitudes[l * n_tokens + t] = std::sqrt(norm);
        }
    }
    
    // Average magnitudes
    for (int t = 0; t < n_tokens; ++t) {
        float avg_mag = 0.0f;
        for (int l = 0; l < n_layers; ++l) {
            avg_mag += magnitudes[l * n_tokens + t];
        }
        avg_mag /= n_layers;
        merged_magnitudes[t] = avg_mag;
    }
}

bool MiniCacheMerger::are_states_distinct(
    const float* state1,
    const float* state2,
    int n_embd
) {
    float similarity = cosine_similarity(state1, state2, n_embd);
    return similarity < config_.distinct_threshold;
}

float MiniCacheMerger::cosine_similarity(
    const float* state1,
    const float* state2,
    int n_embd
) {
    float dot = 0.0f;
    float norm1 = 0.0f;
    float norm2 = 0.0f;
    
    for (int i = 0; i < n_embd; ++i) {
        dot += state1[i] * state2[i];
        norm1 += state1[i] * state1[i];
        norm2 += state2[i] * state2[i];
    }
    
    if (norm1 < 1e-10f || norm2 < 1e-10f) {
        return 0.0f;
    }
    
    return dot / (std::sqrt(norm1) * std::sqrt(norm2));
}

float MiniCacheMerger::get_compression_ratio() const {
    if (original_layers_ == 0) return 1.0f;
    return (float)original_layers_ / n_merged_layers_;
}

void MiniCacheMerger::reconstruct_layer(
    const float* merged_keys,
    const float* merged_values,
    int layer_idx,
    int n_tokens,
    int n_embd,
    float* out_keys,
    float* out_values
) {
    // For average/weighted strategies, reconstruction is identity
    // (we only have the merged representation)
    std::memcpy(out_keys, merged_keys, n_tokens * n_embd * sizeof(float));
    std::memcpy(out_values, merged_values, n_tokens * n_embd * sizeof(float));
}

} // namespace kv_cache_opt
