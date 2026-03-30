/**
 * AsymKV Implementation
 * Based on arXiv:2506.05410
 */

#include "asymkv.h"
#include <cstring>
#include <stdexcept>
#include <numeric>

namespace kv_cache_opt {

AsymKVCompressor::AsymKVCompressor(const AsymKVConfig& config)
    : config_(config) {
}

AsymKVCompressor::~AsymKVCompressor() = default;

void AsymKVCompressor::init(int n_embd_k, int n_embd_v) {
    n_embd_k_ = n_embd_k;
    n_embd_v_ = n_embd_v;
    
    // Allocate working buffers
    const int max_tokens = 32768;  // Support up to 32K context
    key_importance_.resize(max_tokens);
}

void AsymKVCompressor::compress(
    const float* keys,
    const float* values,
    int n_tokens,
    float* compressed_keys,
    float* compressed_values,
    std::vector<int>& kept_indices
) {
    if (n_tokens == 0) {
        n_kept_tokens_ = 0;
        return;
    }
    
    // Always keep attention sinks
    const int n_sinks = std::min(config_.min_keep_tokens, n_tokens);
    
    // Compute target numbers
    int target_keys = static_cast<int>(n_tokens * config_.key_compression_ratio);
    int target_values = static_cast<int>(n_tokens * config_.value_compression_ratio);
    target_keys = std::max(target_keys, n_sinks);
    target_values = std::max(target_values, n_sinks);
    target_keys = std::min(target_keys, config_.max_keep_tokens);
    target_values = std::min(target_values, config_.max_keep_tokens);
    
    kept_indices.clear();
    kept_indices.reserve(n_tokens);
    
    // Step 1: Keep attention sinks
    for (int i = 0; i < n_sinks; ++i) {
        kept_indices.push_back(i);
    }
    
    if (n_tokens <= n_sinks) {
        n_kept_tokens_ = n_sinks;
        // Copy sinks to output
        std::memcpy(compressed_keys, keys, n_sinks * n_embd_k_ * sizeof(float));
        std::memcpy(compressed_values, values, n_sinks * n_embd_v_ * sizeof(float));
        return;
    }
    
    // Step 2: Merge similar keys
    std::vector<int> key_indices;
    merge_similar_keys(keys, n_tokens, compressed_keys, key_indices);
    
    // Step 3: Select values based on strategy
    if (config_.value_strategy == AsymKVConfig::TOP_K) {
        // Compute importance and select top-K
        compute_importance(keys, values, n_tokens, key_importance_.data());
        
        // Select top-K value indices
        std::vector<std::pair<float, int>> scored_indices;
        for (int i = n_sinks; i < n_tokens; ++i) {
            scored_indices.push_back({key_importance_[i], i});
        }
        std::sort(scored_indices.begin(), scored_indices.end(),
                 [](const auto& a, const auto& b) {
                     return a.first > b.first;
                 });
        
        int remaining = target_values - static_cast<int>(kept_indices.size());
        for (int i = 0; i < std::min(remaining, static_cast<int>(scored_indices.size())); ++i) {
            kept_indices.push_back(scored_indices[i].second);
        }
    } else if (config_.value_strategy == AsymKVConfig::ALL_DISTINCT) {
        // Keep all values (keys are compressed separately)
        for (int i = n_sinks; i < n_tokens; ++i) {
            if (std::find(kept_indices.begin(), kept_indices.end(), i) == kept_indices.end()) {
                kept_indices.push_back(i);
            }
        }
    }
    // CLUSTER_CENTROIDS not yet implemented - falls through to no-op
    
    // Sort and deduplicate indices
    std::sort(kept_indices.begin(), kept_indices.end());
    kept_indices.erase(std::unique(kept_indices.begin(), kept_indices.end()), kept_indices.end());
    
    // Copy selected tokens to output
    int out_idx = 0;
    for (int idx : kept_indices) {
        std::memcpy(compressed_keys + out_idx * n_embd_k_, 
                   keys + idx * n_embd_k_, 
                   n_embd_k_ * sizeof(float));
        std::memcpy(compressed_values + out_idx * n_embd_v_, 
                   values + idx * n_embd_v_, 
                   n_embd_v_ * sizeof(float));
        out_idx++;
    }
    
    n_kept_tokens_ = kept_indices.size();
}

void AsymKVCompressor::compute_key_similarity(
    const float* keys,
    int n_tokens,
    float* similarity
) {
    // Compute pairwise cosine similarity
    for (int i = 0; i < n_tokens; ++i) {
        for (int j = i; j < n_tokens; ++j) {
            if (i == j) {
                similarity[i * n_tokens + j] = 1.0f;
            } else {
                float sim = cosine_similarity(keys + i * n_embd_k_, 
                                            keys + j * n_embd_k_, 
                                            n_embd_k_);
                similarity[i * n_tokens + j] = sim;
                similarity[j * n_tokens + i] = sim;
            }
        }
    }
}

void AsymKVCompressor::merge_similar_keys(
    const float* keys,
    int n_tokens,
    float* merged_keys,
    std::vector<int>& kept_indices
) {
    // Cluster similar keys
    std::vector<std::vector<int>> clusters;
    cluster_keys(keys, n_tokens, config_.key_similarity_threshold, clusters);
    
    // Merge keys within each cluster
    int out_idx = 0;
    for (const auto& cluster : clusters) {
        if (cluster.empty()) continue;
        
        // Keep the first token in cluster as representative
        kept_indices.push_back(cluster[0]);
        
        // Merge keys in cluster
        merge_cluster(keys, cluster, n_embd_k_, merged_keys + out_idx * n_embd_k_);
        out_idx++;
    }
}

float AsymKVCompressor::cosine_similarity(
    const float* key1,
    const float* key2,
    int n_embd
) {
    float dot = 0.0f;
    float norm1 = 0.0f;
    float norm2 = 0.0f;
    
    for (int d = 0; d < n_embd; ++d) {
        dot += key1[d] * key2[d];
        norm1 += key1[d] * key1[d];
        norm2 += key2[d] * key2[d];
    }
    
    if (norm1 < 1e-10f || norm2 < 1e-10f) {
        return 0.0f;
    }
    
    return dot / (std::sqrt(norm1) * std::sqrt(norm2));
}

void AsymKVCompressor::cluster_keys(
    const float* keys,
    int n_tokens,
    float threshold,
    std::vector<std::vector<int>>& clusters
) {
    std::vector<bool> assigned(n_tokens, false);
    
    for (int i = 0; i < n_tokens; ++i) {
        if (assigned[i]) continue;
        
        // Start new cluster with token i
        std::vector<int> cluster;
        cluster.push_back(i);
        assigned[i] = true;
        
        // Find all similar tokens
        for (int j = i + 1; j < n_tokens; ++j) {
            if (assigned[j]) continue;
            
            float sim = cosine_similarity(keys + i * n_embd_k_, 
                                        keys + j * n_embd_k_, 
                                        n_embd_k_);
            
            if (sim >= threshold) {
                cluster.push_back(j);
                assigned[j] = true;
            }
        }
        
        clusters.push_back(cluster);
    }
}

void AsymKVCompressor::merge_cluster(
    const float* keys,
    const std::vector<int>& cluster,
    int n_embd,
    float* merged_key
) {
    if (cluster.empty()) return;
    
    // Initialize to zero
    std::memset(merged_key, 0, n_embd * sizeof(float));
    
    // Sum all keys in cluster
    for (int idx : cluster) {
        const float* key = keys + idx * n_embd;
        for (int d = 0; d < n_embd; ++d) {
            merged_key[d] += key[d];
        }
    }
    
    // Average
    float scale = 1.0f / cluster.size();
    for (int d = 0; d < n_embd; ++d) {
        merged_key[d] *= scale;
    }
}

void AsymKVCompressor::compute_importance(
    const float* keys,
    const float* values,
    int n_tokens,
    float* importance
) {
    // Simple importance: combination of key norm and value norm
    for (int i = 0; i < n_tokens; ++i) {
        const float* key = keys + i * n_embd_k_;
        const float* value = values + i * n_embd_v_;
        
        float key_norm = 0.0f;
        float value_norm = 0.0f;
        
        for (int d = 0; d < n_embd_k_; ++d) {
            key_norm += key[d] * key[d];
        }
        for (int d = 0; d < n_embd_v_; ++d) {
            value_norm += value[d] * value[d];
        }
        
        importance[i] = std::sqrt(key_norm) + std::sqrt(value_norm);
    }
}

float AsymKVCompressor::get_key_compression() const {
    return config_.key_compression_ratio;
}

float AsymKVCompressor::get_value_compression() const {
    return config_.value_compression_ratio;
}

// Helper functions
namespace AsymKVUtil {

float compute_key_homogeneity(
    const float* keys,
    int n_tokens,
    int n_embd,
    int window_size
) {
    if (n_tokens < 2) return 1.0f;
    
    float total_similarity = 0.0f;
    int count = 0;
    
    for (int i = 0; i < n_tokens - 1; ++i) {
        for (int j = i + 1; j < std::min(i + window_size, n_tokens); ++j) {
            const float* key1 = keys + i * n_embd;
            const float* key2 = keys + j * n_embd;
            
            // Compute cosine similarity
            float dot = 0.0f, norm1 = 0.0f, norm2 = 0.0f;
            for (int d = 0; d < n_embd; ++d) {
                dot += key1[d] * key2[d];
                norm1 += key1[d] * key1[d];
                norm2 += key2[d] * key2[d];
            }
            
            if (norm1 > 1e-10f && norm2 > 1e-10f) {
                total_similarity += dot / (std::sqrt(norm1) * std::sqrt(norm2));
                count++;
            }
        }
    }
    
    return (count > 0) ? total_similarity / count : 0.0f;
}

float compute_value_heterogeneity(
    const float* values,
    int n_tokens,
    int n_embd
) {
    if (n_tokens < 2) return 0.0f;
    
    // Compute variance of value norms
    std::vector<float> norms(n_tokens);
    for (int i = 0; i < n_tokens; ++i) {
        const float* value = values + i * n_embd;
        float norm = 0.0f;
        for (int d = 0; d < n_embd; ++d) {
            norm += value[d] * value[d];
        }
        norms[i] = std::sqrt(norm);
    }
    
    float mean = 0.0f;
    for (float n : norms) mean += n;
    mean /= n_tokens;
    
    float variance = 0.0f;
    for (float n : norms) {
        float diff = n - mean;
        variance += diff * diff;
    }
    variance /= n_tokens;
    
    return variance;
}

float detect_asymmetry_degree(
    const float* keys,
    const float* values,
    int n_tokens,
    int n_embd
) {
    float homogeneity = compute_key_homogeneity(keys, n_tokens, n_embd);
    float heterogeneity = compute_value_heterogeneity(values, n_tokens, n_embd);
    
    // Asymmetry degree = homogeneity - normalized heterogeneity
    return homogeneity - heterogeneity;
}

} // namespace AsymKVUtil

} // namespace kv_cache_opt
