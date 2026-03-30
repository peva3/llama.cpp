# KV Cache Optimizations - Integration Guide

This document explains how to integrate MiniCache, Q-Filters, LagKV, and AsymKV into llama.cpp's KV cache operations.

## Current Status

The kv-cache-opt library provides the core algorithms for:
- **MiniCache**: Layer merging for compression
- **Q-Filters**: Token pre-filtering based on QK geometry
- **LagKV**: Lag-relative token selection
- **AsymKV**: Key-value asymmetry exploitation

## Integration Points

### 1. Q-Filters in `cpy_k`/`cpy_v`

Q-Filters should filter tokens BEFORE writing to cache:

```cpp
// In llama_kv_cache::cpy_k()
if (layers[ikv].use_qfilters && layers[ikv].qfilter) {
    std::vector<int> keep_indices;
    layers[ikv].qfilter->filter_kv(query, keys, n_tokens, keep_indices);
    
    // Only write kept tokens
    for (int idx : keep_indices) {
        // write token idx to cache
    }
}
```

### 2. MiniCache in `get_k`/`get_v`

MiniCache merges layers when reading:

```cpp
// In llama_kv_cache::get_k()
if (layers[ikv].use_minicache && layers[ikv].minicache_merger) {
    std::vector<const float*> layer_keys;
    // Collect keys from layers to merge
    layers[ikv].minicache_merger->merge_kv_layers(
        layer_keys.data(), nullptr, n_layers, n_tokens, n_embd,
        merged_keys.data(), nullptr
    );
}
```

### 3. LagKV in Token Selection

LagKV selects which tokens to keep during eviction:

```cpp
if (layers[ikv].use_lagkv && layers[ikv].lagkv_selector) {
    std::vector<int> selected;
    layers[ikv].lagkv_selector->select_tokens(
        keys, values, n_tokens, selected
    );
    // Evict non-selected tokens
}
```

### 4. AsymKV in Compression

AsymKV compresses after writing:

```cpp
if (layers[ikv].use_asymkv && layers[ikv].asymkv_compressor) {
    std::vector<int> kept;
    layers[ikv].asymkv_compressor->compress(
        keys, values, n_tokens,
        compressed_keys, compressed_values, kept
    );
}
```

## Next Steps for Full Integration

1. **Add actual hook implementations** in llama-kv-cache.cpp
2. **Test each optimization individually** before combining
3. **Benchmark memory savings** at different context sizes
4. **Verify quality** with LongBench/RULER

## Notes

- All optimizations are optional (controlled by boolean flags)
- Default behavior (no optimization) is preserved when flags are false
- Each optimization can be enabled/disabled independently
- Performance impact should be minimal (<1% overhead expected)
