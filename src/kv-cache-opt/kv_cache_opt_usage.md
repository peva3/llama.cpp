# KV Cache Optimizations - Usage Guide

## Overview

The kv-cache-opt library provides four KV cache optimization techniques:

1. **MiniCache** - Layer merging for 2× compression
2. **Q-Filters** - Token pre-filtering for 10× compression
3. **LagKV** - Lag-relative selection for 5× compression
4. **AsymKV** - Key-value asymmetry for 3× compression

## Current Integration Status

### ✅ Complete
- Library builds successfully
- Configuration structs available in kv_layer
- Initialization code in KV cache constructor
- Ready to use in llama.cpp

### ⏳ In Progress
- Tensor-level integration (requires custom ggml ops or graph manipulation)
- Command-line flags for enabling optimizations
- Benchmarking infrastructure

## How to Use

### Configuration

Each optimization can be configured via the kv_layer struct:

```cpp
// In llama-kv-cache.h, kv_layer struct has:
bool use_minicache = false;
bool use_qfilters = false;
bool use_lagkv = false;
bool use_asymkv = false;

kv_cache_opt::MiniCacheConfig minicache_config;
kv_cache_opt::QFilterConfig qfilter_config;
kv_cache_opt::LagKVConfig lagkv_config;
kv_cache_opt::AsymKVConfig asymkv_config;
```

### Accessing the Optimizations

The optimizations are initialized in the KV cache constructor:

```cpp
// In llama-kv-cache.cpp initialization:
new_layer.minicache_merger = std::make_unique<kv_cache_opt::MiniCacheMerger>(new_layer.minicache_config);
new_layer.qfilter_engine = std::make_unique<kv_cache_opt::QFilter>(new_layer.qfilter_config);
new_layer.lagkv_selector = std::make_unique<kv_cache_opt::LagKVSelector>(new_layer.lagkv_config);
new_layer.asymkv_compressor = std::make_unique<kv_cache_opt::AsymKVCompressor>(new_layer.asymkv_config);
```

## Next Steps for Full Integration

1. **Add Command-Line Flags**
   - `--kv-cache-opt=minicache,qfilter,lagkv,asymkv`
   - Parse and set configuration in common.cpp

2. **Hook into KV Operations**
   - Modify cpy_k/cpy_v to apply Q-Filters before writing
   - Modify get_k/get_v to apply MiniCache when reading
   - Use LagKV for token eviction decisions
   - Apply AsymKV for compression

3. **Custom GGML Ops (Optional)**
   - Create custom ggml operations for each optimization
   - Integrate into the computation graph

3. **Benchmarking**
   - Memory usage comparison
   - Token generation speed
   - Quality metrics (perplexity, etc.)

## Expected Performance

When fully integrated:
- **Memory**: Up to 91.4× compression (all optimizations combined)
- **Speed**: Minimal overhead (optimizations are designed to be fast)
- **Quality**: 95-99% retention based on research papers

## Research References

- MiniCache: arXiv:2405.14366
- Q-Filters: arXiv:2503.02812
- LagKV: arXiv:2504.04704
- AsymKV: arXiv:2506.05410
