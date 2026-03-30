# KV Cache Optimizations
# MiniCache + Q-Filters + LagKV + AsymKV
#
# Platform Support:
# - CPU: Full support (AVX2/FMA SIMD optimizations)
# - CUDA: Supported (CPU fallback for kv-cache-opt operations)
# - HIP (AMD): Supported (CPU fallback for kv-cache-opt operations)
# - Metal (Apple Silicon): Supported (CPU fallback for kv-cache-opt operations)

add_library(kv_cache_opt
    minicache.h
    minicache.cpp
    qfilters.h
    qfilters.cpp
    lagkv.h
    lagkv.cpp
    asymkv.h
    asymkv.cpp
)

target_include_directories(kv_cache_opt PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/..
    ${CMAKE_CURRENT_SOURCE_DIR}/../../ggml/include
)

# SIMD optimization flags for CPU backends
# Note: kv-cache-opt uses CPU implementations for all platforms
# CUDA/HIP/Metal backends will use these CPU implementations
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU")
        # GCC: Enable AVX2/FMA for x86_64
        if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
            target_compile_options(kv_cache_opt PRIVATE -mavx2 -mfma)
        endif()
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        # Clang: Enable AVX2/FMA for x86_64, ARM optimizations for ARM64
        if(NOT MSVC)
            if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
                target_compile_options(kv_cache_opt PRIVATE -mavx2 -mfma)
            elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
                # ARM NEON is typically auto-vectorized, but we can hint
                target_compile_options(kv_cache_opt PRIVATE -march=armv8-a+neon)
            endif()
        endif()
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "AppleClang")
        # Apple Clang: Optimize for Apple Silicon
        if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64")
            # Apple Silicon (M1/M2/M3): NEON optimizations
            target_compile_options(kv_cache_opt PRIVATE -march=armv8.5-a+neon)
        else()
            # Intel Mac: AVX2
            target_compile_options(kv_cache_opt PRIVATE -mavx2 -mfma)
        endif()
    endif()
endif()

# Platform-specific notes
if(GGML_USE_CUDA)
    message(STATUS "KV Cache Optimizations: CPU implementations (CUDA backend will use CPU fallback)")
elseif(GGML_USE_HIP)
    message(STATUS "KV Cache Optimizations: CPU implementations (HIP backend will use CPU fallback)")
elseif(GGML_USE_METAL)
    message(STATUS "KV Cache Optimizations: CPU implementations (Metal backend will use CPU fallback)")
else()
    message(STATUS "KV Cache Optimizations: MiniCache + Q-Filters + LagKV + AsymKV enabled (CPU)")
endif()
