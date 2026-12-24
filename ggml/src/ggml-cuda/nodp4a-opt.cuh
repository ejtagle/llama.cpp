#pragma once

#include <cstdlib>

// Runtime switch for the sacroferno no-DP4A kernels (Maxwell / SM 5.x and P100 / SM 6.0).
// Default ON for the cards that need them: the kernels are also protected by a device check
// (cc < GGML_CUDA_CC_DP4A), so a P40 (cc 6.1, DP4A present) never takes them.
// Set GGML_CUDA_MAXWELL_NODP4A=0 to disable them on a pre-DP4A card.
static inline bool ggml_cuda_maxwell_nodp4a_enabled() {
    static const bool enabled = []() {
        const char * env = std::getenv("GGML_CUDA_MAXWELL_NODP4A");
        if (env == nullptr) {
            return true;
        }
        return env[0] == '1' && env[1] == '\0';
    }();
    return enabled;
}
