#pragma once

#include <cstdlib>

// Runtime opt-in for the sacroferno no-DP4A kernels (Maxwell / SM 5.x and P100 / SM 6.0).
// The kernels are also protected by a device check (cc < GGML_CUDA_CC_DP4A), so a P40
// (cc 6.1, DP4A present) never takes them. They are compiled into every CUDA build; this
// switch is what makes enabling them a one-env-variable decision on the target card.
static inline bool ggml_cuda_maxwell_nodp4a_enabled() {
    static const bool enabled = []() {
        const char * env = std::getenv("GGML_CUDA_MAXWELL_NODP4A");
        return env != nullptr && env[0] == '1' && env[1] == '\0';
    }();
    return enabled;
}
