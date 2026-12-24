// SPDX-License-Identifier: MIT
// Copyright (c) 2026 sacroferno
// Ported from ggml/src/ggml-cuda/fattn-dec-nodp4a.cuh in sacroferno/llama-cpp-nodp4a-opt (commit f2e75bf).
#pragma once
// Single-token (decode) attention for NVIDIA GPUs without __dp4a (compute capability < 6.1, e.g. Maxwell),
// K/V cache in q8_0 (or f16).
//
// Principle: decode attention is bound by reading the K/V cache, so every byte must be read once and the arithmetic
// must stay below the memory time:
//   - one block serves all G query heads that share a K/V head (GQA): a K/V row is read once, not G times;
//   - the K/V length is split over blocks (parallel_blocks of launch_fattn), partial results are merged by the
//     generic flash_attn_combine_results (same (max, sum) meta convention, natural-log units);
//   - int8 values are converted in registers (byte permute into a float mantissa) and multiplied with fp32 Q by FMA:
//     no emulated dp4a, and Q is not requantized to q8_1;
//   - a warp takes P = 32/G rows per step; the P*G dot products are reduced with a transposing butterfly, after which
//     lane j owns score (row j/G, head j%G): one exp per lane per step instead of P*G.
// A lane holds E = D/32 consecutive dims of a row. Scores are kept in log2 units (Q pre-scaled by log2(e)).
// Self-contained (byte offsets of the ggml block layouts), so the same code can be tested outside ggml.

#include <cfloat>
#include <cstdint>
#include <cuda_fp16.h>

namespace fattn_dec_nodp4a {

constexpr float LOG2E = 1.4426950408889634f;
constexpr float LN2   = 0.6931471805599453f;
constexpr float MAX_OFFSET = 3.0f; // headroom of the running max, log2 units (= FATTN_KQ_MAX_OFFSET of ggml)

enum kv_type { KV_Q8_0, KV_F16 };

// signed byte k of w as float, exactly: the biased byte becomes the low mantissa byte of 2^23
static __device__ __forceinline__ float i8_to_f(uint32_t w_biased, int k) {
    return __int_as_float((int) __byte_perm(w_biased, 0x4B000000u, 0x7540u | (uint32_t) k)) - 8388736.0f;
}

// Raw registers of a lane's E values of one row and the row-part scale. Rows start 4-byte aligned (checked on the
// host), so where a lane's bytes sit inside a row depends on the lane only and is computed once (struct lanepos).
template <kv_type T, int E> struct row_part;

template <int E> struct row_part<KV_Q8_0, E> {
    struct lanepos {
        int off_d, off_w; uint32_t sh;
        __device__ __forceinline__ explicit lanepos(int lane) {
            const int i0 = lane*E;                     // first dim of the lane
            off_d = (i0/32)*34;                        // q8_0 block: half d, then 32 int8
            const int off_q = off_d + 2 + i0 % 32;     // only 2-byte aligned
            off_w = off_q & ~3;
            sh = 8u * (uint32_t) (off_q & 3);
        }
    };
    uint32_t w[E/4];
    float d;
    __device__ __forceinline__ void load(const char * row, const lanepos & L) {
        d = __half2float(__ldg((const __half *) (row + L.off_d)));
        const uint32_t * q = (const uint32_t *) (row + L.off_w);
        // E bytes starting sh/8 bytes into word 0: word E/4 holds wanted bytes only if sh != 0. Reading it otherwise
        // would touch bytes past the lane's data, past the row end for the lane holding the row's last bytes
        // (and past the buffer end for the last row of the cache).
        uint32_t r[E/4 + 1];
#pragma unroll
        for (int i = 0; i < E/4; ++i) {
            r[i] = __ldg(q + i);
        }
        r[E/4] = L.sh ? __ldg(q + E/4) : 0u;
#pragma unroll
        for (int i = 0; i < E/4; ++i) {
            w[i] = __funnelshift_r(r[i], r[i + 1], L.sh);
        }
    }
    __device__ __forceinline__ void values(float (&v)[E]) const {
#pragma unroll
        for (int i = 0; i < E/4; ++i) {
            const uint32_t b = w[i] ^ 0x80808080u;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                v[4*i + k] = i8_to_f(b, k);
            }
        }
    }
};

template <int E> struct row_part<KV_F16, E> {
    struct lanepos {
        int off;
        __device__ __forceinline__ explicit lanepos(int lane) : off(lane*E*2) {}
    };
    uint32_t w[E/2];
    float d;
    __device__ __forceinline__ void load(const char * row, const lanepos & L) {
        const uint32_t * p = (const uint32_t *) (row + L.off);
#pragma unroll
        for (int i = 0; i < E/2; ++i) {
            w[i] = __ldg(p + i);
        }
        d = 1.0f;
    }
    __device__ __forceinline__ void values(float (&v)[E]) const {
#pragma unroll
        for (int i = 0; i < E/2; ++i) {
            const float2 f = __half22float2(*(const __half2 *) &w[i]);
            v[2*i] = f.x; v[2*i + 1] = f.y;
        }
    }
};

// Transposing butterfly: lane j ends with the warp sum of value j (32 values per lane in, 1 out).
// One step per template level, so that every register index is a compile-time constant: with a runtime step size
// the compiler keeps the loop and emulates the indexing with predicated moves.
// The select is done on values with a bit mask for the same reason.
template <int N>
static __device__ __forceinline__ void butterfly_step(float (&x)[32], int lane) {
    const uint32_t up = (lane & N) ? 0xFFFFFFFFu : 0u;
#pragma unroll
    for (int i = 0; i < N; ++i) {
        const uint32_t a = __float_as_uint(x[i]), b = __float_as_uint(x[i + N]);
        const float send = __uint_as_float((a & up) | (b & ~up));
        const float keep = __uint_as_float((b & up) | (a & ~up));
        x[i] = keep + __shfl_xor_sync(0xFFFFFFFFu, send, N);
    }
    if constexpr (N > 1) {
        butterfly_step<N/2>(x, lane);
    }
}

static __device__ __forceinline__ float reduce_transpose(float (&x)[32], int lane) {
    butterfly_step<16>(x, lane);
    return x[0];
}

// Kernel with the signature of ggml's fattn_kernel_t. Grid: x = query column, y = parallel blocks over K/V,
// z = K/V head * sequence. Block: NW warps. Every column repeats the arithmetic of a single query (a few columns, e.g.
// a token and its draft tokens, get the results of single-token steps when the K/V split does not depend on the
// number of columns: launch_fattn column_invariant).
template <int D, int G, int NW, kv_type TK, kv_type TV>
__launch_bounds__(NW*32, 1)
static __global__ void attend(
        const float2 * Q_ptr, const char * K, const char * V, const half * mask, const float * sinks,
        const int * KV_max, const int * KV_rows, float * dst, float2 * dst_meta,
        const float scale, const float max_bias, const float m0, const float m1, const uint32_t n_head_log2,
        const float logit_softcap,
        const int32_t ne00, const uint3 ne01, const int32_t ne02, const int32_t ne03,
                            const int32_t nb01, const int32_t nb02, const int32_t nb03,
        const int32_t ne10, const int32_t ne11, const int32_t ne12, const int32_t ne13,
                            const int32_t nb11, const int32_t nb12, const int64_t nb13,
                            const int32_t nb21, const int32_t nb22, const int64_t nb23,
                            const int32_t ne31, const int32_t ne32, const int32_t ne33,
                            const int32_t nb31, const int64_t nb32, const int64_t nb33,
        const fattn_bias_indexed bias) {
    (void) sinks; (void) bias; (void) nb32;
    constexpr int E = D/32;  // dims per lane
    constexpr int P = 32/G;  // rows per warp step
    constexpr int T = NW*P;  // rows per block step
    static_assert(D % 32 == 0 && (E == 4 || E == 8), "D must be 128 or 256");
    static_assert(32 % G == 0 && P*G == 32, "G must divide 32");

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int ic       = blockIdx.x;  // query column
    const int sequence = blockIdx.z / ne12;
    const int kv_head  = blockIdx.z - sequence*ne12;
    const int head0    = kv_head*G;

    K += nb13*sequence + (int64_t) nb12*kv_head;
    V += nb23*sequence + (int64_t) nb22*kv_head;
    const half * maskh = mask ? mask + nb33*(sequence % ne33) + (int64_t) nb31*ic : nullptr;

    // Q of the G heads, this lane's dims, in log2 units
    float q[G][E];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const float * Qg = (const float *) (Q_ptr + (int64_t) nb03*sequence + (int64_t) nb02*(head0 + g) + (int64_t) nb01*ic);
#pragma unroll
        for (int e = 0; e < E; ++e) {
            q[g][e] = Qg[lane*E + e] * (scale*LOG2E);
        }
    }

    float acc[G][E];
#pragma unroll
    for (int g = 0; g < G; ++g) {
#pragma unroll
        for (int e = 0; e < E; ++e) {
            acc[g][e] = 0.0f;
        }
    }
    // lane j keeps the running max and sum of head j % G (identical in all lanes of that head)
    float m_own = -FLT_MAX/2.0f;
    float l_own = 0.0f;
    const int g_own = lane % G;
    const int p_own = lane / G;

    const typename row_part<TK, E>::lanepos LK(lane);
    const typename row_part<TV, E>::lanepos LV(lane);
    const int k_end = KV_max ? KV_max[sequence*gridDim.x + blockIdx.x] : ne11;
    const int k_first = blockIdx.y*T + warp*P;
    const char * Kp = K + (int64_t) nb11*k_first; // row k0 of this warp; advanced by pointer increments
    const char * Vp = V + (int64_t) nb21*k_first;
    const int64_t K_step = (int64_t) nb11*(gridDim.y*T);
    const int64_t V_step = (int64_t) nb21*(gridDim.y*T);
    for (int k0 = k_first; k0 < k_end; k0 += gridDim.y*T, Kp += K_step, Vp += V_step) {
        row_part<TK, E> kr[P];
        row_part<TV, E> vr[P];
#pragma unroll
        for (int p = 0; p < P; ++p) {
            kr[p].load(Kp + p*nb11, LK);
        }
#pragma unroll
        for (int p = 0; p < P; ++p) {
            vr[p].load(Vp + p*nb21, LV);
        }

        // partial dot products of this lane, value index p*G + g
        float s[32];
#pragma unroll
        for (int p = 0; p < P; ++p) {
            float kv[E];
            kr[p].values(kv);
#pragma unroll
            for (int g = 0; g < G; ++g) {
                float t = 0.0f;
#pragma unroll
                for (int e = 0; e < E; ++e) {
                    t = fmaf(q[g][e], kv[e], t);
                }
                s[p*G + g] = t*kr[p].d;
            }
        }
        float sc = reduce_transpose(s, lane); // score of (row p_own, head g_own)
        if (maskh) {
            sc += __half2float(maskh[k0 + p_own]) * LOG2E;
        }

        // running max per head: reduce over the lanes of the same head (lane bits above log2(G))
        float mx = sc;
#pragma unroll
        for (int o = G; o < 32; o <<= 1) {
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, o));
        }
        const float m_new = fmaxf(m_own, mx + MAX_OFFSET);
        const float r_own = exp2f(m_own - m_new);
        m_own = m_new;
        const float w = exp2f(sc - m_new);
        float wsum = w;
#pragma unroll
        for (int o = G; o < 32; o <<= 1) {
            wsum += __shfl_xor_sync(0xFFFFFFFFu, wsum, o);
        }
        l_own = l_own*r_own + wsum;

#pragma unroll
        for (int g = 0; g < G; ++g) {
            const float r = __shfl_sync(0xFFFFFFFFu, r_own, g);
#pragma unroll
            for (int e = 0; e < E; ++e) {
                acc[g][e] *= r;
            }
        }
#pragma unroll
        for (int p = 0; p < P; ++p) {
            float vv[E];
            vr[p].values(vv);
#pragma unroll
            for (int g = 0; g < G; ++g) {
                const float wp = __shfl_sync(0xFFFFFFFFu, w, p*G + g) * vr[p].d;
#pragma unroll
                for (int e = 0; e < E; ++e) {
                    acc[g][e] = fmaf(wp, vv[e], acc[g][e]);
                }
            }
        }
    }

    // merge the warps of the block
    __shared__ float sm_acc[NW][G][D];
    __shared__ float sm_m[NW][G];
    __shared__ float sm_l[NW][G];
#pragma unroll
    for (int g = 0; g < G; ++g) {
#pragma unroll
        for (int e = 0; e < E; ++e) {
            sm_acc[warp][g][lane*E + e] = acc[g][e];
        }
    }
    if (lane < G) {
        sm_m[warp][lane] = m_own;
        sm_l[warp][lane] = l_own;
    }
    __syncthreads();

    const int j_dst0 = (sequence*(int) ne01.z + ic)*ne02 + head0;
    for (int idx = warp*32 + lane; idx < G*D; idx += NW*32) {
        const int g = idx / D;
        const int i = idx - g*D;
        float mb = sm_m[0][g];
#pragma unroll
        for (int w2 = 1; w2 < NW; ++w2) {
            mb = fmaxf(mb, sm_m[w2][g]);
        }
        float num = 0.0f, den = 0.0f;
#pragma unroll
        for (int w2 = 0; w2 < NW; ++w2) {
            const float f = exp2f(sm_m[w2][g] - mb);
            num = fmaf(f, sm_acc[w2][g][i], num);
            den = fmaf(f, sm_l[w2][g], den);
        }
        const int j_dst = j_dst0 + g;
        if (gridDim.y == 1) {
            dst[(int64_t) j_dst*D + i] = num/den;
        } else {
            dst[((int64_t) j_dst*gridDim.y + blockIdx.y)*D + i] = num;
            if (i == 0) {
                dst_meta[(int64_t) j_dst*gridDim.y + blockIdx.y] = make_float2(mb*LN2, den);
            }
        }
    }
}

} // namespace fattn_dec_nodp4a
