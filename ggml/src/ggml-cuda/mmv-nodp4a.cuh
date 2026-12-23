// SPDX-License-Identifier: MIT
// Copyright (c) 2026 sacroferno
// Ported from ggml/src/ggml-cuda/mmv-nodp4a.cuh in sacroferno/llama-cpp-nodp4a-opt.
#pragma once
// Matrix-vector product for k-quants on NVIDIA GPUs without __dp4a (compute capability < 6.1, e.g. Maxwell).
//
// Principle: on these GPUs the int8 dot product of the generic MMVQ path is emulated byte by byte and the kernels
// become instruction-bound well below the memory bandwidth. Here the weights are dequantized in registers and
// multiplied with the fp32 activations by FMA, so the kernel is bound by reading the weights:
//   - a lane reads 16 bytes of quants (32 weights) per step; 8 lanes cover one 256-weight super-block,
//   - a warp processes R rows at once, the activations a lane needs are loaded once and reused for the R rows,
//   - per-block scales are decoded without branches from whole 32-bit words.
// Self-contained (byte offsets of the ggml block layouts), so the same code can be tested outside ggml.

#include <climits>
#include <cstdint>
#include <cuda_fp16.h>

namespace mmv_nodp4a {

constexpr int QK = 256;

// 16 bytes from an address that is only 2-byte aligned (Q6_K blocks are 210 bytes)
static __device__ __forceinline__ uint4 load16_unaligned(const uint8_t * p) {
    const uintptr_t a = (uintptr_t) p;
    const uint32_t * w = (const uint32_t *) (a & ~(uintptr_t) 3);
    const uint32_t sh = 8u * (uint32_t) (a & 3);
    const uint32_t w0 = __ldg(w), w1 = __ldg(w + 1), w2 = __ldg(w + 2), w3 = __ldg(w + 3), w4 = __ldg(w + 4);
    return make_uint4(__funnelshift_r(w0, w1, sh), __funnelshift_r(w1, w2, sh),
                      __funnelshift_r(w2, w3, sh), __funnelshift_r(w3, w4, sh));
}

// Q4_K / Q5_K scales and mins of sub-blocks 2c and 2c+1 from the three 32-bit words of scales[12]
static __device__ __forceinline__ void k4_scales(int c, uint32_t u0, uint32_t u1, uint32_t u2,
                                                 float & sc1, float & sc2, float & m1, float & m2) {
    const uint32_t d = c < 2 ? (u0 & 0x3F3F3F3Fu) : ((u2 & 0x0F0F0F0Fu) | ((u0 >> 2) & 0x30303030u));
    const uint32_t m = c < 2 ? (u1 & 0x3F3F3F3Fu) : (((u2 >> 4) & 0x0F0F0F0Fu) | ((u1 >> 2) & 0x30303030u));
    const int b = 16 * (c & 1);
    sc1 = (float) ((d >> b) & 0xFF); sc2 = (float) ((d >> (b + 8)) & 0xFF);
    m1  = (float) ((m >> b) & 0xFF); m2  = (float) ((m >> (b + 8)) & 0xFF);
}

// Each type: block size, where a lane's 16 low-nibble and 16 high-nibble weights sit inside the super-block
// (x offsets), and the lane's partial dot product for one block given those 32 activations.
// Lane coordinates inside its 8-lane group: p = 0..7.

struct q4_K {
    static constexpr int bytes = 144;  // d, dmin, scales[12], qs[128]
    static __device__ __forceinline__ void xoff(int p, int & lo, int & hi) { const int c = p >> 1, h = p & 1; lo = c*64 + 16*h; hi = lo + 32; }
    static __device__ __forceinline__ float dot(const uint8_t * blk, int p, const float * xl, const float * xh, float sl, float sh) {
        const int c = p >> 1, h = p & 1;
        const uint4 hd = __ldg((const uint4 *) blk);
        const uint4 q  = __ldg((const uint4 *) (blk + 16 + c*32 + 16*h));
        const uint32_t qw[4] = {q.x, q.y, q.z, q.w};
        float dl = 0.f, dh = 0.f;
#pragma unroll
        for (int t = 0; t < 4; t++) {
#pragma unroll
            for (int k = 0; k < 4; k++) {
                dl += (float) ((qw[t] >> (8*k))     & 0xF) * xl[4*t + k];
                dh += (float) ((qw[t] >> (8*k + 4)) & 0xF) * xh[4*t + k];
            }
        }
        float sc1, sc2, m1, m2; k4_scales(c, hd.y, hd.z, hd.w, sc1, sc2, m1, m2);
        const float2 dm = __half22float2(*(const __half2 *) &hd.x);
        return dm.x*(sc1*dl + sc2*dh) - dm.y*(m1*sl + m2*sh);
    }
    // the same per vector for N vectors: the weights are decoded once
    template <int N, typename XA>
    static __device__ __forceinline__ void dotn(const uint8_t * blk, int p, const XA & x, const float * sl, const float * sh, float * out) {
        const int c = p >> 1, h = p & 1;
        const uint4 hd = __ldg((const uint4 *) blk);
        const uint4 q  = __ldg((const uint4 *) (blk + 16 + c*32 + 16*h));
        const uint32_t qw[4] = {q.x, q.y, q.z, q.w};
        float dl[N], dh[N];
#pragma unroll
        for (int j = 0; j < N; j++) { dl[j] = 0.f; dh[j] = 0.f; }
#pragma unroll
        for (int t = 0; t < 4; t++) {
#pragma unroll
            for (int k = 0; k < 4; k++) {
                const float wl = (float) ((qw[t] >> (8*k))     & 0xF);
                const float wh = (float) ((qw[t] >> (8*k + 4)) & 0xF);
#pragma unroll
                for (int j = 0; j < N; j++) { dl[j] += wl * x.l(j, 4*t + k); dh[j] += wh * x.h(j, 4*t + k); }
            }
        }
        float sc1, sc2, m1, m2; k4_scales(c, hd.y, hd.z, hd.w, sc1, sc2, m1, m2);
        const float2 dm = __half22float2(*(const __half2 *) &hd.x);
#pragma unroll
        for (int j = 0; j < N; j++) out[j] = dm.x*(sc1*dl[j] + sc2*dh[j]) - dm.y*(m1*sl[j] + m2*sh[j]);
    }
};

struct q5_K {
    static constexpr int bytes = 176;  // d, dmin, scales[12], qh[32], qs[128]
    static __device__ __forceinline__ void xoff(int p, int & lo, int & hi) { const int c = p >> 1, h = p & 1; lo = c*64 + 16*h; hi = lo + 32; }
    static __device__ __forceinline__ float dot(const uint8_t * blk, int p, const float * xl, const float * xh, float sl, float sh) {
        const int c = p >> 1, h = p & 1;
        const uint4 hd = __ldg((const uint4 *) blk);
        const uint4 qh = __ldg((const uint4 *) (blk + 16 + 16*h));
        const uint4 q  = __ldg((const uint4 *) (blk + 48 + c*32 + 16*h));
        const uint32_t qw[4] = {q.x, q.y, q.z, q.w}, hw[4] = {qh.x, qh.y, qh.z, qh.w};
        float dl = 0.f, dh = 0.f;
#pragma unroll
        for (int t = 0; t < 4; t++) {
            const uint32_t hl = hw[t] >> (2*c), hh = hw[t] >> (2*c + 1);  // bit 2c / 2c+1 of each qh byte
#pragma unroll
            for (int k = 0; k < 4; k++) {
                dl += (float) (((qw[t] >> (8*k))     & 0xF) | (((hl >> (8*k)) & 1) << 4)) * xl[4*t + k];
                dh += (float) (((qw[t] >> (8*k + 4)) & 0xF) | (((hh >> (8*k)) & 1) << 4)) * xh[4*t + k];
            }
        }
        float sc1, sc2, m1, m2; k4_scales(c, hd.y, hd.z, hd.w, sc1, sc2, m1, m2);
        const float2 dm = __half22float2(*(const __half2 *) &hd.x);
        return dm.x*(sc1*dl + sc2*dh) - dm.y*(m1*sl + m2*sh);
    }
    template <int N, typename XA>
    static __device__ __forceinline__ void dotn(const uint8_t * blk, int p, const XA & x, const float * sl, const float * sh, float * out) {
        const int c = p >> 1, h = p & 1;
        const uint4 hd = __ldg((const uint4 *) blk);
        const uint4 qh = __ldg((const uint4 *) (blk + 16 + 16*h));
        const uint4 q  = __ldg((const uint4 *) (blk + 48 + c*32 + 16*h));
        const uint32_t qw[4] = {q.x, q.y, q.z, q.w}, hw[4] = {qh.x, qh.y, qh.z, qh.w};
        float dl[N], dh[N];
#pragma unroll
        for (int j = 0; j < N; j++) { dl[j] = 0.f; dh[j] = 0.f; }
#pragma unroll
        for (int t = 0; t < 4; t++) {
            const uint32_t hl = hw[t] >> (2*c), hh = hw[t] >> (2*c + 1);
#pragma unroll
            for (int k = 0; k < 4; k++) {
                const float wl = (float) (((qw[t] >> (8*k))     & 0xF) | (((hl >> (8*k)) & 1) << 4));
                const float wh = (float) (((qw[t] >> (8*k + 4)) & 0xF) | (((hh >> (8*k)) & 1) << 4));
#pragma unroll
                for (int j = 0; j < N; j++) { dl[j] += wl * x.l(j, 4*t + k); dh[j] += wh * x.h(j, 4*t + k); }
            }
        }
        float sc1, sc2, m1, m2; k4_scales(c, hd.y, hd.z, hd.w, sc1, sc2, m1, m2);
        const float2 dm = __half22float2(*(const __half2 *) &hd.x);
#pragma unroll
        for (int j = 0; j < N; j++) out[j] = dm.x*(sc1*dl[j] + sc2*dh[j]) - dm.y*(m1*sl[j] + m2*sh[j]);
    }
};

struct q6_K {
    static constexpr int bytes = 210;  // ql[128], qh[64], scales[16] (int8), d
    // p: half n = p/4 (128 weights each), q = p%4; low nibbles -> 128n + 16q + k, high nibbles -> +64
    static __device__ __forceinline__ void xoff(int p, int & lo, int & hi) { const int n = p >> 2, q = p & 3; lo = 128*n + 16*q; hi = lo + 64; }
    static __device__ __forceinline__ float dot(const uint8_t * blk, int p, const float * xl, const float * xh, float sl, float sh) {
        const int n = p >> 2, q = p & 3, odd = q & 1, upper = q >> 1;
        const uint4 ql = load16_unaligned(blk + 64*n + 16*q);
        const uint4 qh = load16_unaligned(blk + 128 + 32*n + 16*odd);
        const uint32_t lw[4] = {ql.x, ql.y, ql.z, ql.w}, hw[4] = {qh.x, qh.y, qh.z, qh.w};
        const int shl = 2*upper, shh = 4 + 2*upper;  // qh bit pairs: (0,4) for ql[l], (2,6) for ql[l+32]
        float dl = 0.f, dh = 0.f;
#pragma unroll
        for (int t = 0; t < 4; t++) {
#pragma unroll
            for (int k = 0; k < 4; k++) {
                dl += (float) (((lw[t] >> (8*k))     & 0xF) | (((hw[t] >> (8*k + shl)) & 3) << 4)) * xl[4*t + k];
                dh += (float) (((lw[t] >> (8*k + 4)) & 0xF) | (((hw[t] >> (8*k + shh)) & 3) << 4)) * xh[4*t + k];
            }
        }
        const int8_t * sc = (const int8_t *) (blk + 192 + 8*n);
        const float d = __half2float(__ushort_as_half(__ldg((const unsigned short *) (blk + 208))));
        const float s1 = (float) __ldg(sc + odd + 2*upper), s2 = (float) __ldg(sc + odd + 2*upper + 4);
        return d*(s1*(dl - 32.f*sl) + s2*(dh - 32.f*sh));
    }
    template <int N, typename XA>
    static __device__ __forceinline__ void dotn(const uint8_t * blk, int p, const XA & x, const float * sl, const float * sh, float * out) {
        const int n = p >> 2, q = p & 3, odd = q & 1, upper = q >> 1;
        const uint4 ql = load16_unaligned(blk + 64*n + 16*q);
        const uint4 qh = load16_unaligned(blk + 128 + 32*n + 16*odd);
        const uint32_t lw[4] = {ql.x, ql.y, ql.z, ql.w}, hw[4] = {qh.x, qh.y, qh.z, qh.w};
        const int shl = 2*upper, shh = 4 + 2*upper;
        float dl[N], dh[N];
#pragma unroll
        for (int j = 0; j < N; j++) { dl[j] = 0.f; dh[j] = 0.f; }
#pragma unroll
        for (int t = 0; t < 4; t++) {
#pragma unroll
            for (int k = 0; k < 4; k++) {
                const float wl = (float) (((lw[t] >> (8*k))     & 0xF) | (((hw[t] >> (8*k + shl)) & 3) << 4));
                const float wh = (float) (((lw[t] >> (8*k + 4)) & 0xF) | (((hw[t] >> (8*k + shh)) & 3) << 4));
#pragma unroll
                for (int j = 0; j < N; j++) { dl[j] += wl * x.l(j, 4*t + k); dh[j] += wh * x.h(j, 4*t + k); }
            }
        }
        const int8_t * sc = (const int8_t *) (blk + 192 + 8*n);
        const float d = __half2float(__ushort_as_half(__ldg((const unsigned short *) (blk + 208))));
        const float s1 = (float) __ldg(sc + odd + 2*upper), s2 = (float) __ldg(sc + odd + 2*upper + 4);
#pragma unroll
        for (int j = 0; j < N; j++) out[j] = d*(s1*(dl[j] - 32.f*sl[j]) + s2*(dh[j] - 32.f*sh[j]));
    }
};

// y[row] = sum_k W[row][k] x[k]; W rows are nb super-blocks, row stride in bytes
template <typename T, int R>
static __global__ void __launch_bounds__(128) mv(const uint8_t * __restrict__ W, const float * __restrict__ x, float * __restrict__ y,
                                                int nrows, int nb, int64_t row_stride) {
    const int row0 = (blockIdx.x * blockDim.y + threadIdx.y) * R;
    if (row0 >= nrows) return;
    const int lane = threadIdx.x, s = lane >> 3, p = lane & 7;
    int lo, hi; T::xoff(p, lo, hi);
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; r++) acc[r] = 0.f;
    for (int i = s; i < nb; i += 4) {
        float xl[16], xh[16];
        const float4 * pl = (const float4 *) (x + (int64_t) i*QK + lo);
        const float4 * ph = (const float4 *) (x + (int64_t) i*QK + hi);
#pragma unroll
        for (int t = 0; t < 4; t++) {
            const float4 a = __ldg(pl + t), b = __ldg(ph + t);
            xl[4*t] = a.x; xl[4*t+1] = a.y; xl[4*t+2] = a.z; xl[4*t+3] = a.w;
            xh[4*t] = b.x; xh[4*t+1] = b.y; xh[4*t+2] = b.z; xh[4*t+3] = b.w;
        }
        float sl = 0.f, sh = 0.f;
#pragma unroll
        for (int k = 0; k < 16; k++) { sl += xl[k]; sh += xh[k]; }
#pragma unroll
        for (int r = 0; r < R; r++) {
            if (row0 + r < nrows) {
                acc[r] += T::dot(W + (int64_t) (row0 + r)*row_stride + (int64_t) i*T::bytes, p, xl, xh, sl, sh);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; r++) {
        float a = acc[r];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffff, a, o);
        if (lane == 0 && row0 + r < nrows) y[row0 + r] = a;
    }
}

// Y[j][row] = sum_k W[row][k] X[j][k] for N vectors (X: N rows of stride x_stride floats, Y: stride y_stride).
// Per vector, every lane performs exactly the operations of mv() in the same order, so each column is bit-identical
// to a single-vector product: a batch of N tokens gets the logits of N single-token steps (exact verification of
// draft tokens). The weights are decoded once for the N vectors; the activations of the N vectors are staged in shared
// memory (chunks of 4 super-blocks, the 4 lane groups of a warp) instead of registers, which would hold N x 32 of them.
constexpr int XSB = QK + 16;  // floats per staged super-block: +4 per 64 so that the 8 lanes of a group read distinct banks
static __device__ __forceinline__ int xpad(int k) { return k + 4*(k >> 6); }

// mv with the activation vector, which every row reads, staged once per block in shared memory: the lanes of mv read
// their 32 activations of a super-block scattered over ~16 cache lines per warp instruction, which costs ~1 ms of the
// ~7 ms of a token. The arithmetic and its order are those of mv: bit-identical.
template <typename T, int R>
static __global__ void __launch_bounds__(256) mv_xs(const uint8_t * __restrict__ W, const float * __restrict__ x, float * __restrict__ y,
                                                   int nrows, int nb, int64_t row_stride) {
    extern __shared__ float xs[];
    for (int k = (threadIdx.y*32 + threadIdx.x)*4; k < nb*QK; k += blockDim.x*blockDim.y*4) {
        *(float4 *) &xs[(k / QK)*XSB + xpad(k % QK)] = __ldg((const float4 *) (x + k));
    }
    __syncthreads();
    const int row0 = (blockIdx.x * blockDim.y + threadIdx.y) * R;
    if (row0 >= nrows) return;
    const int lane = threadIdx.x, s = lane >> 3, p = lane & 7;
    int lo, hi; T::xoff(p, lo, hi);
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; r++) acc[r] = 0.f;
    for (int i = s; i < nb; i += 4) {
        float xl[16], xh[16];
        const float4 * pl = (const float4 *) &xs[i*XSB + xpad(lo)];
        const float4 * ph = (const float4 *) &xs[i*XSB + xpad(hi)];
#pragma unroll
        for (int t = 0; t < 4; t++) {
            const float4 a = pl[t], b = ph[t];
            xl[4*t] = a.x; xl[4*t+1] = a.y; xl[4*t+2] = a.z; xl[4*t+3] = a.w;
            xh[4*t] = b.x; xh[4*t+1] = b.y; xh[4*t+2] = b.z; xh[4*t+3] = b.w;
        }
        float sl = 0.f, sh = 0.f;
#pragma unroll
        for (int k = 0; k < 16; k++) { sl += xl[k]; sh += xh[k]; }
#pragma unroll
        for (int r = 0; r < R; r++) {
            if (row0 + r < nrows) {
                acc[r] += T::dot(W + (int64_t) (row0 + r)*row_stride + (int64_t) i*T::bytes, p, xl, xh, sl, sh);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; r++) {
        float a = acc[r];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffff, a, o);
        if (lane == 0 && row0 + r < nrows) y[row0 + r] = a;
    }
}

template <int N> struct xs_access {
    const float * b; int lo, hi;  // b: super-block of this lane group in the chunk of vector 0
    __device__ __forceinline__ float l(int j, int i) const { return b[j*4*XSB + xpad(lo + (i & ~3)) + (i & 3)]; }
    __device__ __forceinline__ float h(int j, int i) const { return b[j*4*XSB + xpad(hi + (i & ~3)) + (i & 3)]; }
};

template <typename T, int R, int N, int WP>
static __global__ void __launch_bounds__(32*WP) mvn(const uint8_t * __restrict__ W, const float * __restrict__ x, float * __restrict__ y,
                                                    int nrows, int nb, int64_t row_stride, int64_t x_stride, int64_t y_stride) {
    __shared__ __align__(16) float xs[N][4*XSB];
    const int row0 = (blockIdx.x * WP + threadIdx.y) * R;
    const int lane = threadIdx.x, s = lane >> 3, p = lane & 7, tid = threadIdx.y*32 + lane;
    int lo, hi; T::xoff(p, lo, hi);
    float acc[R][N];
#pragma unroll
    for (int r = 0; r < R; r++) {
#pragma unroll
        for (int j = 0; j < N; j++) acc[r][j] = 0.f;
    }
    for (int i0 = 0; i0 < nb; i0 += 4) {  // every thread takes part in the staging, also with rows beyond nrows
        __syncthreads();
        const int nsb = min(4, nb - i0);
        for (int e = tid; e < N*nsb*64; e += 32*WP) {
            const int j = e / (nsb*64), f = e - j*nsb*64, sb = f >> 6, k = 4*(f & 63);
            *(float4 *) &xs[j][sb*XSB + xpad(k)] = __ldg((const float4 *) (x + j*x_stride + (int64_t) (i0 + sb)*QK + k));
        }
        __syncthreads();
        const int i = i0 + s;
        if (i >= nb || row0 >= nrows) continue;
        const xs_access<N> xa = { &xs[0][s*XSB], lo, hi };
        float sl[N], sh[N];
#pragma unroll
        for (int j = 0; j < N; j++) {  // the order of mv(): k = 0..15
            float a = 0.f, b = 0.f;
#pragma unroll
            for (int k = 0; k < 16; k++) { a += xa.l(j, k); b += xa.h(j, k); }
            sl[j] = a; sh[j] = b;
        }
#pragma unroll
        for (int r = 0; r < R; r++) {
            if (row0 + r < nrows) {
                float d[N];
                T::template dotn<N>(W + (int64_t) (row0 + r)*row_stride + (int64_t) i*T::bytes, p, xa, sl, sh, d);
#pragma unroll
                for (int j = 0; j < N; j++) acc[r][j] += d[j];
            }
        }
    }
    if (row0 >= nrows) return;
#pragma unroll
    for (int r = 0; r < R; r++) {
#pragma unroll
        for (int j = 0; j < N; j++) {
            float a = acc[r][j];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffff, a, o);
            if (lane == 0 && row0 + r < nrows) y[j*y_stride + row0 + r] = a;
        }
    }
}

constexpr int ROWS_PER_WARP = 4, WARPS_PER_BLOCK = 2;

// mv_xs: rows per warp and warps per block tuned on Qwen3.5-2B matrix shapes
constexpr int XS_ROWS_PER_WARP = 4, XS_WARPS_PER_BLOCK = 8;
constexpr size_t XS_MAX_BYTES = 48*1024;  // shared memory of a block without opt-in

// type_id: 0 = Q4_K, 1 = Q5_K, 2 = Q6_K. ncols must be a multiple of 256, x 16-byte aligned.
static inline void launch(int type_id, const void * W, const float * x, float * y, int nrows, int ncols,
                          int64_t row_stride, cudaStream_t stream) {
    const int nb = ncols / QK;
    const uint8_t * w = (const uint8_t *) W;
    const size_t xs_bytes = (size_t) nb*XSB*sizeof(float);
    if (xs_bytes <= XS_MAX_BYTES) {
        const dim3 block(32, XS_WARPS_PER_BLOCK), grid((nrows + XS_WARPS_PER_BLOCK*XS_ROWS_PER_WARP - 1) / (XS_WARPS_PER_BLOCK*XS_ROWS_PER_WARP));
        switch (type_id) {
            case 0: mv_xs<q4_K, XS_ROWS_PER_WARP><<<grid, block, xs_bytes, stream>>>(w, x, y, nrows, nb, row_stride); break;
            case 1: mv_xs<q5_K, XS_ROWS_PER_WARP><<<grid, block, xs_bytes, stream>>>(w, x, y, nrows, nb, row_stride); break;
            case 2: mv_xs<q6_K, XS_ROWS_PER_WARP><<<grid, block, xs_bytes, stream>>>(w, x, y, nrows, nb, row_stride); break;
        }
        return;
    }
    const dim3 block(32, WARPS_PER_BLOCK), grid((nrows + WARPS_PER_BLOCK*ROWS_PER_WARP - 1) / (WARPS_PER_BLOCK*ROWS_PER_WARP));
    switch (type_id) {
        case 0: mv<q4_K, ROWS_PER_WARP><<<grid, block, 0, stream>>>(w, x, y, nrows, nb, row_stride); break;
        case 1: mv<q5_K, ROWS_PER_WARP><<<grid, block, 0, stream>>>(w, x, y, nrows, nb, row_stride); break;
        case 2: mv<q6_K, ROWS_PER_WARP><<<grid, block, 0, stream>>>(w, x, y, nrows, nb, row_stride); break;
    }
}

// N vectors (2..MAX_N); same requirements as launch(), x_stride/y_stride in floats, x_stride a multiple of 4
constexpr int MAX_N = 4;

template <int R, int N, int WP>
static inline void launch_n_impl(int type_id, const uint8_t * w, const float * x, float * y, int nrows, int nb,
                                 int64_t row_stride, int64_t x_stride, int64_t y_stride, cudaStream_t stream) {
    const dim3 block(32, WP), grid((nrows + WP*R - 1) / (WP*R));
    switch (type_id) {
        case 0: mvn<q4_K, R, N, WP><<<grid, block, 0, stream>>>(w, x, y, nrows, nb, row_stride, x_stride, y_stride); break;
        case 1: mvn<q5_K, R, N, WP><<<grid, block, 0, stream>>>(w, x, y, nrows, nb, row_stride, x_stride, y_stride); break;
        case 2: mvn<q6_K, R, N, WP><<<grid, block, 0, stream>>>(w, x, y, nrows, nb, row_stride, x_stride, y_stride); break;
    }
}

static inline void launch_n(int type_id, int n, const void * W, const float * x, float * y, int nrows, int ncols,
                            int64_t row_stride, int64_t x_stride, int64_t y_stride, cudaStream_t stream) {
    const int nb = ncols / QK;
    const uint8_t * w = (const uint8_t *) W;
    // rows per warp and warps per block only change which rows a warp computes, not the arithmetic of a row; measured on
    // Qwen3.5-2B matrix shapes: 32 rows per block keep the staged activations shared
    switch (n) {
        case 2: launch_n_impl<8, 2, 4>(type_id, w, x, y, nrows, nb, row_stride, x_stride, y_stride, stream); break;
        case 3: launch_n_impl<8, 3, 4>(type_id, w, x, y, nrows, nb, row_stride, x_stride, y_stride, stream); break;
        case 4: launch_n_impl<1, 4, 32>(type_id, w, x, y, nrows, nb, row_stride, x_stride, y_stride, stream); break;
    }
}

}  // namespace mmv_nodp4a
