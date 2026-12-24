// SPDX-License-Identifier: MIT
// Copyright (c) 2026 sacroferno
// Ported from ggml/src/ggml-cuda/mm-nodp4a.cuh in sacroferno/llama-cpp-nodp4a-opt (commit f2e75bf).
#pragma once
// Matrix-matrix product of k-quant weights and N fp32 columns (N of the order of 10-200: a batch of parallel
// sequences or a short prompt) for NVIDIA GPUs without __dp4a (compute capability < 6.1, e.g. Maxwell).
//
// Principle: without dp4a the quantized MMQ path is not available and the generic path dequantizes the whole weight
// matrix to fp32 in global memory before cuBLAS; for small N that write/read dominates (~70 ms per step for a 2B
// model on a GTX 970). Here a tile of weights is dequantized once into shared memory and multiplied with all N
// columns from shared memory by fp32 FMA (register blocking), so the weights are read once per column tile and are
// never written back:
//   - block tile BM rows x BN columns (BN = 16, 32 or 64 by the batch width), K step = one 32-weight sub-block of
//     the 256-weight super-block, two shared-memory stages (the loads of step i+1 overlap the products of step i);
//   - every thread accumulates 8 x 4 outputs in registers (32 FMA per 3 shared-memory loads);
//   - when the tiles alone do not fill the GPU (e.g. 2048-row matrices), K is split over blocks and the partial
//     sums are added by a second kernel in a fixed order (deterministic);
//   - the weights are dequantized exactly as dequantize_block_q4_K/q5_K do (d*sc*q - dmin*m in fp32), only the
//     order of the K summation differs from cuBLAS.
// Self-contained (byte offsets of the ggml block layouts), so the same code can be tested outside ggml.

#include <cstdint>
#include <cuda_fp16.h>

namespace mm_nodp4a {

constexpr int QK = 256;  // super-block
#ifndef MM_NODP4A_BK
#define MM_NODP4A_BK 16
#endif
constexpr int BK = MM_NODP4A_BK;  // K step (weights): 16 or 32, see korder
constexpr int NT = 128;  // threads per block
constexpr int TM = 8, TN = 4;  // outputs per thread
constexpr int MAX_N = 256;  // the ggml dispatch uses cuBLAS above (to be tuned by measurement)

// Q4_K / Q5_K scale and min of sub-block s (0..7) from the three 32-bit words of scales[12]
static __device__ __forceinline__ void k4_scale_min(int s, uint32_t u0, uint32_t u1, uint32_t u2, float & sc, float & m) {
    const int c = s >> 1;
    const uint32_t d  = c < 2 ? (u0 & 0x3F3F3F3Fu) : ((u2 & 0x0F0F0F0Fu) | ((u0 >> 2) & 0x30303030u));
    const uint32_t mm = c < 2 ? (u1 & 0x3F3F3F3Fu) : (((u2 >> 4) & 0x0F0F0F0Fu) | ((u1 >> 2) & 0x30303030u));
    const int b = 16*(c & 1) + 8*(s & 1);
    sc = (float) ((d >> b) & 0xFF);
    m  = (float) ((mm >> b) & 0xFF);
}

// K order. A super-block of 256 weights holds sub-blocks s = 0..7 of 32 weights; sub-blocks 2j and 2j+1 share the
// same 32 quant bytes (low and high nibbles; for Q5_K also the same qh bytes, bits 2j and 2j+1). A K step of BK
// weights therefore takes BK/2 bytes at positions v..v+BK/2-1 of pair j and uses both nibbles: step position kk < BK/2
// is weight 64j + v + kk (sub-block 2j), kk >= BK/2 is weight 64j + 32 + v + kk - BK/2 (sub-block 2j+1). Every quant
// byte is read once; X is read in the same order. Only the order of the K summation differs from a plain loop.
template <int BKT> struct korder {
    static constexpr int H = BKT/2;          // bytes per step and row
    static constexpr int SPP = 32/H;         // steps per pair of sub-blocks
    static constexpr int SPB = QK/BKT;       // steps per super-block
    int sb, j, v;                            // super-block, pair, byte position of step t
    __device__ __forceinline__ korder(int t) : sb(t / SPB), j((t % SPB) / SPP), v(((t % SPB) % SPP)*H) {}
    __device__ __forceinline__ int k(int kk) const { return sb*QK + 64*j + v + (kk < H ? kk : 32 + kk - H); }
};

// Raw bytes of WV weights of one row for one K step (WV/2 quant bytes, both nibbles), loaded one K step ahead
// (registers); the super-block header is loaded only when the step enters a new super-block.
template <int WV> struct rawq {
    uint4    hd;            // d, dmin (half2), scales[12]
    uint32_t q[WV/8];       // quant bytes
    uint32_t qh[WV/8];      // Q5_K high-bit bytes (unused for Q4_K)
};

template <int NB> static __device__ __forceinline__ void load_bytes(const uint8_t * p, uint32_t (&w)[(NB + 3)/4]) {
    if constexpr (NB == 4) {
        w[0] = __ldg((const uint32_t *) p);
    } else if constexpr (NB == 8) {
        const uint2 v = __ldg((const uint2 *) p);
        w[0] = v.x; w[1] = v.y;
    } else {
        static_assert(NB % 16 == 0, "quant byte load");
#pragma unroll
        for (int i = 0; i < NB/16; i++) {
            const uint4 v = __ldg((const uint4 *) p + i);
            w[4*i] = v.x; w[4*i + 1] = v.y; w[4*i + 2] = v.z; w[4*i + 3] = v.w;
        }
    }
}

// scale and min of sub-blocks 2j and 2j+1
template <int WV> static __device__ __forceinline__ void pair_scales(const rawq<WV> & r, int j, float & d1, float & m1, float & d2, float & m2) {
    float sc, m;
    const float2 dm = __half22float2(*(const __half2 *) &r.hd.x);
    k4_scale_min(2*j,     r.hd.y, r.hd.z, r.hd.w, sc, m); d1 = dm.x*sc; m1 = dm.y*m;
    k4_scale_min(2*j + 1, r.hd.y, r.hd.z, r.hd.w, sc, m); d2 = dm.x*sc; m2 = dm.y*m;
}

struct q4_K {
    static constexpr int bytes = 144;  // d, dmin, scales[12], qs[128]
    // b: first byte (position in the pair), hdr: also load the super-block header
    template <int WV> static __device__ __forceinline__ void load(const uint8_t * blk, int j, int b, bool hdr, rawq<WV> & r) {
        if (hdr) {
            r.hd = __ldg((const uint4 *) blk);
        }
        load_bytes<WV/2>(blk + 16 + 32*j + b, r.q);
    }
    // w[i], i < WV/2: low nibble of byte i (sub-block 2j); w[WV/2 + i]: high nibble (sub-block 2j+1)
    template <int WV> static __device__ __forceinline__ void dequant(const rawq<WV> & r, int j, float (&w)[WV]) {
        float d1, m1, d2, m2; pair_scales(r, j, d1, m1, d2, m2);
#pragma unroll
        for (int i = 0; i < WV/2; i++) {
            const uint32_t q = r.q[i/4] >> (8*(i%4));
            w[i]        = d1*(float) (q & 0xF) - m1;
            w[WV/2 + i] = d2*(float) ((q >> 4) & 0xF) - m2;
        }
    }
};

struct q5_K {
    static constexpr int bytes = 176;  // d, dmin, scales[12], qh[32], qs[128]
    template <int WV> static __device__ __forceinline__ void load(const uint8_t * blk, int j, int b, bool hdr, rawq<WV> & r) {
        if (hdr) {
            r.hd = __ldg((const uint4 *) blk);
        }
        load_bytes<WV/2>(blk + 16 + b, r.qh);
        load_bytes<WV/2>(blk + 48 + 32*j + b, r.q);
    }
    template <int WV> static __device__ __forceinline__ void dequant(const rawq<WV> & r, int j, float (&w)[WV]) {
        float d1, m1, d2, m2; pair_scales(r, j, d1, m1, d2, m2);
#pragma unroll
        for (int i = 0; i < WV/2; i++) {
            const uint32_t q = r.q[i/4] >> (8*(i%4)), h = r.qh[i/4] >> (8*(i%4) + 2*j);
            w[i]        = d1*(float) ((q & 0xF) | ((h & 1) << 4)) - m1;
            w[WV/2 + i] = d2*(float) (((q >> 4) & 0xF) | ((h & 2) << 3)) - m2;
        }
    }
};

template <int BN> struct tile {
    static constexpr int NTB = BN == 16 ? 64 : NT;  // threads per block
    static constexpr int TX = BN/TN;            // threads along the columns
    static constexpr int TY = NTB/TX;           // threads along the rows
    static constexpr int BM = TY*TM;            // 128, 128, 64 rows for BN 16, 32, 64
    static constexpr int VPT = BM*BK/NTB;       // weights loaded per thread per K step
    static constexpr int WV = VPT >= BK ? BK : VPT;     // per row part (at most one K step)
    static constexpr int RPT = VPT >= BK ? VPT/BK : 1;  // rows per thread
    static constexpr int XE = BK*BN/NTB;        // X floats per thread per K step
};

// D[n][m] = sum_k W[m][k] X[n][k] over the K steps of blockIdx.z; W: M rows of K/256 super-blocks (row stride ldw
// bytes), X: N columns of K floats (column stride ldx floats). gridDim.z == 1: result to D (column stride ldd);
// otherwise partial sums to P[z][n][m] (dense), added by reduce().
template <typename T, int BN>
static __global__ void __launch_bounds__(tile<BN>::NTB) mm(const uint8_t * __restrict__ W, const float * __restrict__ X, float * __restrict__ D,
                                               float * __restrict__ P, const int M, const int N, const int K, const int ksteps,
                                               const int64_t ldw, const int64_t ldx, const int64_t ldd) {
    using G = tile<BN>;
    using O = korder<BK>;
    constexpr int BM = G::BM, WV = G::WV, RPT = G::RPT, XE = G::XE;
    constexpr int PW = 4, PX = 4;  // padding of the shared tiles (floats)
    static_assert(WV % 8 == 0 && (WV/2 == 4 || WV/2 == 8 || WV/2 % 16 == 0), "W tile load");
    static_assert(XE % 4 == 0 && O::H % XE == 0, "X tile load");

    __shared__ __align__(16) float Ws[2][BK][BM + PW];
    __shared__ __align__(16) float Xs[2][BK][BN + PX];

    const int tid = threadIdx.x;
    const int tx = tid % G::TX, ty = tid / G::TX;
    const int m0 = blockIdx.x*BM, n0 = blockIdx.y*BN;
    const int tb = blockIdx.z*ksteps, te = min(K/BK, tb + ksteps);

    // W rows of this thread: consecutive threads take consecutive rows (conflict-free stores); weights kk = wv0/2 ..
    // wv0/2 + WV/2 - 1 and the same + BK/2 of the step
    int wrow[RPT];
    const uint8_t * Wrow[RPT];
#pragma unroll
    for (int i = 0; i < RPT; i++) {
        wrow[i] = WV == BK ? tid + i*G::NTB : tid % BM;
        Wrow[i] = W + (int64_t) min(m0 + wrow[i], M - 1)*ldw;  // rows beyond M load a valid row, are not stored
    }
    const int wb = WV == BK ? 0 : (tid / BM)*(WV/2);

    // X: consecutive threads take consecutive columns (conflict-free stores)
    const int xn = tid % BN, xk = (tid / BN)*XE;
    const bool xvalid = n0 + xn < N;
    const float * Xcol = X + (int64_t) min(n0 + xn, N - 1)*ldx;

    rawq<WV> rw[RPT];
    float4 rx[XE/4];
    auto load = [&](int t, bool first) {
        const O o(t);
        const bool hdr = first || (t % O::SPB) == 0;
#pragma unroll
        for (int i = 0; i < RPT; i++) {
            T::template load<WV>(Wrow[i] + (int64_t) o.sb*T::bytes, o.j, o.v + wb, hdr, rw[i]);
        }
        const int k = o.k(xk);
#pragma unroll
        for (int i = 0; i < XE/4; i++) {
            rx[i] = xvalid ? __ldg((const float4 *) (Xcol + k + 4*i)) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
    };
    auto store = [&](int t, int st) {
        const O o(t);
#pragma unroll
        for (int r = 0; r < RPT; r++) {
            float w[WV];
            T::template dequant<WV>(rw[r], o.j, w);
#pragma unroll
            for (int i = 0; i < WV/2; i++) {
                Ws[st][wb + i][wrow[r]]          = w[i];
                Ws[st][O::H + wb + i][wrow[r]]   = w[WV/2 + i];
            }
        }
#pragma unroll
        for (int i = 0; i < XE/4; i++) {
            Xs[st][xk + 4*i + 0][xn] = rx[i].x; Xs[st][xk + 4*i + 1][xn] = rx[i].y;
            Xs[st][xk + 4*i + 2][xn] = rx[i].z; Xs[st][xk + 4*i + 3][xn] = rx[i].w;
        }
    };

    float acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; i++) {
#pragma unroll
        for (int j = 0; j < TN; j++) {
            acc[i][j] = 0.0f;
        }
    }

    if (tb < te) {
        load(tb, true);
    }
    int st = 0;
    for (int t = tb; t < te; t++, st ^= 1) {
        store(t, st);
        __syncthreads();  // stage st complete; stage st^1 was last read before this barrier
        if (t + 1 < te) {
            load(t + 1, false);
        }
#pragma unroll 8
        for (int k = 0; k < BK; k++) {
            float a[TM], b[TN];
#pragma unroll
            for (int i = 0; i < TM; i += 4) {
                const float4 v = *(const float4 *) &Ws[st][k][ty*TM + i];
                a[i] = v.x; a[i + 1] = v.y; a[i + 2] = v.z; a[i + 3] = v.w;
            }
            {
                const float4 v = *(const float4 *) &Xs[st][k][tx*TN];
                b[0] = v.x; b[1] = v.y; b[2] = v.z; b[3] = v.w;
            }
#pragma unroll
            for (int i = 0; i < TM; i++) {
#pragma unroll
                for (int j = 0; j < TN; j++) {
                    acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
                }
            }
        }
    }

    float * out = gridDim.z == 1 ? D : P + (int64_t) blockIdx.z*N*M;
    const int64_t ld = gridDim.z == 1 ? ldd : M;
#pragma unroll
    for (int j = 0; j < TN; j++) {
        const int n = n0 + tx*TN + j;
        if (n >= N) {
            continue;
        }
#pragma unroll
        for (int i = 0; i < TM; i++) {
            const int m = m0 + ty*TM + i;
            if (m < M) {
                out[(int64_t) n*ld + m] = acc[i][j];
            }
        }
    }
}

// D[n][m] = sum over z = 0..S-1 (in this order) of P[z][n][m]
static __global__ void reduce(const float * __restrict__ P, float * __restrict__ D, const int M, const int N, const int S,
                              const int64_t ldd) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= (int64_t) M*N) {
        return;
    }
    const int64_t n = i / M, m = i - n*M;
    float s = 0.0f;
    for (int z = 0; z < S; z++) {
        s += P[(int64_t) z*M*N + i];
    }
    D[n*ldd + m] = s;
}

static int pick_bn(int N) { return N <= 16 ? 16 : N <= 32 ? 32 : 64; }

// number of K splits so that at least ~4 blocks per SM are available; 1 if the tiles alone suffice
static int splits(int M, int N, int K, int nsm) {
    const int bn = pick_bn(N), bm = bn == 64 ? 64 : 128;
    const int64_t tiles = (int64_t) ((M + bm - 1) / bm) * ((N + bn - 1) / bn);
    const int64_t want = 4*(int64_t) nsm;
    const int ksteps = K / BK;
    int s = (int) ((want + tiles - 1) / tiles);
    s = s < 1 ? 1 : s;
    s = s > ksteps/4 ? (ksteps/4 > 0 ? ksteps/4 : 1) : s;  // at least 4 K steps per split
    return s;
}

template <typename T, int BN>
static void launch_bn(const uint8_t * W, const float * X, float * D, float * P, int M, int N, int K, int S,
                      int64_t ldw, int64_t ldx, int64_t ldd, cudaStream_t stream) {
    constexpr int BM = tile<BN>::BM;
    const int ksteps_total = K / BK;
    const int ksteps = (ksteps_total + S - 1) / S;
    const int S_eff = (ksteps_total + ksteps - 1) / ksteps;
    const dim3 grid((M + BM - 1) / BM, (N + BN - 1) / BN, S_eff);
    mm<T, BN><<<grid, tile<BN>::NTB, 0, stream>>>(W, X, D, P, M, N, K, ksteps, ldw, ldx, ldd);
    if (S_eff > 1) {
        const int64_t n = (int64_t) M*N;
        reduce<<<(unsigned) ((n + 255) / 256), 256, 0, stream>>>(P, D, M, N, S_eff, ldd);
    }
}

// type_id: 0 = Q4_K, 1 = Q5_K. P: scratch of splits(M, N, K, nsm)*M*N floats (unused if that is 1).
static void launch(int type_id, const void * W, const float * X, float * D, float * P, int M, int N, int K,
                   int64_t ldw, int64_t ldx, int64_t ldd, int nsm, cudaStream_t stream) {
    const uint8_t * w = (const uint8_t *) W;
    const int S = splits(M, N, K, nsm);
    const int bn = pick_bn(N);
    if (type_id == 0) {
        if (bn == 16)      { launch_bn<q4_K, 16>(w, X, D, P, M, N, K, S, ldw, ldx, ldd, stream); }
        else if (bn == 32) { launch_bn<q4_K, 32>(w, X, D, P, M, N, K, S, ldw, ldx, ldd, stream); }
        else               { launch_bn<q4_K, 64>(w, X, D, P, M, N, K, S, ldw, ldx, ldd, stream); }
    } else {
        if (bn == 16)      { launch_bn<q5_K, 16>(w, X, D, P, M, N, K, S, ldw, ldx, ldd, stream); }
        else if (bn == 32) { launch_bn<q5_K, 32>(w, X, D, P, M, N, K, S, ldw, ldx, ldd, stream); }
        else               { launch_bn<q5_K, 64>(w, X, D, P, M, N, K, S, ldw, ldx, ldd, stream); }
    }
}

} // namespace mm_nodp4a
