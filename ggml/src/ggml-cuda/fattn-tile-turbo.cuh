// TurboQuant KV loaders for the TILE kernel.
// Included only by the turbo TILE instance files (after fattn-tile.cuh).

// TurboQuant KV blocks for the P40 TILE path. The active TILE template uses float
// intermediates on pre-Turing GPUs. Precompute the scaled centroid table once per
// 128-value block instead of evaluating the centroid select and norm multiply per
// element; read each group of eight indices with one batched byte load.
static __constant__ float FATTN_TILE_TURBO3_CENTROIDS[8] = {
    -0.190207f, -0.118786f, -0.066822f, -0.021663f,
     0.021663f,  0.066822f,  0.118786f,  0.190207f
};

static __constant__ float FATTN_TILE_TURBO4_CENTROIDS[16] = {
    -0.241529f, -0.182877f, -0.143016f, -0.111036f,
    -0.083292f, -0.058050f, -0.034299f, -0.011349f,
     0.011349f,  0.034299f,  0.058050f,  0.083292f,
     0.111036f,  0.143016f,  0.182877f,  0.241529f
};

template <int warp_size, int nwarps, int I, int J, int stride_tile, bool oob_check, bool KV_indirection>
struct flash_attn_load_tile_turbo3_float {
    static constexpr int nthreads = warp_size*nwarps;
    static constexpr int tpr      = (I > 0 && nthreads % I == 0) ? nthreads/I : 0;
    static constexpr int vpt      = (tpr > 0 && J % tpr == 0) ? J/tpr : 0;
    static constexpr bool can_opt = tpr > 0 && vpt >= 8 && (vpt % 8 == 0);

    static __device__ __forceinline__ void load(
            const block_turbo3_0 * const __restrict__ KV, float * const __restrict__ tile_KV,
            const int D2, const int stride_KV, const int k_VKQ_0, const int i_sup,
            const int32_t * const __restrict__ indices, const int j_0 = 0) {
        GGML_UNUSED(D2);
        if constexpr (!can_opt) {
            flash_attn_load_tile_dequant<warp_size, nwarps, I, J, stride_tile, oob_check, KV_indirection,
                block_turbo3_0, float, 4, dequantize_V_turbo3<float, 4>>::load(
                    KV, tile_KV, D2, stride_KV, k_VKQ_0, i_sup, indices, j_0);
            return;
        } else if constexpr (tpr == 8) {
            const int tid  = threadIdx.y*warp_size + threadIdx.x;
            const int row  = tid >> 3;
            const int lane = tid & 7;
            float * const dst = tile_KV + row*stride_tile;

            if (oob_check && row >= i_sup) {
                for (int col = lane; col < J; col += 8) {
                    dst[col] = 0.0f;
                }
                return;
            }

            const int nb = (j_0 + J + QK_TURBO3 - 1) / QK_TURBO3;
            if (nb == 1 && (j_0 & 31) == 0) {
                int64_t i_KV = k_VKQ_0 + row;
                if constexpr (KV_indirection) {
                    if (indices) {
                        i_KV = max(indices[k_VKQ_0 + row], 0);
                    }
                }
                const block_turbo3_0 * const b = KV + i_KV*stride_KV;
                float scaled[8];
                const float norm = __half2float(b->norm);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    scaled[i] = FATTN_TILE_TURBO3_CENTROIDS[i]*norm;
                }
                const int phase = row & 3;
                for (int gb = j_0; gb + 32 <= j_0 + J; gb += 32) {
                    const int qbase = gb + lane*4;
                    const uint8_t qb = b->qs[qbase >> 2];
                    const uint8_t sg = b->signs[qbase >> 3];
                    const int sshift = (lane & 1)*4;
                    const int col = qbase - j_0;
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const int qr = (q + phase) & 3;
                        const int idx = ((qb >> (2*qr)) & 0x3) | (((sg >> (sshift + qr)) & 0x1) << 2);
                        dst[col + qr] = scaled[idx];
                    }
                }
            } else if (nb == 2 && J == QK_TURBO3*2 && j_0 == 0) {
                int64_t i_KV = k_VKQ_0 + row;
                if constexpr (KV_indirection) {
                    if (indices) {
                        i_KV = max(indices[k_VKQ_0 + row], 0);
                    }
                }
                const int blk  = lane >> 2;
                const int l4   = lane & 3;
                const int phase = (row + blk*4) & 7;
                const block_turbo3_0 * const b = KV + i_KV*stride_KV + blk;
                float scaled[8];
                const float norm = __half2float(b->norm);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    scaled[i] = FATTN_TILE_TURBO3_CENTROIDS[i]*norm;
                }
                for (int gb = 0; gb < QK_TURBO3; gb += 32) {
                    const int qbase = gb + l4*8;
                    uint16_t q16;
                    memcpy(&q16, b->qs + (qbase >> 2), sizeof(q16));
                    const uint8_t sg = b->signs[qbase >> 3];
                    const int col = blk*QK_TURBO3 + qbase;
#pragma unroll
                    for (int q = 0; q < 8; ++q) {
                        const int qr = (q + phase) & 7;
                        const int idx = ((q16 >> (2*qr)) & 0x3) | (((sg >> qr) & 0x1) << 2);
                        dst[col + qr] = scaled[idx];
                    }
                }
            } else {
                flash_attn_load_tile_dequant<warp_size, nwarps, I, J, stride_tile, oob_check, KV_indirection,
                    block_turbo3_0, float, 4, dequantize_V_turbo3<float, 4>>::load(
                        KV, tile_KV, D2, stride_KV, k_VKQ_0, i_sup, indices, j_0);
            }
            return;
        } else if constexpr (tpr == 16 && J == QK_TURBO3*2) {
            if (j_0 != 0) {
                flash_attn_load_tile_dequant<warp_size, nwarps, I, J, stride_tile, oob_check, KV_indirection,
                    block_turbo3_0, float, 4, dequantize_V_turbo3<float, 4>>::load(
                        KV, tile_KV, D2, stride_KV, k_VKQ_0, i_sup, indices, j_0);
                return;
            }
            const int tid  = threadIdx.y*warp_size + threadIdx.x;
            const int row  = tid >> 4;
            const int lane = tid & 15;
            float * const dst = tile_KV + row*stride_tile;
            if (oob_check && row >= i_sup) {
                for (int col = lane; col < J; col += 16) {
                    dst[col] = 0.0f;
                }
                return;
            }
            int64_t i_KV = k_VKQ_0 + row;
            if constexpr (KV_indirection) {
                if (indices) {
                    i_KV = max(indices[k_VKQ_0 + row], 0);
                }
            }
            const int blk = lane >> 3;
            const int l8  = lane & 7;
            const int phase = ((row & 1)*2 + blk) & 3;
            const block_turbo3_0 * const b = KV + i_KV*stride_KV + blk;
            float scaled[8];
            const float norm = __half2float(b->norm);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                scaled[i] = FATTN_TILE_TURBO3_CENTROIDS[i]*norm;
            }
            for (int gb = 0; gb < QK_TURBO3; gb += 32) {
                const int qbase = gb + l8*4;
                const uint8_t qb = b->qs[qbase >> 2];
                const uint8_t sg = b->signs[qbase >> 3];
                const int sshift = qbase & 7;
                const int col = blk*QK_TURBO3 + qbase;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int qr = (q + phase) & 3;
                    const int idx = ((qb >> (2*qr)) & 0x3) | (((sg >> (sshift + qr)) & 0x1) << 2);
                    dst[col + qr] = scaled[idx];
                }
            }
            return;

        } else {
            const int tid  = threadIdx.y*warp_size + threadIdx.x;
            const int row  = tid/tpr;
            const int lane = tid - row*tpr;
            const int v0   = lane*vpt;
            float * const dst = tile_KV + row*stride_tile;

            if (oob_check && row >= i_sup) {
#pragma unroll
                for (int v = 0; v < vpt; ++v) {
                    dst[v0 + v] = 0.0f;
                }
                return;
            }

            int64_t i_KV = k_VKQ_0 + row;
            if constexpr (KV_indirection) {
                if (indices) {
                    i_KV = max(indices[k_VKQ_0 + row], 0);
                }
            }
            const block_turbo3_0 * const row_base = KV + i_KV*stride_KV;

            int v = 0;
            while (v < vpt) {
                const int abs_e = j_0 + v0 + v;
                const int blk   = abs_e / QK_TURBO3;
                const int off   = abs_e % QK_TURBO3;
                const int left  = QK_TURBO3 - off;
                const int len   = vpt - v < left ? vpt - v : left;
                const block_turbo3_0 * const b = row_base + blk;

                float scaled[8];
                const float norm = __half2float(b->norm);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    scaled[i] = FATTN_TILE_TURBO3_CENTROIDS[i]*norm;
                }

                if ((off & 7) == 0 && (len & 7) == 0) {
                    for (int g = 0; g < len; g += 8) {
                        uint16_t q16;
                        memcpy(&q16, b->qs + (off + g)/4, sizeof(q16));
                        const uint8_t sg = b->signs[(off + g)/8];
#pragma unroll
                        for (int l = 0; l < 8; ++l) {
                            const int idx = ((q16 >> (2*l)) & 0x3) | (((sg >> l) & 0x1) << 2);
                            dst[v0 + v + g + l] = scaled[idx];
                        }
                    }
                } else {
                    for (int l = 0; l < len; ++l) {
                        const int j    = off + l;
                        const int low2 = (b->qs[j/4] >> ((j%4)*2)) & 0x3;
                        const int hi1  = (b->signs[j/8] >> (j%8)) & 0x1;
                        dst[v0 + v + l] = scaled[low2 | (hi1 << 2)];
                    }
                }
                v += len;
            }
        }
    }
};

template <int warp_size, int nwarps, int I, int J, int stride_tile, bool oob_check, bool KV_indirection>
struct flash_attn_load_tile_turbo4_float {
    static constexpr int nthreads = warp_size*nwarps;
    static constexpr int tpr      = (I > 0 && nthreads % I == 0) ? nthreads/I : 0;
    static constexpr int vpt      = (tpr > 0 && J % tpr == 0) ? J/tpr : 0;
    static constexpr bool can_opt = tpr > 0 && vpt >= 8 && (vpt % 8 == 0);

    static __device__ __forceinline__ void load(
            const block_turbo4_0 * const __restrict__ KV, float * const __restrict__ tile_KV,
            const int D2, const int stride_KV, const int k_VKQ_0, const int i_sup,
            const int32_t * const __restrict__ indices, const int j_0 = 0) {
        GGML_UNUSED(D2);
        if constexpr (!can_opt) {
            flash_attn_load_tile_dequant<warp_size, nwarps, I, J, stride_tile, oob_check, KV_indirection,
                block_turbo4_0, float, 4, dequantize_V_turbo4<float, 4>>::load(
                    KV, tile_KV, D2, stride_KV, k_VKQ_0, i_sup, indices, j_0);
            return;
        } else if constexpr (tpr == 8) {
            const int tid  = threadIdx.y*warp_size + threadIdx.x;
            const int row  = tid >> 3;
            const int lane = tid & 7;
            float * const dst = tile_KV + row*stride_tile;

            if (oob_check && row >= i_sup) {
                for (int col = lane; col < J; col += 8) {
                    dst[col] = 0.0f;
                }
                return;
            }

            const int nb = (j_0 + J + QK_TURBO4 - 1) / QK_TURBO4;
            if (nb == 1 && (j_0 & 31) == 0) {
                int64_t i_KV = k_VKQ_0 + row;
                if constexpr (KV_indirection) {
                    if (indices) {
                        i_KV = max(indices[k_VKQ_0 + row], 0);
                    }
                }
                const block_turbo4_0 * const b = KV + i_KV*stride_KV;
                float scaled[8];
                const float norm = __half2float(b->norm);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    scaled[i] = FATTN_TILE_TURBO4_CENTROIDS[i]*norm;
                }
                const int phase = row & 3;
                for (int gb = j_0; gb + 32 <= j_0 + J; gb += 32) {
                    const int qbase = gb + lane*4;
                    uint16_t w16;
                    memcpy(&w16, b->qs + (qbase >> 1), sizeof(w16));
                    const int col = qbase - j_0;
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const int qr = (q + phase) & 3;
                        const int idx = (w16 >> (4*qr)) & 0xF;
                        const float cv = scaled[idx < 8 ? idx : 15 - idx];
                        dst[col + qr] = (idx & 8) ? -cv : cv;
                    }
                }
            } else if (nb == 2 && J == QK_TURBO4*2 && j_0 == 0) {
                int64_t i_KV = k_VKQ_0 + row;
                if constexpr (KV_indirection) {
                    if (indices) {
                        i_KV = max(indices[k_VKQ_0 + row], 0);
                    }
                }
                const int blk  = lane >> 2;
                const int l4   = lane & 3;
                const int phase = (row + blk*4) & 7;
                const block_turbo4_0 * const b = KV + i_KV*stride_KV + blk;
                float scaled[8];
                const float norm = __half2float(b->norm);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    scaled[i] = FATTN_TILE_TURBO4_CENTROIDS[i]*norm;
                }
                for (int gb = 0; gb < QK_TURBO4; gb += 32) {
                    const int qbase = gb + l4*8;
                    uint16_t w0, w1;
                    const uint8_t * const qp = b->qs + (qbase >> 1);
                    memcpy(&w0, qp,     sizeof(w0));
                    memcpy(&w1, qp + 2, sizeof(w1));
                    const uint32_t q32 = uint32_t(w0) | (uint32_t(w1) << 16);
                    const int col = blk*QK_TURBO4 + qbase;
#pragma unroll
                    for (int q = 0; q < 8; ++q) {
                        const int qr = (q + phase) & 7;
                        const int idx = (q32 >> (4*qr)) & 0xF;
                        const float cv = scaled[idx < 8 ? idx : 15 - idx];
                        dst[col + qr] = (idx & 8) ? -cv : cv;
                    }
                }
            } else {
                flash_attn_load_tile_dequant<warp_size, nwarps, I, J, stride_tile, oob_check, KV_indirection,
                    block_turbo4_0, float, 4, dequantize_V_turbo4<float, 4>>::load(
                        KV, tile_KV, D2, stride_KV, k_VKQ_0, i_sup, indices, j_0);
            }
            return;
        } else if constexpr (tpr == 16 && J == QK_TURBO4*2) {
            if (j_0 != 0) {
                flash_attn_load_tile_dequant<warp_size, nwarps, I, J, stride_tile, oob_check, KV_indirection,
                    block_turbo4_0, float, 4, dequantize_V_turbo4<float, 4>>::load(
                        KV, tile_KV, D2, stride_KV, k_VKQ_0, i_sup, indices, j_0);
                return;
            }
            const int tid  = threadIdx.y*warp_size + threadIdx.x;
            const int row  = tid >> 4;
            const int lane = tid & 15;
            float * const dst = tile_KV + row*stride_tile;
            if (oob_check && row >= i_sup) {
                for (int col = lane; col < J; col += 16) {
                    dst[col] = 0.0f;
                }
                return;
            }
            int64_t i_KV = k_VKQ_0 + row;
            if constexpr (KV_indirection) {
                if (indices) {
                    i_KV = max(indices[k_VKQ_0 + row], 0);
                }
            }
            const int blk = lane >> 3;
            const int l8  = lane & 7;
            const int phase = ((row & 1)*2 + blk) & 3;
            const block_turbo4_0 * const b = KV + i_KV*stride_KV + blk;
            float scaled[8];
            const float norm = __half2float(b->norm);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                scaled[i] = FATTN_TILE_TURBO4_CENTROIDS[i]*norm;
            }
            for (int gb = 0; gb < QK_TURBO4; gb += 32) {
                const int qbase = gb + l8*4;
                uint16_t w16;
                memcpy(&w16, b->qs + (qbase >> 1), sizeof(w16));
                const int col = blk*QK_TURBO4 + qbase;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int qr = (q + phase) & 3;
                    const int idx = (w16 >> (4*qr)) & 0xF;
                    const float cv = scaled[idx < 8 ? idx : 15 - idx];
                    dst[col + qr] = (idx & 8) ? -cv : cv;
                }
            }
            return;

        } else {
            const int tid  = threadIdx.y*warp_size + threadIdx.x;
            const int row  = tid/tpr;
            const int lane = tid - row*tpr;
            const int v0   = lane*vpt;
            float * const dst = tile_KV + row*stride_tile;

            if (oob_check && row >= i_sup) {
#pragma unroll
                for (int v = 0; v < vpt; ++v) {
                    dst[v0 + v] = 0.0f;
                }
                return;
            }

            int64_t i_KV = k_VKQ_0 + row;
            if constexpr (KV_indirection) {
                if (indices) {
                    i_KV = max(indices[k_VKQ_0 + row], 0);
                }
            }
            const block_turbo4_0 * const row_base = KV + i_KV*stride_KV;

            int v = 0;
            while (v < vpt) {
                const int abs_e = j_0 + v0 + v;
                const int blk   = abs_e / QK_TURBO4;
                const int off   = abs_e % QK_TURBO4;
                const int left  = QK_TURBO4 - off;
                const int len   = vpt - v < left ? vpt - v : left;
                const block_turbo4_0 * const b = row_base + blk;

                float scaled[8];
                const float norm = __half2float(b->norm);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    scaled[i] = FATTN_TILE_TURBO4_CENTROIDS[i]*norm;
                }

                if ((off & 7) == 0 && (len & 7) == 0) {
                    for (int g = 0; g < len; g += 8) {
                        uint16_t w0, w1;
                        const uint8_t * const qp = b->qs + (off + g)/2;
                        memcpy(&w0, qp,     sizeof(w0));
                        memcpy(&w1, qp + 2, sizeof(w1));
                        const uint32_t q = uint32_t(w0) | (uint32_t(w1) << 16);
#pragma unroll
                        for (int l = 0; l < 8; ++l) {
                            const int idx = (q >> (4*l)) & 0xF;
                            const float cv = scaled[idx < 8 ? idx : 15 - idx];
                            dst[v0 + v + g + l] = (idx & 8) ? -cv : cv;
                        }
                    }
                } else {
                    for (int l = 0; l < len; ++l) {
                        const int j   = off + l;
                        const int idx = (b->qs[j/2] >> ((j%2)*4)) & 0xF;
                        const float cv = scaled[idx < 8 ? idx : 15 - idx];
                        dst[v0 + v + l] = (idx & 8) ? -cv : cv;
                    }
                }
                v += len;
            }
        }
    }
};

template <int warp_size, int nwarps, int I, int J, int stride_tile, bool oob_check, bool KV_indirection>
struct flash_attn_load_tile_impl<warp_size, nwarps, I, J, stride_tile, false, oob_check, false, KV_indirection, false, block_turbo3_0, float> :
    flash_attn_load_tile_turbo3_float<warp_size, nwarps, I, J, stride_tile, oob_check, KV_indirection> {};

template <int warp_size, int nwarps, int I, int J, int stride_tile, bool oob_check, bool KV_indirection>
struct flash_attn_load_tile_impl<warp_size, nwarps, I, J, stride_tile, false, oob_check, false, KV_indirection, false, block_turbo4_0, float> :
    flash_attn_load_tile_turbo4_float<warp_size, nwarps, I, J, stride_tile, oob_check, KV_indirection> {};
