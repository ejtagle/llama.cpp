# P40-optimized patch stack (branch `p40-optimized`)

This branch is upstream `ggml-org/llama.cpp` master `5c9cd370` (merged
2026-12-23, fast-forward of the earlier `edd2b708` base) with the Pascal
sm_61 optimization stack from the P40 llama.cpp optimization report applied
via cherry-pick, plus the sm_61 kernel stack from
s1mply-parad0x1cal/llama-cpp-sm61-optimizations (v3, `e5e44bf`, ported from
upstream `ee46715`). All original commit authors are preserved.

## What is included (in application order)

| # | Commit | What it does | Expected effect on P40 |
|---|--------|--------------|------------------------|
| 1 | `13866a11` (#27721) | Enable CUDA graphs on Pascal (sm_61) | +25-40% MoE decode, +6-9% dense decode |
| 2 | `f90fc863` (#34930) | DP4A BFP MUL_MAT + FlashAttention for Pascal | ~2x prefill on f16/bf16 layers and FA workloads; decode-neutral |
| 3 | `a633ac1d` (#26487) | `GGML_CUDA_BLOCKING_SYNC` env var (reduce CPU busy-wait) | server duty cycle / latency, not raw t/s |
| 4 | `85f3fb27` (#35227) | Coalesce Q4_K/Q5_K 16-byte header load into uint4 on sm_61 | +2-3% Q4_K decode |
| 5 | `c22839c6` (#35228) | rows_per_block=4 for Q4_K ncols_dst=1 Pascal DP4A | +3-4% Q4_K decode |
| 6-10 | `a52d94cc`..`1f08efc5` (#35431, 5 commits) | mma data layout for DP4A MMQ, quantize-unpack.cuh refactor | +6-13% Q4_K prefill, ~+1% IQ3_S |
| 11 | `ed0b5073` (#35467) | Fuse RMS_NORM -> MUL -> ADD -> RMS_NORM -> MUL | +1.6% tg128 (Muse norm chain) |
| 12-13 | `7a7a4053`, `250b525c` (#35189, 2 functional commits) | `--moe-cache-fit` paired draft context measurement | only with `--moe-cache-fit` |
| 14-16 | `c029bf82`..`f219e6d5` (#35316, 3 commits) | SoloSpec speculative decoding (`--spec-type solospec`) | up to ~1.6-1.7x decode (draft-acceptance dependent) |
| 17 | pascallama port | Add J=96 row to every Pascal DP4A MMQ (type,fallback) group + re-enable 6 `#pragma unroll` | EXPERIMENTAL: fork measured wins on P40+P6000 duo; A/B locally |
| 18 | `1e0acd223` (sm61opt #1) | Native dp4a GQA FlashAttention (B=1..8, D=128/256, Q8_0/Q4_0/Q4_1 KV) + sparse QSA mask compaction extended to ncols1 {1,2,4,8} | +11-13% pp/tg at d=16K; +38% on B=2 verification batches (speculative decoding); 4.19-22.7x on sparse QSA |
| 19 | `eaa123083` (sm61opt #2) | lop3.b32 unpackers (lop3-sm61.cuh), dense ncols=1 MUL_MAT fusion gate for sm_61 (MUL_MAT_ID stays unfused), dp4a mul_mat_q_few for few-column MMVQ | +4.9% tg128 Q4_K; removes MoE MMVQ fusion spills |
| 20 | `d7246e040` (sm61opt #3) | lop3 unpackers + by-1 register prefetch in MMQ load tiles (Q3_K scales, IQ3_S grid, IQ2_XS signs) | preserves MMVQ register counts; part of the +12% pp=1 gain |
| 21 | Maxwell MMVQ port (this branch) | `MMVQ_PARAMETERS_MAXWELL`: 1 warp / 4 rows per block for single-token MMVQ on `cc < 600`, NVFP4 kept on generic | **zero effect on P40** (gated `< PASCAL` both compile-time and runtime); Maxwell single-token MMVQ measured 13-29% faster per format on a Quadro M4000 |

The pascallama port is additive rather than a blanket flatten (the modern CASE
matcher is an exact key on J and the host loop probes J=8..128): upstream's
conservative ladder stays, and the tile minimizer picks 96 only where it wins
subject to the runtime shared-memory check. Source: madsteph74/pascallama.cpp
`patches/001-pascal-mmq-dp4a.patch` (tested @ a0e6dc738, Oct 2026).

Maxwell MMVQ provenance (row 21): Escher2112/llama.cpp-maxwell
`patches/maxwell-mmvq-llama.cpp-785322d.patch` + the NVFP4 carve-out from
its v1.1.1 follow-up (tuned on a Quadro M4000, sm_52, 2026-11-27). Hand-ported
onto our evolved `mmvq.cu` (upstream added PASCAL_DP4A/ORIN tables since
their base). It cannot touch the P40: the compile-time gate
`__CUDA_ARCH__ < GGML_CUDA_CC_PASCAL` only fires in the compute_52 pass of
the fatbinary, and the runtime gate
`ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_PASCAL` selects GENERIC
on a P40 (highest compiled = 610). Measured on M4000: 19 of 23 weight
formats 7-29% faster single-token (q4_0 -28%, iq4_xs -29%, q5_1 -25%),
f16/bf16/nvfp4/q3_K unchanged; identical `test-backend-ops` MUL_MAT/
MUL_MAT_ID results stock vs patched for every format; Qwen4-35B-A3B on two
M4000s 11 -> 15.8 t/s writing. Their README also honestly documents limits
(single card type, decode-only, not upstream).

Other Maxwell forks examined and deliberately not taken:
- sacroferno/llama-cpp-nodp4a-opt: full replacement MMVQ/MM/flash-attn
  kernels for cc<6.1 (53.5 -> 105.6 t/s on GTX 970, bit-identical output).
  Rejected: 1300+ lines across 8 files, frozen to a Nov 3 upstream base,
  collides with files our sm61opt stack rewrote (mmvq.cu, fattn.cu,
  ggml-cuda.cu) - too large to port blind with no Maxwell card to validate.
- average-user-887/llamaxwell-35: Occamy/Qwen3.6-model-specific plumbing
  (`GGML_CUDA_OCCAMY_*` flags), not general sm_52 work.
- nuke1984/llama.cpp-maxwell: proof-of-work fork, llama.cpp v0.6.0, inactive.

## Additions from the 2026-12-23 optimization review

- `#34944` (`7a37508cd`): compute GLU in place. This reduces the CUDA compute buffer on supported dense graphs without changing outputs. It is enabled by default for both architectures.
- `#33363` (`7cae43560`): invalidate cached CUDA graphs when buffers are freed. This is a correctness hardening fix, enabled for both architectures.
- `#34201` (`134aaf176`, runtime selection `e46565d8b`): sm_61 int8 K.Q FlashAttention. Off by default. Set `GGML_CUDA_PASCAL_INT8_KQ=1` or `true` to opt in. The switch is cached on first use. Only F16 K on compute capability 6.1 with eligible shapes takes the path. It quantizes attention inputs and changes precision; do not enable it when lossless f16 attention is required.
- sacroferno MMV no-DP4A port (`af80b70d3`): a separate Q4_K/Q5_K/Q6_K matrix-vector kernel, compiled only for sm_52 and selected only on compute capability 5.2 when `GGML_CUDA_MAXWELL_NODP4A=1`. Default off. It uses FP32 activations and adds no persistent VRAM allocation. P40 compiles no part of this kernel. The source has not run on a GTX 980 Ti yet.
- `#34325` draft port (`29ec3b6ef`): experimental sm_52 Q4_0 MMVQ for 1 to 8 columns. It is excluded from default builds. Configure with `-DGGML_CUDA_MAXWELL_Q4_0_MMVQ=ON` only for 980 Ti testing. It has no measured 980 Ti result.

The generic sync-tracking PR `#29796` was not merged into this stack because it conflicts with the fork's scheduler and has not run on Pascal or Maxwell.

## Suggested launch flags (single P40, 24 GB)

```
llama-server --model model.gguf -ngl 99 -c 8192 --flash-attn
              -fa --mlock --no-mmap
# Qwen4 MoE with MTP: add --mtp 2 (or -md draft.gguf)
# Muse-Glimmer with SoloSpec: add --spec-type solospec --spec-draft-model solospec.gguf
```

Build: `cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="52;61" -DGGML_CUDA_FORCE_MMQ=ON -DGGML_CUDA_GRAPHS=ON`

The fatbinary carries both targets: all Pascal patches are cc>=610-gated
(`__dp4a` falls back to byte emulation, lop3 helpers to `>= 500`) and the
runtime dispatch picks cuBLAS GEMM on sm_52, so the same binary serves a
P40 and a Maxwell card (GTX 9-series / Tesla M40) unchanged.

## Verification status

- Every commit above applied cleanly (cherry-pick) onto `edd2b708`; the
  2026-12-23 upstream merge to `5c9cd370` resolved 7 conflicts (kept the
  Pascal stack, adopted upstream API changes); the sm61opt v3 series was
  ported with `git am -3` with hand-merged rejects in `fattn.cu`,
  `mmq-few.cu`, `vecdotq.cuh`, `mmq-load-tiles.cuh`/`quantize-unpack.cuh`,
  and `fusion.cu`.
- The current stack compiles through the dual-architecture Windows CUDA 12.4
  CI workflow. Run `llama-bench` and `test-backend-ops` on the target cards. A/B
  the J=96 table rows and the optional sm_52 paths before enabling them as defaults.
- sm61opt stack provenance: s1mply-parad0x1cal/llama-cpp-sm61-optimizations
  reports 22,409/22,409 test-backend-ops passes on CUDA0, 0 new register
  spills across 8,304 kernels, bit-exact WikiText-2 PPL, Mean KLD <= 1e-6 on
  f16 and q8_0 KV — measured on GTX 1070 (sm_61) against upstream `ee46715`.
  Their v2->v3 rectification notes: v2 had Q3_K register-occupancy drops and
  IQ2_XS/Q3_K MUL_MAT_ID fusion spills; v3 fixes both (keep v3, not v2).
- Regression guards: run `test-backend-ops` after building. Keep the optional
  int8 K.Q path off when lossless f16 attention is required; it trades precision
  for speed. The sm61opt FA kernel also reorders FP32 reductions: greedy outputs
  can diverge with unchanged PPL, as with upstream flash-attention kernels.
- The GitHub workflow `.github/workflows/windows-cuda-sm61-release.yml` builds
  `llama-server` / `llama-cli` / `llama-bench` for Windows x64 CUDA 12.4 as a
  dual-target fatbinary (sm_61 + sm_52) on every push and publishes them as a
  rolling release (`windows-cuda-sm61-latest`).

## Combined expectation vs unpatched upstream (single P40)

- Dense Q4_K 30B decode: x1.14-1.16 core stack; x1.83-1.98 with SoloSpec at
  good acceptance (~19-21 t/s, ~31-36 t/s effective from a ~17-18 t/s baseline).
- MoE (Qwen4-35B-A3B class): x1.25-1.40 over master+MTP; x1.56-1.85 vs a
  naive no-MTP launch.
- Prefill: x1.06-1.53 depending on the f16-layer/FA fraction of the graph.
