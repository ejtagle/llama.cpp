# P40-optimized patch stack (branch `p40-optimized`)

This branch is upstream `ggml-org/llama.cpp` master `1d113fe07` (merged
2026-12-24; includes `5c9cd370` .. `d3b8b1d7a` and `1d113fe07`) with the Pascal
sm_61 optimization stack from the P40 llama.cpp optimization report applied
via cherry-pick, plus the sm_61 kernel stack from
s1mply-parad0x1cal/llama-cpp-sm61-optimizations (v3, `e5e44bf`, ported from
upstream `ee46715`). All original commit authors are preserved. Adds NVIDIA
Nemotron-Labs Dory 2.0 4B support (`LLM_ARCH_DORY2`, PR #32766 including the
rectangular gated-delta-net prerequisite PR #32765) and a P40-measured,
Pascal-DP4A-gated MoE matvec tuning (see 2026-12-24 update).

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

Other Maxwell forks examined:
- sacroferno/llama-cpp-nodp4a-opt: full replacement MMVQ/MM/flash-attn
  kernels for cc<6.1 (53.5 -> 105.6 t/s on GTX 970, bit-identical output).
  Initially left out as too large/stale; **port of patch 02 is done in the
  2026-12-24 update 2 below** (patches 01, 03-06 not ported).
- average-user-887/llamaxwell-35: Occamy/Qwen3.6-model-specific plumbing
  (`GGML_CUDA_OCCAMY_*` flags), not general sm_52 work.
- nuke1984/llama.cpp-maxwell: proof-of-work fork, llama.cpp v0.6.0, inactive.

## Additions from the 2026-12-23 optimization review

- `#34944` (`7a37508cd`): compute GLU in place. This reduces the CUDA compute buffer on supported dense graphs without changing outputs. It is enabled by default for both architectures.
- `#33363` (`7cae43560`): invalidate cached CUDA graphs when buffers are freed. This is a correctness hardening fix, enabled for both architectures.
- `#34201` (`134aaf176`, runtime selection `e46565d8b`): sm_61 int8 K.Q FlashAttention. Off by default. Set `GGML_CUDA_PASCAL_INT8_KQ=1` or `true` to opt in. The switch is cached on first use. Only F16 K on compute capability 6.1 with eligible shapes takes the path. It quantizes attention inputs and changes precision; do not enable it when lossless f16 attention is required.
- sacroferno MMV no-DP4A port (`af80b70d3`): a separate Q4_K/Q5_K/Q6_K matrix-vector kernel. It is compiled in pre-DP4A builds and **enabled by default on compute capability < 6.1** (`GGML_CUDA_MAXWELL_NODP4A=0` disables). It never runs on the P40. It uses FP32 activations and adds no persistent VRAM allocation. Validated by running compute_52 PTX on the P40; no real 980 Ti measurement yet.
- `#34325` draft port (`29ec3b6ef`): sm_52 Q4_0 MMVQ for 1 to 8 columns. It is **built by default** (`GGML_CUDA_MAXWELL_Q4_0_MMVQ=ON`, `OFF` omits it) and applies only on compute capability 5.2. Validated by running compute_52 PTX on the P40; no real 980 Ti measurement yet.

The generic sync-tracking PR `#29796` was not merged into this stack because it conflicts with the fork's scheduler and has not run on Pascal or Maxwell.

## 2026-12-24 update: upstream merge, Dory 2.0, P40 measurements

### Upstream merge

Merged upstream `ggml-org/llama.cpp` master through `1d113fe07`: includes
`d3b8b1d7a` (41 commits: BF16 GDN fusions, FA instantiation trimming, GLU in
place, cuBLAS alignment fixes, ...) and `1d113fe07` (DFlash target feature
gather, #35642). Both merges were conflict-free. Verified with a local CUDA
12.4 `sm_61` build on the sandbox Tesla P40.

### NVIDIA Nemotron-Labs Dory 2.0 4B (PR #32766, incl. rectangular GDN #32765)

- Adds `LLM_ARCH_DORY2`, the HF->GGUF converter (`conversion/dory2.py`), GGUF
  constants/mappings and the `llama_model_dory2` model graph: looped hybrid of
  Gated Delta Product (GDP) layers, full-attention layers and MLPs, shared
  recurrent weights, loop conditioning and `per_loop` / `last_loop` attention
  KV-cache modes.
- Rectangular gated-delta-net state (`S_k = 64`, `S_v = 32`, scalar gate) on
  CUDA; CPU and Metal rectangular support comes from the same PR. The CUDA
  kernel keeps upstream's BF16 decode fusion/prologue support (`#34787`);
  the rectangular kernel is used only for `S_k != S_v`.
- Ported onto the upstream per-model memory API: `llama_model_dory2::
  get_memory_layers()` supplies the attn/recr layer filters (and drops
  duplicate attention-KV layers in `last_loop` mode), because
  `create_memory()` no longer contains those arch filters upstream.
- Tests: ported the rectangular-state cases from the monolithic
  `tests/test-backend-ops.cpp` to the upstream-split
  `tests/test-backend-ops/recurrent.cpp` and `fusion.cpp`.
- Validation on the P40: `GATED_DELTA_NET` + cache-fusion **122/122** pass on
  CUDA0 (incl. all new rectangular 64x32 F32/BF16, replay and cache-fusion
  cases), `MUL_MAT_ID` 1761/1761 pass; real
  `NVIDIA-Nemotron-Labs-Dory2.0-4B-Q4_K_M.gguf` (maternion quant) runs fully
  offloaded at **pp256 365.2 t/s, tg64 27.46 t/s** (`-ngl 99 -fa on -t 8`)
  and produces coherent text.
- Usage: `llama-server -m Dory2.0-4B.gguf -ngl 99 -fa on`; the GGUF sets
  `dory2.num_loops = 4`. Faster / shorter-reasoning: add
  `--override-kv dory2.num_loops=int:2`.

### Micro-win adopted from sbendhiba/llama-cpp-pascal-patches

- **07-mmvq-moe-rows-sm60** (commit `9b5c5a33b`): 4 rows/block for the fused
  MoE matvec, now **runtime-gated to `MMVQ_PARAMETERS_PASCAL_DP4A`**; all
  other architectures keep upstream's 2. Also adds the out-of-range row
  guard needed when `rows_per_block` does not divide `nrows_x`.
  On the P40 with Qwen4-35B-A3B UD-IQ3_S (`-ngl 99 -ncmoe 16 -fa on`):
  **pp4 +3.4% / pp8 +6.1%** (7 paired rounds, alternating baseline/candidate
  `ggml-cuda.dll`, mean pp4 18.43 -> 19.06 t/s, pp8 27.67 -> 29.35 t/s;
  candidate also had lower spread). `MUL_MAT_ID` 1761/1761 pass.

### Tested on the P40 but NOT kept

- **05-mmvf-f32-pascal** (pre-Turing F32 MMVF stays faster than cuBLAS SGEMM up
  to `ne11 = 8`): the source measured +3.7-4.3% on a Tesla P100 (sm_60) with
  speculative decode. On the P40 (sm_61), interleaved A/B (3 rounds, baseline
  and candidate DLL alternating): Muse-Glimmer pp4 46.18 -> 46.16 t/s,
  pp8 56.60 -> 56.52; Qwen4 pp4 17.28 -> 17.13, pp8 26.75 -> 24.66
  (noisy, possible regression). **No gain on P40 -> not enabled there**
  (could be revisited as a sm_60-only gate for P100 users).
- The same sbendhiba set also has sm_60-only or generic-table-only items
  (01, 02, 09, 12, 30, 40, 50, 51, the P60 52-89 block, 90-92) which are not
  applicable to sm_61's PASCAL_DP4A table with DP4A present; no attempt was
  made to port those to P40. The architecture-independent items 10, 18-20,
  28, 31, 36 etc. remain candidates (not benchmarked on P40 in this pass).
- **PR #30792** (native q8_0 KV in the flash-attn tile kernel): not taken;
  quantized KV is lossy and the PR touches the custom sm_61 FA code.
- **PR #30306** (NVIDIA Dory 1.0 support) is separate model support, not a
  performance change; not merged into this branch. The generic CUDA F32
  precision part was removed from that PR upstream.
- **vLLM**: vLLM requires Turing+ (Pascal enabling PRs #4290/#4409 are closed);
  no usable sm_61/sm_52 kernel code. Dory-related vLLM work is about loop
  counts/KV sharing/self-speculative decoding (e.g. #63150, #63784 closed,
  #77203, #69836) and not directly transferable without a much larger port.

### Measured on the sandbox Tesla P40 (24 GB), local `sm_61` CUDA 12.4 build

| model / test | result |
|---|---:|
| Muse-Glimmer-1.5-30B UD-Q4_K_XL, pp512 | 154.6 t/s |
| Muse-Glimmer-1.5-30B UD-Q4_K_XL, tg128 | 17.26 t/s |
| Qwen4-35B-A3B UD-IQ3_S, `-ncmoe 16`, pp512 | 290.5 t/s (high variance, CPU-offloaded MoE) |
| Qwen4-35B-A3B UD-IQ3_S, `-ncmoe 16`, tg128 | 19.2 t/s (high variance) |
| Dory2.0-4B Q4_K_M, pp256 | 365.2 t/s |
| Dory2.0-4B Q4_K_M, tg64 | 27.46 t/s |
| Dory2.0-4B Q4_K_M, pp512 | 425.9 t/s |
| Dory2.0-4B Q4_K_M, tg128 | 27.32 t/s |

All measured with `llama-bench -ngl 99 -fa on -t 8`; model files under
`G:\models` (Dory 2.0 downloaded to the user model cache). Qwen4 does not fit
24 GB at IQ3_S (27.75 GiB) and was run with 16 MoE layers on CPU, hence the
larger run-to-run variance.

## 2026-12-24 update 2: full sacroferno no-DP4A kernel port

Ported the remainder of `sacroferno/llama-cpp-nodp4a-opt` patch
`02-cuda-nodp4a.patch` (MIT, commit `f2e75bf`) on top of the existing narrow
`mmv-nodp4a.cuh` port:

- `mm-nodp4a.cuh`: `Q4_K`/`Q5_K` tiled GEMM for 5-256 columns (shared-memory
  dequant + FP32 FMA) replacing the global dequant+cuBLAS path.
- `fattn-dec-nodp4a.cuh`: decode FlashAttention over a `q8_0` KV cache,
  `D = 128/256`, GQA ratio 4/8, up to 4 query columns.
- Wiring in `mm.cu` + `fattn.cu` adapted to the current APIs (float2 Q
  strides, trailing `fattn_bias_indexed` argument, current T_K_stride/T_V_stride
  `launch_fattn` template); `column_invariant` support added to
  `fattn-common.cuh`.
- **Default enabled for `cc < 6.1`:** the no-DP4A kernels are selected on
  compute capability below 6.1 without any environment variable. Set
  `GGML_CUDA_MAXWELL_NODP4A=0` to disable them on such a card. The cc<6.1
  gate is still enforced (the P40 never takes them). The few-vector
  `mmv-nodp4a` is compiled in every pre-DP4A build (50-60 in
  CMAKE_CUDA_ARCHITECTURES).
- CUDA graphs on pre-Volta GPUs are now **default enabled**
  (`GGML_CUDA_GRAPHS_PRE_VOLTA=0` disables); cc 6.1+ already had graphs on
  via the earlier Pascal patch.
- `docs/build.md` updated.

### P40 validation (local sm_61 CUDA 12.4 build)

- Env unset and env=1 with the normal cc gate: no change on the P40
  (Muse pp512 159.34 / 159.11 t/s, tg128 17.32 / 17.30 t/s — within run drift).
- Forced the new kernels on the P40 with a temporary test-only cc override
  (removed from the final code) to check numerics and see whether they could
  speed up sm_61:
  * `test-backend-ops MUL_MAT` q4_K/q5_K: **283/283 pass** on CUDA0.
  * `test-backend-ops FLASH_ATTN_EXT` q8_0: **432/432 pass** on CUDA0.
  * Speed (Muse pp with the forced no-DP4A GEMM): pp8 55.47 -> 25.58 t/s,
    pp32 187.83 -> 106.36 t/s, pp128 281.62 -> 139.56 t/s (roughly half the
    speed).
  * Qwen4 35B-A3B with q8_0 KV (GQA 8, the covered FA case), tg64:
    15.21 -> 13.86 t/s.
  **No P40 speedup** — the DP4A/MMQ/FA paths on sm_61 are much faster.
  Therefore these kernels remain strictly OPT-IN and cc<6.1-only.
- Not tested on real GTX 980 Ti hardware (none here); its performance
  expectation relies on the author's GTX 970 result 53.5 -> 105.6 t/s
  (bit-identical greedy outputs/PPL). Since that points to a speedup for
  pre-DP4A cards, the no-DP4A kernels and pre-Volta graphs are default
  enabled for `cc < 6.1` in this fork. The same set's patches 01/03-06 (core
  fixes, recurrent fusions, batched server sampling, H2D staging, WDDM copy)
  were not ported in this pass.

### sm_52 code executed on the P40 (validation, 2026-12-24)

To validate the Maxwell-targeted code without a 980 Ti, built a pure
`CMAKE_CUDA_ARCHITECTURES=52-virtual` PTX binary with CUDA 12.2.140 (the
driver is CUDA 12.2; CUDA 12.4 PTX is rejected by it as "unsupported
toolchain"), with `GGML_CUDA_MAXWELL_Q4_0_MMVQ=ON`. A temporary,
validation-only `GGML_CUDA_TEST_CC=520` override made the runtime choose the
Maxwell paths on the P40; the driver JIT-compiled the compute_52 PTX and
executed it there. Oversight removed the override before commit.

- `test-backend-ops MUL_MAT -p type_a=q[45]_K`: **347/347 pass**
- `test-backend-ops FLASH_ATTN_EXT -p type_K=q8_0.*type_V=q8_0`: **480/480 pass**
- `test-backend-ops MUL_MAT -p type_a=q4_0`: **130/130 pass** (includes the
  Maxwell Q4_0 MMVQ branch)
- sacroferno verify.sh filters: Q4_K/Q5_K/Q6_K n=1..8 **261/261**;
  Q4_K/Q5_K n=9..256 **87/87**; q8_0 decode FA **73/73**; SSM_CONV **77/77**;
  ARGMAX **12/12**
- Every non-MUL_MAT op in test-backend-ops: **16,724/16,724 pass**
- Unfiltered `MUL_MAT` hits the pre-existing upstream Maxwell failure on
  n=9 in the cuBLAS fallback (`mm.cu convert_func != nullptr`), documented
  in sacroferno's README and not caused by this port.

The default-on no-DP4A kernels and pre-Volta graphs were exercised in these
runs (no env variable set). The full sm_52 numeric validation passes; only real
980 Ti performance remains unmeasured.

## Suggested launch flags (single P40, 24 GB)

```
llama-server --model model.gguf -ngl 99 -c 8192 --flash-attn
              -fa --mlock --no-mmap
# Qwen4 MoE with MTP: add --spec-type draft-mtp --spec-draft-n-max 2
# Muse-Glimmer with SoloSpec: add --spec-type solospec --spec-draft-model solospec.gguf
# Dory 2.0 4B: --override-kv dory2.num_loops=int:2 trades reasoning depth for speed (default 4)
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
- 2026-12-24 local verification on the sandbox Tesla P40 (CUDA 12.4, sm_61):
  upstream merge + Dory 2.0 port build cleanly; GDN CUDA0 122/122,
  MUL_MAT_ID CUDA0 1761/1761; Dory 2.0 Q4_K_M runs fully offloaded and
  generates text. See "Measured on the sandbox Tesla P40" above.

## Combined expectation vs unpatched upstream (single P40)

- Dense Q4_K 30B decode: x1.14-1.16 core stack; x1.83-1.98 with SoloSpec at
  good acceptance (~19-21 t/s, ~31-36 t/s effective from a ~17-18 t/s baseline).
- MoE (Qwen4-35B-A3B class): x1.25-1.40 over master+MTP; x1.56-1.85 vs a
  naive no-MTP launch.
- Prefill: x1.06-1.53 depending on the f16-layer/FA fraction of the graph.
