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

## 2026-12-25 update: upstream 5090ef288, sm61 v4, Pascal kv_rows gate, GDN fusion

### Upstream merge and layer accounting

Merged `ggml-org/llama.cpp` master through `5090ef288` (merge commit
`e667238fb`). Upstream's new GLM-Loop support added `layer_reuse` and
`llama_model_n_layer_offload()`, while Dory 2.0 has a non-trailing
virtual-to-physical layer map. The conflict resolution unifies both:

- `n_layer_physical()` returns `hparams.n_layer_all - layer_reuse.size()` by
  default, overridden by Dory 2.0 with `pattern.size()`.
- `layer_to_physical()` follows `layer_reuse` by default, overridden by Dory 2.0.
- `n_layer_effective()` keeps upstream's virtual `llama_model_n_layer()` value
  for GLM-Loop; Dory 2.0 reports `n_layer_physical() - n_layer_nextn`.
- `llama_model_n_layer_offload()` delegates to `n_layer_physical()`.

Both upstream GLM-Loop and Dory 2.0 architecture tests pass on CUDA0 after the
merge.

### Changes ported on 2026-12-25

| Change | Source | Notes |
|---|---|---|
| sm61 v4 behavioral deltas | `s1mply-parad0x1cal/llama-cpp-sm61-optimizations` `7f5e678` (v4, upstream `868803eb`) | Updated the FlashAttention dispatch for the newer quantized tile kernel, excluded Q3_K from dense MMQ fusion, and restricted the `y1` prefetch to Q6_K `J>=40` / IQ3_XXS+TQ1_0 `J>=64`; this avoids the v3 occupancy regressions. |
| Pascal `kv_rows` tile FlashAttention | upstream PR #35817 by Glittering (head `fc3b18a`) | Ported to the fork's `use_sparse`/`use_int8_kq` template variants. Gated to pre-DP4A NVIDIA (`cc < 610`) after P40 A/B showed the existing sm61 DP4A sparse-compaction path is faster. |
| Gated RMS norm fusion for GDN layers | upstream PR #34808 by cswenor | Applies cleanly. Covers `qwen4exp`; Dory 2.0 gates before the norm and is not covered. |
| Physical FFN counters for Dory 2.0 / GLM-Loop quantization | approach from Dory 1.0 PR #30306 | Counts real FFN tensors instead of virtual `n_layer_all` slots, so mixed quantization recipes use the actual layer count. |
| Recurrent rollback depth for ngram drafts | `Escher2112/llama.cpp-maxwell` PR #2 `ngram-rollback` patch | Small common-params fix only affecting ngram drafters on recurrent models. |
| Windows `test-llama-archs` link fix | this fork | Dory 2.0 test uses the internal `LLM_KV` class, which is not exported from the Windows DLL. Replaced those two GGUF key lookups with literal keys. |

Build used for validation: Windows x64, VS2019 BuildTools, CUDA 12.4.131,
CMake/Ninja, `CMAKE_CUDA_ARCHITECTURES="52;61"` (real cubins for both),
`GGML_CUDA_FORCE_MMQ=ON`, `GGML_CUDA_GRAPHS=ON`,
`GGML_CUDA_MAXWELL_Q4_0_MMVQ=ON`, `GGML_NATIVE=OFF`, tests and server enabled.
The installed NVIDIA driver is 539.64 (CUDA 12.2 driver API); the runtime is
CUDA 12.4.

### Tesla P40 A/B measurements (24 GB, single card)

Baseline is `e667238fb` (before the 2026-12-25 changes). `llama-bench` used
`-ngl 99 -fa on -t 8`.

| Model / test | Baseline | Candidate | Delta |
|---|---:|---:|---:|
| Dory 2.0 Q4_K_M pp1024 (two interleaved rounds, r3 mean) | 426.8 t/s | 425.8 t/s | -0.2% (parity) |
| Dory 2.0 Q4_K_M tg64 (same) | 27.40 t/s | 27.42 t/s | +0.1% |
| Qwen4 UD-IQ3_S q8 KV pp256 (warm pairs, r2 mean) | 620.0 t/s | 631.8 t/s | +1.9% |
| Qwen4 UD-IQ3_S q8 KV tg32 (warm pairs, r2 mean) | 46.17 t/s | 46.67 t/s | +1.1% |
| Qwen4 UD-IQ3_S q8 KV pp128 @ d8192 | 389.89 t/s | 457.40 t/s | **+17.3%** |
| Qwen4 UD-IQ3_S q8 KV tg32 @ d8192 | 41.97 t/s | 43.50 t/s | **+3.6%** |

Qwen4 used `-ctk q8_0 -ctv q8_0 -ot '(per_layer_token_embd|token_embd\.weight)=CPU'
-b 1024 -ub 256`. The first Qwen4 short run was a cold outlier (pp256 488.3,
tg32 45.08 on baseline); the table uses the two warm pairs run in both orders.
Dory 2.0 pp256 results are noisier (single runs 367.2/27.49 baseline vs
369.8/27.38 candidate; interleaved pp256 mean -1.5% with +-24 t/s spread),
which is why the longer pp1024 A/B is the basis for the parity claim.

### Why #35817 is disabled on sm_61 but kept for pre-DP4A cards

With the new tile `kv_rows` path forced on the P40, it was slower than letting
the fork's native sm61 DP4A FlashAttention compact the dense fallback mask
(the `LLAMA_KV_ROWS_DISABLE=1` self-A/B):

| Qwen4 test | kv_rows tile ON | kv_rows OFF | Result |
|---|---:|---:|---|
| q8 KV pp128 @ d8192 | 372.73 t/s | 457.19 t/s | ON -18.5% |
| q8 KV tg32 @ d8192 | 41.96 t/s | 43.45 t/s | ON -3.4% |
| q8 KV pp64 @ d16384 | 266.99 t/s | 296.84 t/s | ON -10.1% |
| q8 KV tg32 @ d16384 | 40.19 t/s | 41.85 t/s | ON -4.0% |
| q8 KV pp64 @ d32768 | 259.14 t/s | 273.64 t/s | ON -5.3% |
| q8 KV tg32 @ d32768 | 39.65 t/s | 40.95 t/s | ON -3.2% |
| f16 KV pp128 @ d8192 | 448.67 t/s | 468.55 t/s | ON -4.2% |
| f16 KV tg32 @ d8192 | 43.83 t/s | 43.58 t/s | ON +0.6% |

Therefore the final default keeps #35817 off on sm_61 (the DP4A kernel wins)
and enables the tile `kv_rows` path only for pre-DP4A NVIDIA (`cc < 610`,
e.g. sm_52 GTX 980 Ti and sm_60 P100) where no DP4A kernel exists and the
tile path is the intended fallback. This matches the "switch off where it
loses" requirement. The final default P40 numbers match the OFF column.

### Correctness validation on the P40

- Full `test-backend-ops -b CUDA0 -o FLASH_ATTN_EXT`: **4792/4792 pass**.
- Before the sm_61 gate, targeted `FLASH_ATTN_EXT` kv_rows cases: **74/74 pass**
  (including f16 and q8_0; unsupported q4_0 kv_rows cases are reported as not
  supported as intended).
- `test-backend-ops -b CUDA0 -o RMS_NORM_GATE`: **32/32 pass** (new GDN fusion).
- `test-llama-archs -a dory2 -b CUDA0`: pass, NMSE 5.80e-07.
- `test-llama-archs -a glm-loop -b CUDA0`: pass, NMSE 5.26e-07.
- Both `llama-bench` models above load, run fully, and do not abort with the
  final constrained build.

### Evaluated but not applied

- **Dory 1.0 PR #30306**: separate model architecture, large and conflicting;
  its useful looped-model placement idea is already present for Dory 2.0. Its
  CUDA precision change was withdrawn after review. Do not cherry-pick wholesale.
- **Maxwell PR `Escher2112/llama.cpp-maxwell#2`** (M6000, same GM200 family as
  GTX 980 Ti) reports Q4_K/Q5_K/Q6_K decode 41.1 -> 63.8 t/s and fixes the
  K-quant aborts. It is the highest-value remaining 980 Ti work, but the
  K-quant and FP32-weight-cache patches target an older tree, need manual
  porting, and cannot be performance-validated without a Maxwell card. Not
  applied. Only its tiny ngram-rollback patch was taken.
- **s1mply v4** was ported for its missing behavior, not its header reorg.
- **PR #35850** (Maxwell MMVQ table/warp selection): draft, no physical-card
  validation; would replace the fork's measured 1-warp/4-row table. Not applied.
- **PR #35124** (vectorize gated_delta_net): semantic conflicts with Dory 2.0's
  rectangular `S_k`/`S_v` state and the BF16 prologue rounding. A literal merge
  would corrupt Dory 2.0; hold for a dedicated port.
- **PR #28118** (on-device speculative checkpoints): qwen4exp already has native
  recurrent rollback via merged #28123; this draft has >1-cell-range crash
  reports. Not needed here.
- **PR #30792** (native q8_0 KV tile FA), **#31802** (MMA FA KV dequant),
  **#34310** (Ampere cp.async MoE pipeline), **#35846** (Ampere+ mmq-few),
  **#35734** (40-expert fused top-k; local Qwen4 has 256 experts), and
  **#35646** (looped MoE cache) do not target the tested cards/models or are
  superseded by the fork's sm61 DP4A attention.
- **PR #35224** (`rms_norm_f32` sm61 launch bounds / `<emmintrin.h>`): already
  present in the fork.
- **SoloSpec follow-up commits** (PR #35316 head): cherry-pick cleanly but are
  generalization/cleanup, not speed; they remove the old Glimmer mask fallback
  and can fail startup without mask metadata. Deferred until upstream settles.
- **vLLM**: #60149 (Dory 1.0) is merged; #69214 (Dory 2.0) is open and uses
  modern-GPU Triton kernels, validated on GB300; #63150 (per-request loop
  count) and #77203/#69836 are open; #63784 (looped self-speculative decoding)
  is closed/unmerged. No directly portable Pascal/Maxwell kernel was found;
  per-request loop counts and loop-draft self-speculation remain future ideas.

### Using sm_52 PTX on an sm_61 P40

The memory bandwidth is similar (Tesla P40 ~346 GB/s, reference GTX 980 Ti
~337 GB/s), but they are not the same platform: sm_61 has native DP4A, more
cores and different clocks/power limits; Maxwell sm_52 has no DP4A. Running a
`compute_52`/`sm_52-virtual` PTX build on the P40 through driver JIT validates
numerical behavior and crash-freedom only; JIT translates to sm_61 and cannot
validate Maxwell scheduling, occupancy or speed. Do not treat P40 timings as
980 Ti forecasts. Test the actual card for any sm_52-enabled path.

### VRAM-aware enabling

None of the changes added on 2026-12-25 increases steady-state VRAM: the
qwen4exp GDN fusion removes launches, the kv_rows path is gated off on the P40,
and the quantizer/rollback changes affect only quantization or optional ngram
drafting. For future opt-ins that do use extra VRAM (for example the Maxwell
FP32 weight cache or Strassen), the right design is a post-load runtime check
using `ggml_backend_dev_memory()` free VRAM against the estimated extra bytes
plus a safety margin, with an explicit override switch and no automatic
enabling of precision-reducing paths (such as `GGML_CUDA_PASCAL_INT8_KQ`).

## 2026-12-25 update 2: Maxwell K-quant/FP32 cache and GDN vectorization

### Maxwell PR #2 port

Ported `Escher2112/llama.cpp-maxwell` PR #2 onto current master:

- dedicated Maxwell (sm_5x) Q4_K/Q5_K/Q6_K MMVQ kernels, including the
  single-token coalesced shared-staging kernels and the multi-token
  shared-weight-staging kernels;
- the FP32 weight cache and its dequantizers, including the Q6_K transposed
  layout and the Q6_K x FP32 outer-product kernel;
- the opt-in Strassen product (`GGML_CUDA_STRASSEN=1`).

The port had to be reconciled with the newer upstream MMVQ launcher
(`mmvq_flags_ncols_dst_1`, per-`ncols` launch parameters). The Maxwell
single-token dispatch was reinserted into upstream's `ncols_dst == 1` path,
with the Maxwell table/shape guards. A legacy `VDR_Q6_K_Q8_1_MMQ` constant
was restored only for the ported, currently-unused helper.

Gating was preserved and checked:

- FP32 weight cache: `cc < GGML_CUDA_CC_PASCAL`; on a P40 it returns
  immediately, so no extra VRAM is consumed.
- Strassen: `GGML_CUDA_STRASSEN` explicit opt-in and `cc >= 520 && cc < 600`.
- Q6_K x FP32 outer-product kernel: `cc == 520` only.
- Maxwell MMVQ kernels: `MMVQ_PARAMETERS_MAXWELL` only (sm_50/sm_52 in this
  fatbinary; no P40 path changes).

The original Maxwell GDN hunk was **not** taken: it predates the rectangular
Dory 2.0 state and is superseded by the PR #35124 port below.

### PR #35124 GDN vectorization, adapted for rectangular Dory 2.0

Ported the #35124 `float4` load/store vectorization and the streamed-q update
pass. The fork-required adaptations are:

- kernel geometry uses `S_k` for the state row dimension and `S_v` for the
  number of columns: `rows_per_lane = S_k / lanes_per_col`,
  `vec4_per_lane = rows_per_lane / 4`, `warp_size = min(32, S_k)`;
- all state offsets/strides use `col * S_k` and `S_k * S_v`; attention/v/g
  strides remain `S_v`;
- BF16 prologue rounding is preserved with `gdn_round_t<T>` at both the
  `scale * x` and `* qk_scale` steps, including the deferred q scaling;
- alignment fallback (`aligned_qk`) keeps scalar accesses for non-4-aligned
  views; supported shapes include Dory 2.0's `S_k=64, S_v=32` rectangle.

### Tesla P40 results for the new port (baseline `d75ba0a4a`)

Dory 2.0 Q4_K_M, interleaved two rounds, `llama-bench -ngl 99 -fa on -t 8 -p 1024 -n 64 -r 3`:

| metric | previous | new | delta |
|---|---:|---:|---:|
| pp1024 | 424.20 t/s (424.17, 424.24) | 434.76 t/s (435.07, 434.45) | **+2.5%** |
| tg64 | 27.20 t/s (27.14, 27.26) | 27.42 t/s (27.24, 27.59) | **+0.8%** |

Qwen4 UD-IQ3_S q8 KV at 8K depth, two warmed pairs:

| metric | previous | new | delta |
|---|---:|---:|---:|
| pp128 @ d8192 | 461.70 t/s | 463.32 t/s | +0.35% (noise) |
| tg32 @ d8192 | 44.20 t/s | 44.08 t/s | -0.3% (noise) |

One initial Qwen4 run measured 393 t/s prefill on the previous binary and
457 t/s on the new one, but a reverse-order run gave 462/463 t/s. That was a
cold-run artifact; the warmed pairs above are the result to use.

### Validation

- `test-backend-ops -b CUDA0 -o GATED_DELTA_NET`: **109/109 pass**.
- `test-llama-archs -a dory2 -b CUDA0`: pass (NMSE 4.98e-07).
- `test-llama-archs -a glm-loop -b CUDA0`: pass (NMSE 2.89e-07).
- `test-backend-ops -b CUDA0 -o MUL_MAT -p 'type_a=q[456]_K'`: **440/440 pass**
  on the native P40 and with the 52-virtual validation below.
- Built the final source as a pure `52-virtual` PTX binary with CUDA 12.2 and
  a validation-only `GGML_CUDA_TEST_CC=520` override in a throwaway worktree.
  On the P40 (driver JIT), `MUL_MAT` q4_K/q5_K/q6_K **440/440** and
  `GATED_DELTA_NET` **109/109** pass. This exercises the Maxwell kernels
  numerically; it is not a 980 Ti performance prediction. The override is not
  present in the committed source.
- The PTX run caught an upstream-launcher assertion that rejected Maxwell
  Q6_K with 9..16 columns; the Maxwell exception (up to 16) was added.

Still required: real GTX 980 Ti timing and thermal validation. The 52-virtual
run only proves the port executes correctly through JIT.

## 2026-12-25 update 3 — Muse Glimmer 1.5 / DFlash2 ports

Ported the Glimmer-relevant DFlash2 and SWA work on top of `f71265ebc`:

- **#35740** — separate DFlash2 inject/draft graph arenas and reuse
  `sched_no_out` across decode steps (enabled by default; PR reports
  +3.2–3.6% on an RTX 3090 for the same Glimmer 1.5 + DFlash2 pair).
- **#35503** — optional full-block DFlash2 draft geometry
  (`--spec-draft-full-block`, default off).
- **#35442** — independent SWA KV cache types
  (`--cache-type-k-swa`, `--cache-type-v-swa`, in short `-ctks`/`-ctvs`;
  opt-in, no behavior change when unset).
- **vLLM #77665 idea** — the existing `swa_bound` DFlash prompt-injection
  pruning was enabled for all-SWA DFlash2 drafts. The Glimmer draft has five
  SWA layers but lacks the `dflash.hyper_connection.count` metadata that
  previously gated this path. The all-SWA DFlash2 enable is **opt-in** with
  `LLAMA_DFLASH_SWA_BOUND=1`; `=0` disables all pruning. It is not enabled by
  default after the P40 A/B below. The existing hyper-connection DFlash path
  is unchanged.

### P40 A/B

`llama-server`, Muse-Glimmer-1.5-30B UD-Q4_K_XL + DFlash2 Q4_K_M + Q8_0
mmproj (`--no-mmproj-offload`), `-ngl 99 -ngld 99 -fa on -np 1 -c 16384`,
q8_0 KV (main and draft), prompt 4,953 tokens, greedy, `n_predict=128`,
`cache_prompt=false`, `--load-mode none`, `--cache-ram 8192`. Each ABBA block
was baseline → candidate → candidate → baseline; the 32-token full-prompt
warmup and a small warmup were discarded. Single measured request per block.
GPU clocks stayed at 1531 MHz SM, temperature 66–71 °C, power 66–69 W.

**n-max 3 / n-ubatch 128** (the PR #35740 geometry; candidate has #35740
only, pruning disabled):

| config | pp tok/s | tg tok/s |
|---|---:|---:|
| baseline runs | 148.42, 151.96 (avg 150.19) | 31.65, 31.61 (avg 31.63) |
| candidate runs | 148.01, 152.75 (avg 150.38) | 31.98, 31.69 (avg 31.84) |

Decode **+0.65%**, prefill flat (+0.13%, noise). This is far smaller than
the PR’s RTX 3090 result but positive on the P40.

**Draft-depth tuning is much larger than the PR itself:** the baseline at
`--spec-draft-n-max 7` (default draft ubatch) averaged **27.87 t/s** in its
ABBA block, versus **31.63 t/s** at `n-max 3 --spec-draft-n-ubatch 128`
(**+13.5% decode**). The current Glimmer start scripts use `n-max 7`.

At `n-max 7`, the optional flags did not help this 4,953-token prompt:
`--spec-draft-full-block` was 27.90 t/s vs 27.95 t/s default; `p-min 0.7`
was 27.90 t/s with acceptance 89/92 vs 101/175 (fewer draft tokens, no net
speedup). Full-block remains worth testing at much longer context; its PR
reported gains at 64K and neutral at 16K.

The all-SWA `swa_bound` pruning ABBA block gave decode 27.97 t/s vs
27.87 baseline (+0.3%, noise) and prefill 147.72/151.70 vs 151.61/151.37
(no consistent gain; one low sample). It is therefore opt-in
(`LLAMA_DFLASH_SWA_BOUND=1`) until a final-prompt-aware or otherwise better
chunked-prefill implementation is tested. A default-server smoke test
confirmed the final binary no longer logs `SWA-bounded draft cache`.

## 2026-12-26 update — Qwen4 900K on the P40

The current Qwen4-35B-A3B Heretic script fits at 400K with q8_0 K/V (23,008 MiB
used). q8_0 at 900K cannot fit. Two things were tested:

### TurboQuant branch evaluation

TheTom/llama-cpp-turboquant PR #430 (TurboQuant on upstream 2026-12-07) was
fetched and built on Windows/P40. Out of the box it does **not** solve Qwen4 on the P40:

- Even q8_0 at 400K fails in its Qwen4 path because it lacks our Pascal QSA
  work and falls into a large compute-buffer allocation.
- TurboQuant's P40 flash-attention kernels are VEC-only and its `kv_rows`
  dispatch requires Turing MMA/vec. Qwen4 QSA passes K/V row lists; the
  branch's TILE kernel has no turbo KV decoder. It therefore rejects Qwen4
  turbo KV on sm_61 before allocating the 900K context.
  Integrating the branch as-is produced 209 conflict hunks and incompatible
  FA/fusion APIs. The KV codec and graph hooks were later integrated with
  P40 TILE turbo3/turbo4 support added (see below).

### Working P40 configuration (existing q4_0 KV)

The existing `q4_0` KV type works on the P40's native tile quant path. The
Pascal row-list TILE path was previously limited to pre-DP4A GPUs because the
sm_61 sparse-mask compaction path was faster up to 32K context. This change
enables the q4_0 and q8_0 TILE row-list path on sm_61 when the cache capacity
exceeds 32K, preserving the old path for short contexts:

- Qwen4 900K, q4_0 K/V for target and MTP draft (`-ctk/-ctv/-ctkd/-ctvd q4_0`),
  default `-b 2048 -ub 1024`, MTP n-max 3, same CPU PLE/token-embedding
  offloads: **ready**, **23,658 MiB used**, 918 MiB free; 16-token smoke
  generation **12.17 t/s**.
- Qwen4 400K, q8_0 K/V with the new row-list path: **22,220 MiB** (previously
  23,008 MiB); 16-token smoke **12.44 t/s** (previous path 12.12 t/s).
  The row-list fallback warnings are gone at both 400K and 900K.
- Without MTP, q4_0 900K loaded at 24,434 MiB / default batch. With the new
  path it loads at 23,658 MiB with MTP enabled.

Qwen4 script changes:

```
-c 900000
-ctk q4_0 -ctv q4_0 -ctkd q4_0 -ctvd q4_0
```

Keep the existing `-b 2048 -ub 1024`, MTP, PLE/token-embedding CPU offloads,
and the rest of the script. q4_0 is 4.5 bits/value vs q8_0's 8.5; quality
comparison is in update 2 below.

## 2026-12-26 update 2 — TurboQuant KV integration

TurboQuant KV types are integrated into master on top of the P40 q4_0
row-list change:

- GGML turbo KV block types and CPU codec, CUDA convert/set-rows/cpy paths,
  and the Turbo WHT op (CPU implementation plus CUDA dispatch).
- llama graph forward WHT on Q and inverse WHT on the attention output when
  the K/V cache is turbo (the optional InnerQ scale is not enabled).
- Indexer cache falls back to q8_0 when K is turbo because GET_ROWS has no
  turbo KV kernel.
- qwen4exp's Pascal row-list TILE path now has native turbo3/turbo4 KV
  dequantization for head dims 128 and 256. The four TILE instances
  (`turbo3/turbo4` × `D=128/256`) are compiled explicitly.
- `SET_ROWS`/`CPY` support checks accept turbo3/turbo4.
- Two validation fixes: model-level Hadamard self-rotation is skipped for turbo
  KV types (otherwise Qwen4's automatic quantized-cache rotation is applied on
  top of TurboQuant's own WHT), and TILE's per-block element count `K_ne` now
  recognizes turbo's 128-value blocks instead of falling back to 2.

Scope: this is the KV codec path. TQ weight quantization types, KV streaming,
MoE cache, and non-CPU/CUDA backends were excluded. `turbo2`, `turbo5`, and
`turbo6` are still accepted by GGML but only turbo3/turbo4 are wired to the
P40 TILE path.

P40 results with the integrated build (Qwen4-35B-A3B Heretic, `-c 900000`,
`-b 2048 -ub 1024`, MTP n-max 3, same PLE/token-embedding CPU offloads):

| KV config | VRAM used | 16-token smoke |
|---|---:|---:|
| q8_0, 400K (regression) | 22,238 MiB | 14.38 t/s |
| q4_0 target + q4_0 MTP KV, 900K | 23,676 MiB | 14.30 t/s |
| **turbo3 target + turbo3 MTP KV, 900K** | **23,197 MiB** | **3.08 t/s** |
| turbo4 target + turbo4 MTP KV, 900K, `output.weight` also on CPU | 23,946 MiB | 2.63 t/s |

Turbo3 fits at 900K with MTP and no extra offload beyond the existing
PLE/token-embedding ones. Turbo4 needs `output.weight` on CPU as well.
The indexer cache logs the expected q8_0 fallback for both.

Quality check (`llama-perplexity`, fixed 4K-context corpus, 4 chunks):

| KV config | PPL |
|---|---:|
| q8_0 | 5.7686 +/- 0.16286 |
| q4_0 | 5.7684 +/- 0.16286 |
| turbo3 | 5.7839 +/- 0.16301 |
| turbo4 | 5.7730 +/- 0.16311 |
| q8_0 K + turbo4 V | 5.7592 +/- 0.16236 |
| q8_0 K + turbo3 V | 5.7742 +/- 0.16277 |
| turbo4 K + q8_0 V | 5.7840 +/- 0.16386 |

The mixed-cache tests were useful diagnostics: before the TILE block-size
fix, both-turbo PPL was ~14.5 while mixed caches were ~5.77, pointing at the
TILE turbo decoder rather than TurboQuant's precision.

Validation on the integrated build:

- `test-llama-archs -a qwen4exp -b CUDA0`: pass, NMSE 2.51e-07, mixed batch OK.
- `test-backend-ops -b CUDA0 -o FLASH_ATTN_EXT`: 4792/4792 tests passed (rechecked after final fixes below).
- Generation smoke tests succeeded for q8_0, q4_0, turbo3, and turbo4.

TurboQuant did not improve P40 speed: turbo3/turbo4 TILE KV is slower than
q4_0 on this 16-token smoke, although it fits at 900K and 4K-context PPL is
within ~0.3% of q4_0/q8_0. Longer-context quality (900K retrieval/needle) has
not yet been measured. Use turbo3 for the 900K TurboQuant mode:

```
-c 900000
-ctk turbo3 -ctv turbo3 -ctkd turbo3 -ctvd turbo3
```

## 2026-12-26 update 3 — TurboQuant P40 decode speed

The update-2 batch recommendation (`-b 2048 -ub 1024`) is superseded for
TurboQuant at 900K. Two changes speed up the P40 TILE path:

- The turbo3/turbo4 TILE loaders now live in `fattn-tile-turbo.cuh`, included
  only by the four turbo template-instance files. The P40 float loader
  precomputes the scaled centroids once per 128-value block and decodes eight
  values from one batched byte read. turbo4 uses the antisymmetric 8-entry
  centroid table (`idx & 8` chooses sign); turbo3 uses its normal 8-entry
  table. A half-precision table was tested and was neutral (10.45 vs 10.37
  t/s), so the float table was kept. `ptxas` reports 0 stack frame and 0
  spills for the turbo4 instance.
- Use `-b 512 -ub 256`: this also makes turbo4 fit with `output.weight` on GPU
  (no extra CPU offload), which is worth ~2x on its own.

64-token greedy decode after model load (`prompt=Hello`, MTP n-max 3,
same PLE/token-embedding CPU offloads; the 1-token-prompt prefill number is
not used for comparisons):

| KV / build | b / ub | VRAM used | decode |
|---|---:|---:|---:|
| turbo3, before loader optimization | 2048 / 1024 | 23,197 MiB | 9.63 t/s |
| turbo3, optimized loader | 2048 / 1024 | 23,199 MiB | 20.98 t/s |
| turbo3, optimized | 1024 / 512 | 22,450 MiB | 22.28 t/s |
| turbo3, optimized | 512 / 256 | 22,296 MiB | 23.17 t/s |
| turbo4, optimized | 1024 / 512 | 23,660 MiB | 23.03 t/s |
| turbo4, optimized | 2048 / 512 | 23,692 MiB | 23.42 t/s |
| **turbo4, optimized** | **512 / 256** | **23,506 MiB** | **23.74 t/s** |
| q4_0, same batch settings | 512 / 256 | 22,764 MiB | 27.40 t/s |

Turbo3 is 2.2x faster than before on the same batch settings and
turbo3/turbo4 now reach 85-87% of q4_0 decode on the P40. Turbo4 at
`-b 1024 -ub 1024` failed during the first request (24,379 MiB used, too
little free VRAM), so keep ubatch at 512 or lower.

Quality is unchanged: 4K fixed-corpus PPL turbo3 5.7878 +/- 0.16304,
turbo4 5.7730 +/- 0.16311. `test-llama-archs -a qwen4exp -b CUDA0` passes
with NMSE 2.21e-07.

Recommended TurboQuant 900K flags now:

```
-c 900000 -b 512 -ub 256 -fa on
-ctk turbo4 -ctv turbo4 -ctkd turbo4 -ctvd turbo4
-ot "(per_layer_token_embd|token_embd\.weight)=CPU"
```

### Bank-conflict-free follow-up

The contiguous per-lane loader mapped each lane's columns to the same shared
memory bank (up to 32-way conflicts for the V tile). For the active decode
geometries (`tpr=8`/`tpr=16`, D=256) the loader now uses interleaved chunks
with a per-row/block store-order rotation that spreads each warp's stores over
all 32 banks. The scaled-centroid table is still computed once per 128-value
block.

ABBA on turbo4 900K, b512/ub256: old loader 20.529 / 20.605 t/s (mean 20.57),
bank-free loader 20.953 / 20.924 t/s (mean 20.94), about **+1.8%**. An earlier
tpr8-only block gave +1.5%. PPL is unchanged (turbo3 5.7878, turbo4 5.7730).
A tpr32 variant was tested and rejected because it moved turbo4 PPL to 5.7889;
the tpr32 path remains on the original mapping.

## 2026-12-26 update 4 — model-specific PR trials

### Qwen4: prompt row-list group size 2 (PR #34959)

Ported the Qwen4 `sel_group` change: prompts share one QSA K/V row list per
two tokens instead of eight; decode keeps one list per token. `LLAMA_KV_ROWS_GROUP`
still overrides the group size for A/B testing.

- 4,398-token prompt, q4_0 KV, b512/ub256, 900K cache, after forcing the CMake
  unity object to rebuild: group 8 = 45.349 t/s prefill, group 2 = 51.911 t/s
  (+14.5%). Decode output and acceptance are unchanged.
- 4K fixed-corpus PPL after the change (rebuilt binary): turbo4 5.7730 (unchanged).
- New default: group 2. `LLAMA_KV_ROWS_GROUP=8` restores the old grouping.
- Earlier update-4 numbers (41-43 t/s, about +1%) were measured against a stale
  `llama.dll` because the MSVC unity dependency did not notice the included
  `qwen4exp.cpp` edit; those numbers are superseded by the rebuilt result above.

### Glimmer 1.5 / DFlash2: send cap 3 (Unsloth PR #905)

Ported `LLAMA_DFLASH2_SEND_MAX`: the drafter still evaluates the full block but
hands the target at most N tokens. The default is now `3` when
`--spec-draft-n-max > 3`; `LLAMA_DFLASH2_SEND_MAX=0` disables the cap.

- Glimmer 1.5 30B, DFlash2, 4,953-token prompt, -Predict 128, n-max 7:
  baseline 27.80 -> 28.16 t/s in the first A/B;
  ABBA baseline 27.54 / 27.87 (mean 27.705), capped 28.07 / 27.83 (mean 27.95), +0.9%.
- Capped draft count 87/118 vs uncapped 101/175; the first 80 output characters match.
- Default verification run logged the cap and measured 28.06 t/s, draft 87/118.

### Dory2.0: redundant CONT removal (shan18 PR #3) — enabled

The one-file change applies cleanly and is enabled by default. After forcing
the unity object to rebuild, P40 ABBA (IQ2_S/Q4_K_M path, tg64) is old
27.54 / 27.59 t/s vs new 27.83 / 27.91 t/s, about +1.1%. It removes 224 CONT
dispatches per token, is output-identical and costs no memory. The earlier
neutral P40 numbers were from the same stale-unity problem and are superseded.

### DFlash2 conv fusion (Unsloth PR #682)

Ported the CPU grouped-conv kernel, CUDA internal op and DFlash2 graph hook.
The switch is now on by default; `LLAMA_DFLASH2_CONV_FUSE=0` disables it.

- Glimmer 1.5 30B + DFlash2, 4,953-token prompt, 128-token reply, n-max 7:
  ABBA off mean 27.651 t/s vs fused mean 27.787 t/s (+0.49%);
  default-on verification: off mean 27.89 t/s vs default mean 27.98 t/s (+0.3%).
  All four config runs of the second test overlapped in draft count and
  acceptance (86/120); the gain is small but positive in both ABBA sets.
- The fused path was confirmed active: all three tensors are F32 and the CUDA
  internal op is selected; graph nodes are reduced from nine ops per conv to one.

### DFlash2 probability chain cut (Unsloth PR #988) — opt-in only

Ported `common/draft-chain-cut.h` and the DFlash2 `LLAMA_DFLASH2_P_CUM` rule.
P40 Glimmer 1.5 ABBA (4,953-token prompt, 128-token reply, n-max 7,
`LLAMA_DFLASH2_P_CUM=1:1e-6,3:0.4`): baseline mean 28.07 t/s, P_CUM mean
28.12 t/s (+0.17%, neutral within noise); draft counts 86/120 vs 85/103.
The PR author measured +5.5% average on RTX 3090 and neutral on RTX 4090.
Since it is neutral here it stays off by default; the env setting enables it.

### DFlash2 restricted draft head (Unsloth PR #683) — opt-in only, P40 regression

Ported the zero-copy contiguous head views, frequent-token subset selection,
anchor skip, fast head/selector builder, context override API and per-sequence
prompt/generation fallback. It is off by default; `LLAMA_DFLASH2_HEAD_VIEW=1`
enables it.

- Glimmer 1.5 ABBA (4,953-token prompt cache hit, 128-token replies, n-max 7,
  `LLAMA_DFLASH2_HEAD_VIEW=0` vs `1`): baseline mean 27.833 t/s, restricted
  head mean 27.426 t/s, -1.46%. Draft counts 86/120 vs 85/123;
  the first 80 output characters match.
- The path was active (draft counts and acceptance changed); the P40 loses
  because the target verification cost remains and acceptance slipped slightly.
- PR author measured +3.1-3.5% decode on Qwen4/RTX 5070 Ti, but that did not
  transfer to our Glimmer/P40 setup. Keep opt-in only.

### Qwen4 delta-net pending gathers (Unsloth PR #982) — opt-in, P40 neutral

Ported `LLAMA_RS_PENDING_FIRST` and `GGML_CUDA_GET_ROWS_JOIN`, the one-kernel
join in getrows.cu/fusion.cu, the `build_rs_pending_first` delta-net hook and
the Qwen4/qwen35/qwen3next call sites. Added the small stream-context
`fork_at` helper. Both env switches must be set to enable it:
`LLAMA_RS_PENDING_FIRST=1` and `GGML_CUDA_GET_ROWS_JOIN=1`.

- P40 Qwen4, q4_0 KV, 900K cache, b512/ub256, warmed ABBA with 64-token runs:
  off mean 34.65 vs on 35.28 t/s (+1.8%) in one pair, then off 34.59 vs on
  33.45 t/s (-3.3%) in the repeat (large GPU clock noise).
- Warm 256-token runs: off mean 29.185 vs on 29.284 t/s (+0.34%). All runs
  overall are neutral within noise; no default enable. The PR author's ~4%
  gain was measured together with #981 on an RTX 4090, not #982 alone on P40.

### Qwen4 QSA step fusion (Unsloth PR #1008) — enabled by default

Ported `qsa-step.cu` / `qsa-step.cuh` and its fusion hooks
(`GGML_CUDA_QSA_INDEX_STEP`, `GGML_CUDA_QSA_STEP_SELECT`). Both switches are
now **on by default**; setting either env var to 0 disables it.

- P40 Qwen4, q4_0 KV, 900K cache, b512/ub256, 2,828-token prompt, warmed ABBA
  (three off runs vs three on runs): off decode mean 11.708 t/s, on 11.959 t/s
  (+2.1%); prompt mean 59.56 vs 60.28 t/s (+1.2%). Output prefixes match.
- The first ABBA pair gave off 11.50/11.89 vs on 11.97/12.08 t/s; the
  default-on pair gave off 11.74 vs default 11.83. Consistent positive.

The remaining Qwen4 Unsloth PRs (#1040/#981/#985/#986) are still non-standalone:
#1040 needs the Unsloth compact-indexer range-mask path; #981/#985 need
`dsv4_hc_pre_scaled`, `q8_1_once` and `src1_cache` infrastructure absent from
our base; #986 needs the pre-existing `moe_tail` match infrastructure (its
patch rejects). These are part of a large Unsloth-only stack (~700 changed
files), not small backports. DFlash2 send-cap (#905), conv-fusion (#682),
opt-in chain-cut (#988), opt-in restricted head (#683), opt-in Qwen4 gather-join
(#982) and enabled Qwen4 QSA step fusion (#1008) are included above.

## 2026-12-27 update 5 — Unsloth-stack P40 measurements

The full merge of Unsloth's `pin-set3-qsarange` branch into our master is not
practical (conflicts across common/arg.cpp, common.h, fit, speculative, ggml.h,
allocator/backend and many other files). With user approval I instead built
`refs/unsloth/pin-set3-qsarange` in a separate worktree/branch and measured the
remaining Qwen4 switches there on the P40. Build-only compatibility edits on
that branch: remove the compute_70-only `__grid_constant__` on u4_mats (sm_61)
and rewrite a peg-parser.h overload that hit an MSVC 2019 ICE.

Qwen4-35B-A3B, q4_0 KV, 900K cache, b512/ub256, warmed ABBA:

- **#981 + #985 HC fusion** (`GGML_CUDA_HC_STEP_FUSE`, `GGML_CUDA_Q8_1_ONCE`,
  `GGML_CUDA_HC_PRE_FINE`), short decode 128 tokens:
  off 59.702/59.760, on 60.490/60.448 t/s, mean **+1.24%**.
- **#986 MoE tail** (`GGML_CUDA_MOE_STEP_TAIL=1`): off 59.647/59.831,
  on 60.006/59.921 t/s, mean **+0.38%**.
- **#982 pending gather join** (`LLAMA_RS_PENDING_FIRST=1`,
  `GGML_CUDA_GET_ROWS_JOIN=1`): off 59.777/59.613, on 60.188/60.238 t/s,
  mean **+0.87%**.
- All six small-kernel switches together: off 56.86/59.84, on 60.97/60.99 t/s;
  the first off run was cold (warm-up 4.1 vs ~16 t/s later), so the raw mean is
  +4.5%, warm-pair estimate ~+1.9%. Outputs matched.
- **#1040 prompt range** (`LLAMA_QSA_PROMPT_RANGE=1`), 2,828-token prompt:
  warmed prompt off 136.24/134.81 vs on 131.19/133.79/136.45 t/s; decode
  neutral. No clear P40 win at this shallower prompt (the PR's larger gains
  were reported at 32K-60K).

These are measurements on the Unsloth stack, not enabled in our main fork.
Our fork remains on commit f9df724c0 with #1008 enabled by default and #982
opt-in.

## update 6 - NevermindNilas/glimmer-turbo review (PR target glimmer-turbo 109555b1c7768ebc97f8bb292c87b97141e7e820)
- Upstream claim: 1.7-2.1x on RTX 3090 (Muse Glimmer 1.5 30B INT4 + DFlash2, q8_0 KV). Its installer rejects compute capability < 8.0; the main weight path uses GPU INT4 tensor-core instructions unavailable on Pascal sm_61/P40.
- Reviewed all six patches (turbo, w8-attn, mask-free-attn, chat-cache, multi-slot, prompt-bits): target upstream e922afc6e, do not apply to our integrated tree; none can be applied directly.
- Portable component: the DFlash2 draft-tree algorithm was already imported into our integrated Unsloth stack (common/spec-tree.* carries the glimmer-turbo MIT attribution). We ported glimmer-turbo's newer optional 4th growth threshold (16K..128K context interpolation, grow_128k; default disabled) and enabled the measured tree default LLAMA_SPEC_TREE_N=32 (env 0 disables) with grow 0.01,0.5,0.8.
- P40 Glimmer 1.5 UD-Q4_K_XL, DFlash2 q8_0 KV, 4953-token prompt, b512/ub256, 128 generated tokens, DraftNMax7, integration build: tree off 26.58-26.61 t/s (draft 100/183); tree on 27.32-27.40 t/s (draft 100/413). Gain +2.7% to +3.1%, not 2x.
- Why not 2x on P40: INT4 tensor-core weight kernels (compute >=8.0), smallops/mask-free and w8-attn 3090-specific fast paths cannot run on sm_61. GLIMMER_CHAT_CACHE/multi-slot help server caching/concurrency, not decode throughput; prompt-bits changes accuracy and uses U4 path. No hardware port pursued.
- No quality regression in this test; output comparison/draft acceptance counts unchanged in structure aside from the tree's more drafted nodes.

## update 7 - Pascal repository audit and accidental P40 regression restoration
Audited: madsteph74/pascallama.cpp, joris-sta/llama-cpp-pascal, s1mply-parad0x1cal/llama-cpp-sm61-optimizations, TheTom/llama-cpp-turboquant, ajsnet/llama-pascal.
- pascallama: patch not previously included. Ported all-J=96 Pascal DP4A MMQ config to scratch pascallama-wt and measured on P40 Qwen4 IQ3_S, llama-bench q4_0 KV: baseline pp512 670.78 t/s vs variant 638.38 (-4.8% at ub256), ub512 prefill 867.01 vs 802.76 (-7.41%), ub128 452.23 vs 424.07 (-6.23%), tg128 neutral (~47 t/s), PPL identical 4.7353+/-0.10097. Vecdot unroll pragmas already present. NOT ADOPTED (regression).
- s1mply-parad0x1cal/sm61-opt: audit found Unsloth merge (24d08cdf9) had accidentally overwritten four P40 paths from our first-parent history (fattn-vec.cuh DP4A branch, fattn.cu routing/sparse ncols 2/4, fusion.cu dense sm61 fusion, mmq.cuh y1 prefetch). Also restored updated v4 fattn-dp4a-sm61.cuh and made Unsloth fattn_vec_q bypass eligible P40 calls. Runtime opt-outs GGML_CUDA_FA_DP4A=0 and GGML_CUDA_SM61_FUSION=0 (default-on). Validation: build exit 0; 32K MTP q4_0/turbo4 smokes pass (tg 52.46 / 49.33 t/s); fusion A/B same binary Qwen4 q4_0: 32K MTP 46.49 -> 52.46 t/s (+12.8%, identical acceptance 0.45912 and text), 900K no-MTP 33.16 -> 39.82 t/s (+20%, same text). FA DP4A small positive/noisy (32K 51.70 -> 52.46; 900K 38.79 -> 39.82), kept on. Optional v4 guards and IQ3_S tile lop3 unpacker not ported.
- 900K+MTP q4_0 draft-context OOM (919.86 MiB compute pp alloc) was reproduced on pristine 24027b7aa baseline; pre-existing, not caused by restoration. 900K no-MTP q4_0 smoke passes after restoration (39.82 t/s).
- joris-sta: built on spiritbuun/buun VBR/Bonsai fork, different Turbo3 32-value block layout/IDs (ours 128-value from TheTom PR430). Native turbo3 FA duplicate/incompatible, PTQ1 tied to ternary weights, kv-q8 pinning tied to buun VBR, server retention buun-only. Only new portable unproven idea is sm61 GDN chunk-WY prefill kernel; not ported. No cherry-pick.
- TheTom/llama-cpp-turboquant: our KV stack came from open PR430 already; newer mainline only has MLA/zero-layer kv cache type guards and Metal fix, no P40 speedup. KV streaming is excluded for non-SWA Qwen4exp hybrid indexer and not a drop-in; TQ weight types/ConvRot experimental or no Pascal gain. Nothing ported.
- ajsnet/llama-pascal: unpatched upstream build/release pipeline only; no optimizations.

## update 8 - upstream open-PR validation (2026-12-28)
- Upstream master 30 commits ahead of common base 5ddea817b; notable merged: #35989 Qwen4 PLE conv multi-user prefill fix (requires PLE on CUDA; our -ot PLE CPU config unaffected), #36042 nvcc<=12.6 pragma unroll workaround (not yet audited), #36068 MMVQ config refactor (no intended perf change; conflict hazard), #33975 opt-in BF16 activations, #36014 skinny matmul, #32458 sampling top-k fast path.
- #27721 CUDA graphs on Pascal (one-line gate VOLTA -> DP4A): implemented, built, and rejected on P40. Same-binary A/B Qwen4 q4_0: 32K MTP 44.39 (graphs ON) vs 48.00 OFF (-7.5%); 900K no-MTP 20.92 vs 27.39 (-23.6%); Glimmer 16K q8_0 tree +0.9% noise/no gain. Outputs and acceptance same, no CUDA errors. Reverted; gate back to VOLTA.
- #35228 Q4_K rows_per_block=4 for ncols_dst=1 on Pascal DP4A: KEPT in mmvq.cu calc_rows_per_block. Glimmer Q4_K_XL llama-bench (-p256 -n128 -b512 -ub128 -fa on -ctk/-ctv f16 -t4 -r2): baseline 16.57+/-0.16 vs variant 16.93+/-0.00 t/s (+2.2%) pair1; baseline 16.33+/-0.51 vs 16.93+/-0.09 (+3.7%) pair2. Third reversed pair noisy/outlier. pp256 +2.3% (noise).
- DFlash upstream PRs: #33537 partial applied (dflash/lilicorr/DSV4/MistralLarge4 output slicing; DSpark hunk skipped due divergence) — Glimmer 16K q8_0 tree default tg baseline 27.06/27.28 vs variant 27.25 repeat (initial 24.50 was noise); VRAM 17104 -> 17066 MiB (-38 MiB); Qwen4 32K q4_0 50.71 -> 51.19, turbo4 58.31 -> 61.65; 900K q4_0/turbo4 MTP OOM 919.86MiB unchanged. #35503 restored/adapted full-block geometry (--spec-draft-full-block, charlie env LLAMA_ARG_SPEC_DRAFT_FULL_BLOCK): Glimmer 16K q8_0 tree 27.15 default -> 31.64 t/s (+16.5%), draft acceptance 100/413 -> 104/337, identical output sha, same VRAM; combined build smoke 30.58 t/s. #35918 selector top-k on lm-head device applied (no single-GPU effect). #35740 skipped: our sched_slots/sched_select already gives graph reuse (53 reused/0 reallocs).
- QSA open PRs: #33873 already present as LLAMA_QSA_ALLFIT_BYPASS default-on all-fit bypass (03feee5e52); short-context toggle test: allfit ON tg ~77.9 vs OFF 75.97 (noisy, text identical). #33993 applied: 4-head small-batch tile kernel; under indexer-active short-context MTP verify (batch4) tg 75.97 -> 77.36 (+1.8%, text identical), pp flat; at 32K with lanes kernel already covering, avg tg +0.07% / pp +0.3% = neutral. #28699 skipped: targets obsolete old set_input_qsa/build_qsa_top_k API, incompatible with current k-pool indexer; would be a rewrite.
- Combined build after cherry-pick succeeded with clean non-CUDA objects (214/214); Qwen4 32K q4_0 MTP smoke 54.83 t/s, Glimmer full-block smoke 30.58 t/s. Build gotcha: MSVC header dependency tracking broken on Spanish VS; force-clean non-CUDA .obj after header changes (and restore exports.def.objs lists if deleted).
