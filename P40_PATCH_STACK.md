# P40-optimized patch stack (branch `p40-optimized`)

This branch is upstream `ggml-org/llama.cpp` (base `edd2b708`, master snapshot
`3f463db4` + one OpenCL fix) with the Pascal sm_61 optimization stack from the
P40 llama.cpp optimization report applied via cherry-pick. All original commit
authors are preserved.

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

The pascallama port is additive rather than a blanket flatten (the modern CASE
matcher is an exact key on J and the host loop probes J=8..128): upstream's
conservative ladder stays, and the tile minimizer picks 96 only where it wins
subject to the runtime shared-memory check. Source: madsteph74/pascallama.cpp
`patches/001-pascal-mmq-dp4a.patch` (tested @ a0e6dc738, Oct 2026).

## Suggested launch flags (single P40, 24 GB)

```
llama-server --model model.gguf -ngl 99 -c 8192 --flash-attn
              -fa --mlock --no-mmap
# Qwen4 MoE with MTP: add --mtp 2 (or -md draft.gguf)
# Muse-Glimmer with SoloSpec: add --spec-type solospec --spec-draft-model solospec.gguf
```

Build: `cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=61 -DGGML_CUDA_FORCE_MMQ=ON -DGGML_CUDA_GRAPHS=ON`

## Verification status

- Every commit above applied cleanly (cherry-pick, no conflicts) onto `edd2b708`.
- NOT compiled and NOT benchmarked in this environment (no CUDA toolchain here):
  verify with `cmake --build` and `llama-bench` on the target machine, and A/B
  the J=96 table rows against upstream values before keeping them.
- Regression guards: run `test-backend-ops` after building; all PRs in the stack
  were zero-precision-loss (bit-identical) per their PR pages, except KV-cache
  quantization which is deliberately excluded.
- The GitHub workflow `.github/workflows/windows-cuda-sm61-release.yml` builds
  `llama-server` / `llama-cli` / `llama-bench` for Windows x64 CUDA 12.4 sm_61
  on every push and publishes them as a rolling release
  (`windows-cuda-sm61-latest`).

## Combined expectation vs unpatched upstream (single P40)

- Dense Q4_K 30B decode: x1.14-1.16 core stack; x1.83-1.98 with SoloSpec at
  good acceptance (~19-21 t/s, ~31-36 t/s effective from a ~17-18 t/s baseline).
- MoE (Qwen4-35B-A3B class): x1.25-1.40 over master+MTP; x1.56-1.85 vs a
  naive no-MTP launch.
- Prefill: x1.06-1.53 depending on the f16-layer/FA fraction of the graph.
