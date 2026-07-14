# RMSNorm optimization evidence: v0 naive → v1 block reduction

## Scope

- Case: `[1024, 4096]`, FP16, `eps=1e-5`
- GPU: NVIDIA GeForce RTX 5070 Ti Laptop, compute capability 12.0
- PyTorch: 2.11.0+cu128
- Toolkit: CUDA 12.9
- Timer: CUDA Event, warm-up 20, 5 repeats × 100 samples
- Comparison: both operators loaded in one process, same input, alternating execution order

## Baseline and hypothesis

`candidates/rmsnorm/v0_naive/rmsnorm_cuda.cu` maps one CUDA thread to one row. That thread
serially reads all 4096 elements for the sum-of-squares reduction and then serially writes all
4096 normalized outputs. The design is correct but exposes only 1024 active threads and gives no
intra-row memory-level or thread-level parallelism.

Optimization hypothesis: distribute one row across a 256-thread block, accumulate FP16 input in
FP32 per thread, reduce partial sums in shared memory, then let the same block write the row with
coalesced column-strided access.

`candidates/rmsnorm/v1_block_reduce/rmsnorm_cuda.cu` implements this layout. Both versions retain
the same input checks, PyTorch stream semantics, FP32 accumulation, and output dtype.

## Correctness re-gate

Before timing, both versions were content-addressed, compiled/loaded, and fully re-gated against
the same FP32-accumulate PyTorch Reference. Their exact source snapshots were then archived with
hashes. Each candidate passed `24/24` correctness/contract cases including core `12/12`, both
representative `opcheck` cases, and CPU FP64 `gradcheck`.

## A/B result

Captured on 2026-07-13 by `mini-kv compare-candidates`:

| Candidate | P50 | P95 | Repeat-median robust CV |
| --- | ---: | ---: | ---: |
| `rmsnorm_v0_naive` | 1956.096 μs | 2632.922 μs | 0.086% |
| `rmsnorm_v1_block_reduce` | 18.016 μs | 32.642 μs | 0.000% |

- P50 speedup: **108.58×**
- P50 latency reduction: **99.08%**
- Quality gate: **valid** for both candidates
- Repeat-P95 robust CV: **1.23%** (v0), **0.70%** (v1)

Reproduce:

```bash
./scripts/compare_rmsnorm.sh
```

The comparison JSON stores all 500 raw samples per candidate, full correctness outputs, compile
results, build/source/environment hashes, archived sources, input seed and summary statistics under
`artifacts/comparisons/`.

`cuobjdump --dump-resource-usage` provides a static cross-check, while Nsight Compute reports the
runtime resource accounting below. The FP16 v0/v1 kernels use 30/34 registers per thread. The v1
source declares `256 × sizeof(float) = 1024` bytes for the reduction buffer; NCU separates this as
1024 bytes kernel-static shared memory plus 1024 bytes driver-reserved memory, for 2048 bytes total
per block. The v0 kernel has 0 bytes kernel-static and 1024 bytes driver-reserved memory. Therefore,
the 2 KiB total must not be described as a 2 KiB explicit reduction buffer.

## Nsight Compute evidence

Both reports were captured on 2026-07-13 with Nsight Compute 2025.2.1.0 (build 35987062). The
capture command selected `SpeedOfLight`, `MemoryWorkloadAnalysis`, `Occupancy`, and
`WarpStateStats`, skipped ten warm-up launches, captured one target launch, and used an exact
candidate-specific kernel filter.

| Metric | `v0_naive` | `v1_block_reduce` |
| --- | ---: | ---: |
| Grid / block | 4 / 256 | 1024 / 256 |
| Launched threads | 1,024 | 262,144 |
| Waves per SM | 0.01 | 3.71 |
| Achieved occupancy | 16.658% | 89.440% |
| Active warps per SM | 7.996 | 42.931 |
| Memory throughput | 9.315% | 63.729% |
| DRAM throughput | 1.209% | 55.019% |
| DRAM bandwidth | 4.110 GB/s | 186.728 GB/s |
| Compute (SM) throughput | 0.401% | 63.729% |
| Captured SM / DRAM clock | 944.752 MHz / 10.991 GHz | 807.185 MHz / 13.964 GHz |
| Warp cycles per issued instruction | 108.024 | 19.065 |
| Stall LG Throttle | 60.559 | 0.153 |
| Stall Long Scoreboard | 45.047 | 6.245 |
| Registers per thread (allocated) | 30 (32) | 34 (40) |
| Kernel-static / total shared memory | 0 / 1024 B | 1024 / 2048 B |

The v0 report directly flags that four blocks are too small to fill 46 SMs. Its theoretical
occupancy is 100%, but achieved occupancy is only 16.66%; register count and shared memory are not
the primary cause. Each warp also processes 32 different rows, so adjacent lanes touch FP16 values
8192 bytes apart at a fixed column. LG Throttle and Long Scoreboard account for nearly all of the
108.02-cycle issue interval, consistent with frequent, poorly exposed global-memory work and a
serial dependency chain.

The block-per-row layout increases the grid and launched threads by 256×. Adjacent lanes now access
adjacent columns, and the block cooperatively reduces 256 FP32 partial sums. Achieved occupancy rises
by 72.78 percentage points (5.37×), DRAM bandwidth rises by 45.44×, and LG Throttle falls from
60.56 to 0.15 cycles per issued instruction. Nsight Compute classifies the v1 Speed-of-Light state
as compute/memory **balanced**, not purely memory-bound. Its largest remaining stall is Long
Scoreboard at 6.25 cycles, or 32.8% of the 19.06-cycle issue interval; wider loads, less memory
traffic, or fusion are follow-up hypotheses, not measured improvements in this version.

L1/L2 hit rates fall rather than rise, so this report does not support a claim that cache hit rate
improved. The evidence supports a narrower conclusion: the new thread layout removes severe launch
underutilization, exposes parallelism, and changes the memory access pattern from row-strided lanes
to contiguous lanes.

## Evidence binding and reproduction

The accepted artifacts are:

- v0 profile ID: `20260713T095722_249408_rmsnorm_v0_naive`; report SHA-256
  `b162038a7299506169940132b56aa4ed8653a4790e14a7f1e9c9a33c28d8fd49`;
- v1 profile ID: `20260713T095734_398609_rmsnorm_v1_block_reduce`; report SHA-256
  `d8d3efc90e4866ec1b4fd1355b3baeecdda87734897aedae21f3abb116b55110`.

Each `profile.json` binds its Task Card, candidate manifest, archived sources, compiled `.so`, build
key, environment key, input and seed by SHA-256. Validation re-imported each report, parsed exactly
one target-kernel data row and 587 CSV columns. `compare-profiles` additionally verifies that the
profile candidates' build/source hashes and environment match the valid CUDA Event comparison.
The complete selected raw metrics and hashes are committed in
[`docs/evidence/rmsnorm_profile_comparison.json`](evidence/rmsnorm_profile_comparison.json).

Re-capture and compare with:

```bash
./scripts/profile_rmsnorm.sh candidates/rmsnorm/v0_naive
./scripts/profile_rmsnorm.sh candidates/rmsnorm/v1_block_reduce

python -m mini_kv compare-profiles \
  --before-profile artifacts/profiles/rmsnorm_v1/<v0-profile-id> \
  --after-profile artifacts/profiles/rmsnorm_v1/<v1-profile-id> \
  --benchmark-comparison artifacts/comparisons/rmsnorm_v1/<comparison-id>/comparison.json \
  --summary-output docs/evidence/rmsnorm_profile_comparison.json
```

The NCU durations (`6007.808 μs` and `62.880 μs`) come from multi-section metric replay. The two
captures also ran at different workload-dependent SM/DRAM clocks, so those durations are diagnostic
context only. The resume latency claim remains the same-input, alternating CUDA Event measurement:
`1956.096 → 18.016 μs`, or `108.58×`.
