# v7 corpus and measurement findings

Date: 2026-11-27 KST. Scope: read-only corpus review plus narrow acceptance-gate fixes in `bench/`. This document does not change the v6/v6.2 historical reports or claim a measured v7 speedup.

## 1. Raw profile correction that changes the optimization budget

Primary source:

- `~/DevSpace/forgem/rdna2-hip-kernels/results/applio_train_ab/run_v6/profile_v6_b8/profile_rows.json`
- SHA-256: `609511464ee7cfd96056027ba9ed6869c4f5bd3fe433db352a183094afeebb6e`
- Read completely through bounded sequential byte ranges: 1,565,544 bytes, 5,130 JSON rows, 5 profiled steps.
- Historical summary: `results/v6_gpu_profile_summary.json`, SHA-256 `ee1c1691d5ef64afc52f7305a9670b0a7730b1b227e2ba9c3a14daabbe21c770`.

For the named-kernel totals below, select rows with `cpu_us == 0` and `gpu_us > 0`; aggregate matching kernel names; divide `gpu_us` by 5,000 to obtain milliseconds per step and `count` by 5 for calls per step. Do not sum these rows together with parent operator GPU totals.

| Named DirectHIP data transformation | ms/step |
|---|---:|
| `rdna2_batched_im2col_c1d_vec8` | 2.3149674 |
| `rdna2_batched_col2im_c1d_vec4` | 1.6603652 |
| `rdna2_batched_im2col_c2d_fast` | 1.9248104 |
| `rdna2_batched_col2im_c2d_fast` | 1.7775820 |
| `rdna2_transpose_cbn_to_bcn_vec` variants | 1.3460254 |
| `rdna2_transpose_bcn_to_cbn_vec` variants | 1.0763178 |
| **Named transform sum** | **10.1000682** |

The handoff's **28.86 ms/step “DirectHIP Im2Col/Col2Im/Misc” category cannot be treated as pure im2col/col2im traffic**. The six actual transform families total 10.10 ms/step. Eliminating them alone therefore cannot save 15–25 ms/step; such a gain must also improve GEMM/other execution. Existing MIOpen `Im2d2Col_v2` adds 2.9067016 ms/step outside the DirectHIP group.

Other direct readings:

| Family | calls/step | ms/step |
|---|---:|---:|
| rocBLAS/Tensile `Cijk*` aggregate | — | 70.5951716 |
| DirectHIP Conv1d dW 128×128×32 | 58 | 11.7960346 |
| DirectHIP Conv1d dW 64×64×64 | 18 | 3.2477784 |
| DirectHIP Conv1d dW 32×32×32 | 18 | 2.9093066 |
| DirectHIP dW reduce FP16 | 152 | 1.3827104 |
| DirectHIP bias grad BCL FP16 | 172 | 1.3898346 |
| weight_norm forward | 247 | 4.0987568 |
| weight_norm backward | 192 | 2.4435338 |
| float-to-half copy | 899 | 2.7064828 |
| half-to-float copy | 646 | 1.6792724 |
| Half LeakyReLU forward | 262 | 1.7628322 |
| Half LeakyReLU backward | 216 | 2.8584228 |

The literal kernel-row predicate above, excluding the `Optimizer.step#DirectHIPExactAdamW.step` parent annotation, sums to 187.0738360 ms/step. The historical summary says 189.10. This row file lacks explicit timeline/device event typing, so this discrepancy is **not** evidence for a newly measured wall-time gain or a precise revised CPU-gap number. A fresh trace is required to replace the historical timing decomposition.

Parent-operator readings (not additive with kernel totals):

- `_HybridConv2dKx1` with weight shape `[1024,1024,5,1]`: 8 period geometries × 4 calls/step, 15.6502620 ms/step.
- `_HybridConv2dKx1Backward` with output-gradient channel 1024: 8 shape rows × 6 calls/step, 24.2117214 ms/step. These shape-aggregated rows mix two discriminator layers.
- `aten::_weight_norm_interface` weight `[1024,1024,5,1]`: 16 calls/step, 1.8645182 ms/step; `[1024,512,5,1]`: 16 calls/step, 0.8111834 ms/step.
- `hipLaunchKernel`: 7,490 calls/step, 13.8040366 ms/step self CPU time; `aten::empty` + `aten::empty_strided`: 4,436 calls/step, 5.8572460 ms/step self CPU time. These are profiler readings and can overlap GPU execution.

Implication: combine actual convolution compute improvements with fewer dispatches/allocations. Weight_norm alone has a 6.54 ms GPU-time budget, and eliminating transform kernels alone has a 10.10 ms DirectHIP budget. The target needs approximately 35.87 ms/step relative to 7.112 s/epoch and 31 steps/epoch.

## 2. Corpus evidence and numerical boundaries

Sources inspected directly or through targeted content searches (not a claim to have read every file in full):

- `~/DevSpace/forgem/github-export/rdna2-gfx1030-ai-handbook/RDNA2_OP_CATALOG_KO.md`
- `.../PRO_TASK_V08_APPLIO_KO.md`, `.../PRO_TASK_V10_KO.md`, `.../REVIEW_V07_CLAUDE_KO.md`.
- `~/DevSpace/forgem/REPORT.md` and relevant inspection of `REPORT_PHASE2.md`. These master reports concern Strata; their unrelated optimization results are not Applio evidence.
- `~/.gemini/antigravity/brain/ea2a635c-9c10-4acc-baf1-21cc45fc5b54/rdna2_direct_hip_optimization_report.md` and `visual_ab_check.md`. The latter is image-model comparison evidence, not vocal-quality approval.

Prior external audit transcripts were read without calling any external model:

- Sol: `~/.gemini/antigravity/brain/ea2a635c-9c10-4acc-baf1-21cc45fc5b54/scratch/sol_audit.txt`, SHA-256 `dd715834c1577d2b4d852240766edd2c6807153470114e2523c032e60ba396f5`.
- Opus: corresponding `scratch/opus_audit.txt`, SHA-256 `2a01197edcda2468bf3169dd112e24735f11697aa1d4dcb5b26affa1aff40a1c`.

The audits describe pre-v6.2 defects; they must not be presented as unfixed v6.2 defects without checking current source/tests. Important constraints that remain relevant to new optimizations:

1. Sharing an FP16 weight-cast autograd node across D real/fake branches can change where dW accumulates and overflow. Preserve separate casts/FP32 gradient accumulation.
2. FP64-compute AdamW parity is parity with the explicit FP64 reference, not bit identity with native FP32 AdamW.
3. Grouped-conv LDS bounds, B=4/B=6 im2col vector alignment, and explicit return-code checks must survive new dispatches.
4. The older dW64 LDS layout was flagged for four-way bank conflicts; validate current indexing before claiming it is still present or fixed.
5. Old B-prime ResBlock fusion passed numerical/operator tests yet was held back on human vocal listening. Short ABBA results do not establish adoption-quality audio.
6. Keep MIOpen V4R1 forward and HIP WRW53 disabled for FP32 references and runtime tests. The old NORMAL-solver regressions were large numerical errors, not harmless speed fluctuations.
7. Previous DataLoader GPU queues slowed the real operating path substantially. Retain `APPLIO_WORKER_NO_GPU=1`; real `core.py train` remains the acceptance workload.

## 3. Acceptance-gate changes made in this branch

Only `bench/verify_v62_ops.py` and `bench/bench_applio_train_ab.py` were edited.

- MPD D-step raw, unrounded NRMSE now asserts finite and at most 0.0007. Previously it was only reported.
- MPD G-step asserts finite and remains separately reported. Historical native and HIP full-network G-step errors are both 0.004171; the 0.002 individual-convolution criterion is not a whole-network AMP criterion.
- Runtime fingerprints now cover **all 238 Git-tracked applio-lab files**, including symlink targets as Git content and pre-existing deletions. Before/after manifests are written into the summary.
- Recursive `src/` source hashes include HIP/C++ headers and include files, Python modules, and `build.sh`; existing binary and hook hashes remain.
- A successful save requires loading the actual final exported model on CPU before temporary-model cleanup, a nonempty finite tensor weight dictionary, matching epoch/step metadata, and a recorded SHA-256/size. CLI wall timing stops before this post-run validation.
- Nonfinite losses now fail the run. HIP arms also require the loaded C++ shim, nonzero hook hits, and reported HIP/C++/hook hashes equal to the run-start artifacts.
- AMP backoffs remain reported for explicit comparison; they are not incorrectly required to be zero.
- Existing exact AdamW, operator, B=4/B=6, and grouped-conv checks were not weakened.

CPU-only AST parsing and manifest validation passed: 238 tracked files, no missing files, 9 source-manifest entries at the check time. No GPU work was started by this reviewer. Actual saved-model validation is exercised by the next parent-managed training run.

## 4. Benchmark interpretation and microbenchmark review

- The formal ABBA A arm is **v1.0 B+native**, not v6.2. A same-machine v6.2 HIP baseline is needed to attribute additional v7 improvement.
- Steady time pools raw epochs 3–6 from the two runs per arm. 100-epoch minutes are extrapolation; 6-epoch CLI wall is separately measured.
- The harness inherits parent `APPLIO_HIP_*` flags. Record/sanitize experimental overrides when comparing baseline and candidate.
- `--only profile_hip` intentionally runs 4 epochs with profiling at step 95 for 5 steady steps.
- `bench_v7_dw.py`: same ctypes caller and shared input/workspace, complete launcher including reduction, baseline before/after each shape. Its shape-weighted saving is correctly labeled an estimate.
- `bench_v7_implicit.py`: candidate timing includes weight packing. Old paths allocate via C++ while the candidate has preallocated output/pack buffers; marginal launch-bound wins need integrated E2E confirmation. Its fixed baseline→variant order can favor warmed clocks; alternate the finalist with baseline if a small difference decides dispatch. Root job environment must supply MIOpen safety variables before this script imports PyTorch.
