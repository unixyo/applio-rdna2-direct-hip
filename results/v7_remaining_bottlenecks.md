# v7 remaining bottlenecks — read-only assessment

Date: 2026-11-27. Analysis by the dW/kernel subagent. No GPU job, build, or source change was performed for this assessment.

## Decision

No newly identified, short, numerically conservative kernel change has evidence for another 15–20 ms/step. The current parent-reported tuned result is 6.680 s/epoch. At 31 steps/epoch, reaching 6.000 requires 21.935 ms/step more. The final two MPD stages remain the largest useful mathematical target, but their combined cost must not be assigned to the stride-1 stage alone.

The parent is already implementing/validating shape-specific Tunable GEMMs. N-split passed its micro correctness gate and improved two forward shapes, but the fixed Tunable route was faster; do not add it to production. Previously tried implicit GEMM, packed-X, padding, layout, C64/C128 multi-r dW, and C++ dispatch should not be proposed again as untried opportunities.

## Evidence and accounting

Source: `results/applio_train_ab/v7_fourflags_profile_20261127/profile_hip/profile_rows.json`, SHA256 `0c350d727135995e642237127ad2e2d4d3ae0c5257ae608d584fb1e8e6c3224f`, 4,895 rows covering 5 profiled steps. Time below is device time divided by 5. These are the earlier four-flag profile, not a fresh profile of the 6.680 s result.

| GEMM family | Calls/step | ms/step |
|---|---:|---:|
| MPD CI1024/CO1024 K5 S1 forward | 28 | 13.152341 |
| Same stage dX | 24 | 8.074835 |
| Same stage dW | 16 | 5.993581 |
| MPD CI512/CO1024 K5 S3 forward | 32 | 7.362027 |
| Same stage dX | 24 | 4.580701 |
| Same stage dW | 16 | 3.108014 |

The S1 sum is **27.220757 ms/step**; both stages sum to **42.271499 ms/step**. Q11 forward already uses native Winograd and is excluded from the direct-GEMM S1 forward row. Backward operator rows merge these two stages because their output gradient shapes coincide, so their inclusive operator totals cannot isolate the S1 stage.

The profile's Cijk kernel family totals 76.021232 ms/step across 898 calls. Large GEMM geometry/algorithm selection remains the most plausible broad portfolio of improvements. The parent already found K1 C192/T148 dW 0.10065→0.02598 ms, whose 11.6 calls/step imply about 0.866 ms/step. Do not report that as a new candidate.

## MPD F(2,5), distinct from small-channel ResBlocks

For height H, period Q, and batch B, the transform has Nw = B*Q*ceil(H/2) columns. The dense GEMM multiplication ratio is

`6*ceil(H/2)/(5*H)`.

Thus the nominal 40% saving is exact only at even H.

| Period Q | H | Multiplication reduction |
|---:|---:|---:|
| 2 | 80 | 40.000% |
| 3 | 53 | 38.868% |
| 5 | 32 | 40.000% |
| 7 | 23 | 37.391% |
| 11 | 15 | 36.000% |
| 17 | 10 | 40.000% |
| 23 | 7 | 31.429% |
| 37 | 5 | 28.000% |

Applying these factors to the earlier GEMM times gives an **equal-throughput, zero-transform-cost estimate**, not a hardware upper bound:

| S1 direction | Hypothetical GEMM time saved, ms/step |
|---|---:|
| Forward | 4.736347 |
| dX | 2.931457 |
| dW | 2.182800 |
| Total | **9.850604** |

Q7 and Q23 share N=1288 and the same aggregated GEMM row; this estimate divides that row equally between their equal call counts. A direction with better or worse achieved throughput can differ from this model. The new Tunable baseline reduces the headroom further. Removing old transforms can add savings, while new transforms and launches subtract them; neither effect is assumed free in a deployment decision.

Applying 40% to the S3 stage is invalid. A possible polyphase decomposition produces two length-2 filters and one length-1 filter. Using F(2,2) for the two length-2 phases reduces 10 products per two outputs to 8, only 20% before edge/transform costs. That gives about 3.01 ms/step on the old 15.050742 ms/step S3 GEMMs under the same optimistic throughput assumption, and needs a separate implementation. It does not supply the missing 21.94 ms by itself.

### FP16 transform risk

For the parent's standard interpolation points {0, ±1, ±2, infinity}, with transformed inputs/weights rounded to half and output transform evaluated in high precision, the per-component variance products ||B_q||²||G_q||² are:

`[2.625, 4.722222, 4.722222, 5.920139, 5.920139, 42]`.

Weighted by the two output rows of A, their sums are 23.909722 and 98.805556. Thus the second output is especially exposed to cancellation and intermediate rounding. Per-component reciprocal row scaling of B and G does not change these norm products; power-of-two rescaling can address range but cannot remove this conditioning.

A CPU-only stochastic arithmetic screen used 512 independent tiles, 256 channels, Gaussian inputs, Gaussian weights scaled by 1/sqrt(5*256), and half-rounded source operands. B/G transforms were rounded to half; the dot products and inverse transform used double accumulation, making this an optimistic screen rather than a hardware result:

| Transform | NRMSE versus direct convolution of the same half operands |
|---|---:|
| Standard points {0, ±1, ±2, infinity} | 0.00088897 |
| Balanced points {0, ±1/sqrt(2), ±sqrt(2), infinity} | 0.00062735 |

This is not a measured MPD network result, not a worst-case bound, and not a pass of the 0.0007 MPD gate. The current parent-reported raw MPD gate is already 0.000519144. Real activation correlations, parameter values, source conversion error, and repeated layers remain untested in the CPU screen. Storing GEMM products M in half before the inverse transform introduces another amplified rounding step; FP32 accumulation with half output does not avoid that step.

The balanced construction was sent to the corpus agent for an optional numerical-only screen. It is a mathematical possibility, not a production recommendation. If it fails the unchanged MPD/gradient gates, do not weaken those gates.

### Implementation costs

For CI=CO=1024 and Nw=640, the materialized transformed tensors are approximately:

- U (six transformed weights, half): 12.58 MB.
- V (six transformed activation planes, half): 7.86 MB.
- M (six GEMM products, float): 15.73 MB.

These are tensor sizes, not measured DRAM traffic. M must be written and read unless a fused implementation keeps enough work on chip. Six separate GEMMs introduce launches and smaller N/K shapes. A strided-batched implementation can expose all transform components together, but needs actual shape tuning; equal arithmetic throughput is not established. The weight transform can potentially be reused within an unchanged-weight phase, but D-step updates and separate real/fake/G-step gradient boundaries require explicit versioning and validation.

The targeted handbook/source search found no custom MPD F(2,5) implementation with a documented failed gate. The documented rejected solver84 trial is K3 backward-data, a different case. Existing native MIOpen Winograd on large MPD shapes is evidence that the algorithm family is already in use, not proof that a new custom transform will meet the current numerical gate.

## Other remaining families

| Family | Old profile ms/step | Meaning for another 15–20 ms target |
|---|---:|---|
| Existing dW128 + dW64 + dW32 | 9.822669 | Even zero cost is under target; measured C64/C128 multi-r regressed. |
| dW reduction | 0.890035 | Too small; cannot justify broad new work. |
| Native weight norm forward/backward | 3.480539 | Potential small fusion pool; shadow path already active separately. |
| Leaky-ReLU forward/backward | 4.510552 | Total-family elimination still under target, requires multiple producers/consumers. |
| Gradient norm | about 1.52 | Already foreach; do not repeat old item/sync diagnosis here. |
| Exact AdamW | 6.964010 | Already specialized; known FP32 rewrite was slower. |

There are real CPU synchronizations in trainer loss_gen_all.item() and scaler.get_scale(). The old handbook explicitly documents them as deferred work. This profile has two hipMemcpyWithStream calls and 81.731 ms of host wait per step, but that wait includes GPU computation; it is **not 81.731 ms of removable idle time**. Deferring logging-only lowest-loss updates and scale telemetry without touching optimizer/GradScaler decisions could improve enqueue overlap, but aggregate rows have no timeline gaps and give no defensible 15–20 ms saving. This would also require preserving exact loss-minimum step/tie/NaN semantics and telemetry. It is not a measured kernel candidate and should not extend this gate run on speculation.

## Recommended stop condition

Run the already prepared numerical Winograd screen, official verification, and requested ABBA gate. If the transform fails the unchanged numerical gate, retain the validated tuned path. No short additional kernel with an evidenced 15–20 ms/step opportunity was found in this analysis. Report the actual result and remaining gap honestly rather than treating a conditional arithmetic model as achieved speed.
