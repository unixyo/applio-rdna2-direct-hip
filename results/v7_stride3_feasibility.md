# Stride-3 K5 MPD polyphase feasibility

Date: 2026-11-27

Status: mathematical feasibility only; no HIP implementation, build, or GPU experiment was performed for this candidate.
Scope: RVC 40k, batch 8, MPD Conv2d 512→1024, kernel (5,1), stride (3,1), padding (2,0). This is a continuation record for the current v7 optimization work, not a new implementation phase.

## Decision and budget

Two length-2 polyphase convolutions plus one length-1 product reproduce this stride-3 convolution exactly over real arithmetic. F(4,2) reduces channel products from 20 to 14 per complete four-output tile. Actual tail padding reduces that advantage, and Q=37 has no multiplication saving with the proposed schedule.

The existing four-flags profile contains 15.0507424 ms/step of GEMM time for this layer: forward 7.3620274, dX 4.5807008, dW 3.1080142. Applying the actual per-period product ratios at unchanged GEMM throughput gives an optimistic 3.3973071 ms/step compute budget before new transforms, packing, allocations, extra GEMM calls, and changed GEMM geometry. This is not a measured speedup or a strict runtime bound. The profile predates the subsequent fixed Tunable table and stride-1 Winograd changes; the current remaining budget can be smaller.

Do not implement this merely because the algebra works. Finish stride-1 Winograd E2E first. If its remaining gap warrants this candidate, a narrow full-call Q=2/Q=7 forward prototype should establish a worthwhile measured gap before extending all directions. Q=37 should remain on the existing implementation. No production dispatch or tuning table was changed by this analysis.

## 1. Exact polyphase decomposition

Suppress batch, period, and channel indices. Let input x outside [0,H) be zero, and let W_r be the CO×CI matrix at tap r. The original correlation is

\[
y[t]=\sum_{r=0}^{4} W_r x[3t+r-2].
\]

Define

\[
z_0[t]=x[3t-2],\quad
z_1[t]=x[3t-1],\quad
z_2[t]=x[3t].
\]

Then

\[
y[t]=
W_0z_0[t]+W_3z_0[t+1]
+W_1z_1[t]+W_4z_1[t+1]
+W_2z_2[t].
\]

The two length-2 filters are (W_0,W_3) and (W_1,W_4). The remaining term has no spatial convolution. Left padding is contained in the definitions of z_0 and z_1; input packing must enforce those zero values.

## 2. A modest-coefficient F(4,2) transform

Use finite points a=(-1,1,-1/2,1/2) and one infinity point. Define output matrix A (4×5), input matrix B (5×5), and weight matrix G (5×2):

\[
A=
\begin{bmatrix}
1&1&1&1&0\\
-1&1&-1/2&1/2&0\\
1&1&1/4&1/4&0\\
-1&1&-1/8&1/8&1
\end{bmatrix},
\qquad
G=
\begin{bmatrix}
1&-1\\
1&1\\
1&-1/2\\
1&1/2\\
0&1
\end{bmatrix},
\]

\[
B=
\begin{bmatrix}
-1/6&1/6&2/3&-2/3&0\\
-1/6&-1/6&2/3&2/3&0\\
2/3&-4/3&-2/3&4/3&0\\
2/3&4/3&-2/3&-4/3&0\\
1/4&0&-5/4&0&1
\end{bmatrix}.
\]

For a length-5 input tile d and length-2 filter g,

\[
\operatorname{corr}_4(d,g)=A\bigl((Gg)\odot(Bd)\bigr).
\]

For convolution over channels, each componentwise product becomes a channel GEMM.

The coefficients have max absolute values |A|≤1, |G|≤1, |B|≤4/3. Their largest row absolute sums are 4, 2, and 4 respectively. This is a plausible numerically milder candidate than a larger F(4,5) transform; those coefficient bounds do not establish a Half-precision error gate. Cancellation, channel sums, transform rounding, and data distribution still matter.

### Forty-coefficient proof

Let

\[
P(z)=(z^2-1)(z^2-\tfrac14)
=z^4-\tfrac54 z^2+\tfrac14.
\]

For each finite point a, the corresponding B row is the coefficient vector of the Lagrange polynomial

\[
L_a(z)=\frac{P(z)}{(z-a)P'(a)}.
\]

The finite columns of A contain \(1,a,a^2,a^3\), and finite rows of G contain \(1,a\). For powers k=0,1,2,3, Lagrange interpolation gives

\[
\sum_a a^k L_a(z)=z^k.
\]

For k=4 it gives \(z^4-P(z)\). The infinity column/row contributes exactly the coefficients of P(z) when output j=3 and tap r=1. Consequently every tensor coefficient satisfies

\[
\sum_{\ell=0}^{4} A_{j\ell}G_{\ell r}B_{\ell i}
=\mathbf1_{i=j+r},
\quad
0\le j<4,\ 0\le r<2,\ 0\le i<5.
\]

All 4×2×5=40 identities were evaluated in this session with exact BigInt rational arithmetic: 40 checked, zero failures. A separate JavaScript double calculation had maximum absolute residual 2.220446049250313e-16. These are algebra checks only; neither check simulated Half arithmetic or ran a GPU.

## 3. Forward schedule

Let T=ceil(HO/4), Nt=B_batch·Q·T, Nfull=B_batch·Q·HO, with HO=ceil(H/3).

Both length-2 branches use the same output matrix A. Concatenate their transformed weights and inputs along the reduction dimension rather than performing separate GEMMs and summing two Half branch outputs:

- U: [5, CO, 2CI].
- V: [5, 2CI, Nt].
- M=bmm(U,V): [5, CO, Nt], Half output with FP32 accumulation.
- Direct branch: mm(W2_packed, X_phase0), with shapes [CO,CI]×[CI,Nfull].

A combined weight transform can produce U and the contiguous W2 matrix in one launch. A combined input pack can produce V and X_phase0. The inverse-output kernel can combine A·M and the direct result, then perform the established final convolution-Half rounding followed by the separate bias-add-Half rounding. Preserve this final two-rounding boundary.

The direct branch should use Nfull, without filling missing positions in the final four-output tile. Padding it to four positions wastes products and makes the smallest period case worse.

The two spatial branches accumulate across their concatenated 2CI channel dimension in one FP32 GEMM reduction. No extra Half summation between those branches is required. The transformed product and direct product still introduce approximate rounding different from the existing convolution, so numerical gates remain mandatory before any adoption.

## 4. dX schedule without col2im or atomics

For i on the downsampled grid, the three input residue classes have gradients

\[
dx[3i+1]=W_3^\top dy[i]+W_0^\top dy[i+1],
\]

\[
dx[3i+2]=W_4^\top dy[i]+W_1^\top dy[i+1],
\]

\[
dx[3i]=W_2^\top dy[i].
\]

The first two are length-2 correlations with reversed and transposed tap matrices. Their transformed output channels can be concatenated:

- U_dx: [5, 2CI, CO].
- V_dy: [5, CO, Nt], shared by the two residue classes.
- M_dx=bmm(U_dx,V_dy): [5, 2CI, Nt].
- Direct phase: mm(W2_transposed, dY_CN).

Inverse output writes the appropriate original x coordinates and discards positions beyond H. Each input coordinate has exactly one residue class, so no atomic or col2im accumulation is needed. dy beyond HO is zero. In particular, residue classes 1 and 2 may have fewer valid elements than HO; the output guard must use the original H.

## 5. Full-batch dW

For the two length-2 branches, transform dY with A transpose:

\[
Z=A^\top dY,\qquad
dU=\operatorname{bmm}(Z,V^\top).
\]

The reduction dimension includes every batch, output tile, and period sample. The bmm output is [5,CO,2CI], with FP32 accumulation followed by Half rounding. Apply G transpose in FP32, then round and write the original taps:

- Branch 0 writes taps 0 and 3.
- Branch 1 writes taps 1 and 4.
- Tap 2 uses a separate full-batch mm(dY_CN, X_phase0 transpose).

There is no per-batch Half dW partial accumulation, and the branches write distinct taps. Each convolution invocation must continue to widen its final Half dW to FP32 before real/fake gradients accumulate into shared FP32 normalized weights.

Keep the existing CN bias-gradient reducer and its summation order. A new spatial algorithm does not require changing the bias reduction.

## 6. Actual shapes and product counts

For this fourth stride-3 MPD layer, input H=ceil(12800/(27Q)); output HO=ceil(12800/(81Q)). Here B_batch=8, CI=512, CO=1024.

| Q | Input H | Output HO | Nfull=8·Q·HO | Nt=8·Q·ceil(HO/4) | Products / old products |
|---|---:|---:|---:|---:|---:|
| 2 | 238 | 80 | 1280 | 320 | 0.700000 |
| 3 | 159 | 53 | 1272 | 336 | 0.728302 |
| 5 | 95 | 32 | 1280 | 320 | 0.700000 |
| 7 | 68 | 23 | 1288 | 336 | 0.721739 |
| 11 | 44 | 15 | 1320 | 352 | 0.733333 |
| 17 | 28 | 10 | 1360 | 408 | 0.800000 |
| 23 | 21 | 7 | 1288 | 368 | 0.771429 |
| 37 | 13 | 5 | 1480 | 592 | 1.000000 |

For all three directions, ignoring masked boundary elements, the proposed multiplication ratio is

\[
\rho(HO)=\frac{10\lceil HO/4\rceil+HO}{5HO}.
\]

The original factor is five taps per output. The first new term is five transform products for each of two length-2 branches. The second term is the direct phase. Packing that direct phase to complete tiles would instead produce 14·ceil(HO/4)/(5HO), reaching 1.12 at Q=37.

For Q=17, F(2,2) would have the same multiplication count as F(4,2), with simpler transforms and larger per-GEMM N. That is a possible later variant, not a reason to add a second implementation before the first small prototype shows value.

## 7. Profile evidence and practical limits

Source profile:

results/applio_train_ab/v7_fourflags_profile_20261127/profile_hip/profile_rows.json

SHA-256: 0c350d727135995e642237127ad2e2d4d3ae0c5257ae608d584fb1e8e6c3224f

The recording covers five profiled steps. GPU microseconds were divided by 5000 for ms/step. Only aten::mm rows with the exact layer GEMM dimensions were counted:

| Direction | Matrix dimensions | Calls/step | GPU ms/step | Same-throughput product-saving estimate |
|---|---|---:|---:|---:|
| Forward | [1024,2560] × [2560,Nfull] | 32 | 7.3620274 | 1.6367685 ms |
| dX | [2560,1024] × [1024,Nfull] | 24 | 4.5807008 | 1.0515999 ms |
| dW | [1024,Nfull] × [Nfull,2560] | 16 | 3.1080142 | 0.7089387 ms |
| Total | | 72 | 15.0507424 | 3.3973071 ms |

Nfull=1280 is shared by Q=2 and Q=5; Nfull=1288 is shared by Q=7 and Q=23. Those profile rows were counted once. For the latter pair, the two product ratios were averaged because call counts and the original GEMM signature are identical. No parent/child profiler rows were added together.

This estimate excludes the following costs and changes:

- Five smaller batched GEMMs plus a direct GEMM replace a single larger GEMM. The new M/N/K geometry may have lower throughput.
- Per-call transformed two-branch weights plus the direct packed matrix occupy 11 MiB for this layer, versus 5 MiB of original weights. Packing/transform traffic matters.
- Allocations and additional transform launches are included in a future full-call benchmark; isolated GEMM timing would overstate the benefit.
- Some existing im2col/col2im work can disappear, but this record assigns no unmeasured credit for that.
- The latest fixed Tunable table may already lower the 15.05 ms historical GEMM budget.
- Raw kernel sums are not end-to-end step time. Host/GPU overlap and training behavior can reduce observed epoch savings.

Any eventual implementation must pass individual forward/dX/dW NRMSE≤0.002, repeatability checks, the independent full-MPD gradient gate≤0.0007, existing AMP/real-fake FP32-gradient tests, and the requested full training gate before its benefit is claimed. None of those GPU gates has been run for this stride-3 candidate.

## Related source reviewed

- src/applio_hip_hook.py: _select_conv2d_plan selects BGEMM for 512→1024 K5/S3.
- src/applio_hip_cpp.cpp: existing c2d forward/backward layout and CN bias-gradient contract.
- src/v7_winograd_cpp.h and src/v7_winograd.hip: current stride-1 implementation provides a scheduling reference only; it is not the proposed stride-3 algorithm.
