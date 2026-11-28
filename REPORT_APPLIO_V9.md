# REPORT_APPLIO_V9 — 수학·HIP 구현 및 최종 6-epoch ABBA

작성: 2026-11-28 14:29 KST

**상태: 구현·같은 frozen build의 최종 검증·두 대칭 ABBA·원본 보존 감사 완료.**

**추가 개선: 같은 빌드의 v8 대비 학습 steady 중앙값 5.971568 → 5.910479 s/epoch (1.0230% 시간 감소), FP16 Synthesizer.infer 26.566503 → 22.756702 ms (14.3406% 감소).**

성능 목표는 학습 <5.45 s **MISS**, FP16 추론 <22 ms **MISS**다. 정확성·반복성 gate의 PASS와 속도 목표 달성은 구분한다. 직접 v8 비교에서 목표까지의 차이는 학습 0.460479 s, 추론 0.756702 ms다.

최종 후보는 --v9 또는 APPLIO_HIP_V9=1로 켜는 opt-in이다. 기본 v6.2 및 --v7/--v8을 유지한다. 비선형 ResBlock fusion은 추가하지 않았고 WN batching은 기본 OFF다.

## A. 최종 성능과 측정 범위

| 비교 | 대조 중앙값 | v9 중앙값 | 대조/v9 | 시간 감소 | 목표 |
| --- | --- | --- | --- | --- | --- |
| v1-v9 학습 | 11.546014 s | 5.860962 s | 1.969986× | 49.2382% | MISS |
| v8-v9 학습 | 5.971568 s | 5.910479 s | 1.010336× | 1.0230% | MISS |
| fp16 infer | 26.566503 ms | 22.756702 ms | 1.167414× | 14.3406% | MISS |
| amp infer | 27.513133 ms | 23.755732 ms | 1.158168× | 13.6568% | MISS |


학습은 v1,v9,v9,v1 뒤 v8,v9,v9,v8의 두 대칭 ABBA다. 각 arm은 fresh core.py process, 같은 실제 voice_model_A 데이터·40 kHz HiFi-GAN·B8·동일 pretrained G/D로 6 epoch, epoch당 31 step이다. steady는 사전 지정한 epoch 3–6을 두 arm에서 합친 8개 원시 시간의 중앙값이다. epoch 1–2도 아래에 전부 남겼다.

직접 v8 비교의 steady 평균은 5.976143 → 5.894700 s다. cold startup 포함 arm별 CLI wall 평균은 56.02 → 55.55 s다. 원자료 CLI wall은 0.01초로 이미 반올림됐다. 별도 짝 비교는 기술 통계이며 독립 반복의 신뢰구간으로 해석하지 않는다.

추론은 실제 G_KLM_HFG_40k pretrained Synthesizer와 synthetic 400-frame phone/pitch로 4초 음성을 생성한다. FP16 및 AMP 각각 v8,v9,v9,v8의 fresh process에서 warmup 5회 뒤 5개 CUDA-event block ×15 호출을 측정하고, preset별 10개 block 평균값을 합쳤다. timed step_fn에는 seed reset이 없고 별도 16회 반복성 경로에서만 seed를 reset한다. 모델/입력은 이미 적재되어 있으므로 feature extraction·파일 I/O를 포함한 RVC 파일 변환 전체 latency가 아니다.

FP16 v9는 4초 음성에 대해 175.772× real-time이다. 현재 coset selector는 측정한 4초의 정확한 stage 길이에 제한된다.

## B. 48 epoch 전수 기록

초는 소수점 6자리로 표시하고 JSON에는 원래 float를 보존했다. A는 각 비교의 대조군, B는 v9다.

| 비교 | arm | preset | E1 | E2 | E3 | E4 | E5 | E6 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v1-v9 | A1 | v1 | 38.234541 | 12.262682 | 11.659383 | 11.540797 | 11.525762 | 11.705179 |
| v1-v9 | B1 | v9 | 9.296273 | 5.825136 | 5.891758 | 5.861159 | 5.860764 | 5.827549 |
| v1-v9 | B2 | v9 | 9.358911 | 5.915823 | 5.975221 | 5.875961 | 5.804898 | 5.855020 |
| v1-v9 | A2 | v1 | 16.940459 | 11.659867 | 11.551232 | 11.402877 | 11.396682 | 11.564900 |
| v8-v9 | A1 | v8 | 9.388353 | 5.915516 | 6.036610 | 5.955933 | 5.883419 | 5.966466 |
| v8-v9 | B1 | v9 | 9.343735 | 5.821456 | 5.936583 | 5.843373 | 5.836258 | 5.831588 |
| v8-v9 | B2 | v9 | 9.395616 | 5.898062 | 5.968151 | 5.920691 | 5.901858 | 5.919100 |
| v8-v9 | A2 | v8 | 9.312921 | 5.909894 | 6.014490 | 5.963630 | 6.011924 | 5.976670 |


| 비교 | arm | nonfinite loss | D grad norm nonfinite | G grad norm nonfinite | scale 감소 | peak GB | finite export tensors |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v1-v9 | A1 | 0 | 5 | 10 | 10 | 4.482 | 457 |
| v1-v9 | B1 | 0 | 5 | 10 | 10 | 5.033 | 457 |
| v1-v9 | B2 | 0 | 5 | 11 | 11 | 5.036 | 457 |
| v1-v9 | A2 | 0 | 5 | 10 | 10 | 4.468 | 457 |
| v8-v9 | A1 | 0 | 5 | 11 | 11 | 5.011 | 457 |
| v8-v9 | B1 | 0 | 5 | 10 | 10 | 5.036 | 457 |
| v8-v9 | B2 | 0 | 5 | 10 | 10 | 5.031 | 457 |
| v8-v9 | A2 | 0 | 5 | 10 | 10 | 5.011 | 457 |


48 epoch / 1,488 raw step의 loss_d, loss_g, mel, fm, kl, adv가 모두 finite였고 nonfinite loss는 전 arm 0이다. AMP의 nonfinite gradient norm 및 GradScaler backoff는 별도 skip/backoff 경로다. 이 카운터를 nonfinite loss와 혼동하지 않는다. preset별 반올림 때문에 학습 trajectory는 달라질 수 있다.

모든 arm에서 마지막 epoch6/step186 export를 실제 CPU로 읽어 정확히 457개 finite tensor와 SHA를 확인했다. 임시 모델 디렉터리는 이 검사 후 기존 하네스 절차로 정리되었으므로 모델 파일이 최종 보관돼 있다고 주장하지 않는다. 각 export SHA, epoch별 gradient/scale, 모든 inference block은 상세 측정 표 (`results/v9/final_measurement_tables.md`), 원래 float와 loss는 집계 JSON (`results/v9/final_metrics.json`) 및 각 training_state.json에 있다.

## C. 같은 frozen build의 검증

| gate | 결과 |
| --- | --- |
| HIP 커널 수 | 189 |
| VGPR / SGPR spills | 0 / 0 |
| scratch / HIP warnings / 전체 build warnings | 0 / 0 / 0 |
| v62 연산·guard 사례 | 38 PASS; 최대 기록 NRMSE 0.001622 |
| 실제 ResBlock/autograd 45개 | 최대 raw NRMSE 0.001133953262303872 ≤ 0.002 |
| MPD D-step grad raw NRMSE | 0.0005739097323776684 ≤ 0.0007 |
| ExactAdamW 실제 G/D snapshot parameter | FP64 reference raw-byte 일치 |
| ExactAdamW 1,048,589 elements ×4 steps | 기존 v7 FP64 kernel p/m/v raw-byte 일치 |
| 16-run 및 fresh-process inference | FP16 / AMP raw-byte repeat PASS |
| WN raw API·partial freeze | raw-byte PASS; 기본 batching OFF |
| 최종 증거 연결 감사 | 126개 검사 PASS |
| 원본 applio-lab | 238/238 tracked SHA 동일 |
| frozen source/binary/preset | 78개 SHA가 검증·8 arm·최종 파일에서 동일 |


GPU 작업은 한 번에 하나였고 모든 guarded job 종료 VRAM은 50 MiB 미만이었다. arm과 inference worker의 시작/끝 gate도 원자료에 있다. 원본 감사는 결과가 누락되어도 마지막 원본 SHA 확인을 수행하는 구조이며 이번에는 필수 결과 전부가 존재하고 PASS했다.

### 40 kHz waveform 및 STFT

| 비교 | SNR dB | wave NRMSE | multi-STFT mag NRMSE |
| --- | --- | --- | --- |
| native_fp16_vs_fp32 | 43.221 | 0.006902 | 0.004625 |
| v8_fp16_vs_fp32 | 43.141 | 0.006965 | 0.004669 |
| v9_fp16_vs_fp32 | 42.906 | 0.007157 | 0.004893 |
| v9_fp16_vs_native_fp16 | 58.127 | 0.001241 | 0.000871 |
| v9_fp16_vs_v8_fp16 | 59.293 | 0.001085 | 0.000791 |
| unmodified_infer_v9_vs_native_fp16 | 57.653 | 0.001310 | 0.000901 |
| unmodified_infer_v9_vs_v8_fp16 | 59.195 | 0.001097 | 0.000804 |


Matched-noise와 unmodified model.infer 경로를 구분했다. 실제 40 kHz WAV는 results/v9_wav_parity/에 남아 있다. 이 수치 검증은 인간 청취 또는 200-epoch 장기 학습 인증이 아니다.

### Memory tradeoff

| precision | v8 peak MiB | v9 peak MiB | 증가 MiB |
| --- | --- | --- | --- |
| fp16 | 336.979 | 402.174 | 65.194 |
| amp | 413.038 | 477.127 | 64.090 |


추론은 fresh process의 한 모델에 대한 PyTorch allocator peak다. 학습은 decimal GB(1e9 bytes), 추론은 MiB(2^20 bytes)로 단위를 구분한다.

## D. 환경과 artifact identity

작업장: ~/applio-rdna2-direct-hip. 기준 84499d2, branch main.
Hardware: RX 6900 XT/gfx1030, Ryzen 7 7800X3D, 64 GB RAM.
Python: ~/DevSpace/applio-lab/.venv-rocm10/bin/python.
실제 loader: torch 2.11.0+rocm10.0.0; HIP 7.15.26333.

Frozen manifest SHA-256: a25ba35ba1cc921750d10149c7af0ff145a219cba28c1acfd7c8bb3c6b454c4b

| 파일 | SHA-256 |
| --- | --- |
| src/librdna2_applio_full.so | 79c64b91c3d23898f77dc0a252938b47ee667c0631e12fbc0958cd88d1d19ecd |
| src/applio_hip_cpp.cpython-312-x86_64-linux-gnu.so | 85f4a1ebf439d65153e23504fd6c7889525d1bb6bc2f2dd49a5c764f29415d87 |
| src/tuning/gfx1030_torch211_rocblas56_v9.csv | 42c6412f084d5c18996187b0b0dcd9e604021df020250fbf6aeb459633e730cb |
| PATCH_APPLIO_V9.diff | 56675c4d234f7afe36833fc60b9de92c991339f28d5f070b572bd2da0a2ab95f |


구현 패치는 신규 23개와 기존 src/bench/launcher/ignore 변경을 포함한다. 바이너리·runtime 데이터·실험 로그는 제외한다. 현재 작업 파일에 대해 reverse dry-run --fuzz=0을 통과했고 실제 reverse 적용은 하지 않았다.

근거: `results/v9/final_freeze.json`, `results/v9/final_acceptance_audit.json`, `PATCH_APPLIO_V9.diff`.

---

## 구현과 판단

v9는 기존 v8 위에 세 가지 경로를 선택적으로 추가한다. Generator의 선형 dilated Conv1d는 coset F(4,3)으로 계산량을 줄이고, dW는 연산 순서를 유지한 LDS 주소 배치를 사용하며, MPD K5/S3는 이득이 확인된 period에서 forward만 polyphase로 바꾼다. 각 경로는 APPLIO_HIP_V9=1에서만 사용한다. 기본 preset은 기존 v6.2이고 --v7/--v8 경로는 유지한다.

WeightNorm descriptor batching도 구현하고 정확성을 검증했지만 최종 preset에서는 OFF로 남겼다. raw API microbench의 이득이 실제 학습의 이득으로 이어지지 않았기 때문이다. 비선형 LeakyReLU/ResBlock fusion은 추가하지 않았다.

이 보고서의 최종 성능 수치는 동일 frozen source/binary/preset으로 실시한 두 학습 ABBA와 fresh-process inference ABBA에서 나온다. 과거 v8의 5.962 s/epoch 및 26.6433 ms는 출발점의 역사적 기록이며, 새 v9의 비교 분모로 사용하지 않는다.

## 1. Coset F(4,3): dilation을 residue class로 분해

S=1, odd K, symmetric padding P=D(K−1)/2의 cross-correlation은

\[
y_{b,o,t}=\sum_c\sum_{k=0}^{K-1}w_{o,c,k}
x_{b,c,t+D(k-(K-1)/2)}.
\]

t=Dq+r로 나누면 합의 모든 input index는 같은 residue r을 유지한다. 따라서 각 residue를 별도의 stride-1 sequence로 보면 원래 dilated convolution과 같은 연산이 된다. 실제 구현에서는 residue별 tensor를 복사하지 않고 input transform 안에서 gather하고, output transform 안에서 scatter한다. 마지막 residue 길이는 원래 T로 bounds check한다.

한 residue의 출력 4개에 F(4,3)을 적용한다. 입력 d∈R⁶, weight g∈R³에 대해

\[
z=A^\mathsf{T}[(Gg)\odot(B^\mathsf{T}d)],\qquad
z_i=\sum_{j=0}^2g_jd_{i+j}.
\]

유리수 계수의 검증식은
\(\sum_a A^\mathsf{T}_{ia}G_{aj}B^\mathsf{T}_{a\ell}
=\mathbf1_{\ell=i+j}\)이다. Fraction 기반 CPU 검증으로 72개 계수 항등식과 54개의 forward/reverse-dX/adjoint 경계 사례를 확인했다. 실제 Bᵀ/G/Aᵀ 행렬과 증명은 수학 부록 (`results/v9/final_coset_dw_math.md`)에 모두 기록했다.

K7과 K11은 각각 3개, 4개의 K3 조각으로 나누고 마지막 조각을 zero-pad한다. 조각 축을 channel reduction 축에 합쳐 한 번의 six-batch BMM을 호출하고 inverse transform도 한 번만 수행한다.

| K | K3 조각 수 | 출력 4개당 기존 곱 | 변환 후 곱 | 기존/변환 곱 비율 |
|---:|---:|---:|---:|---:|
| 3 | 1 | 12 | 6 | 2.000× |
| 7 | 3 | 28 | 18 | 1.556× |
| 11 | 4 | 44 | 24 | 1.833× |

이 표는 channel pair당 곱만 비교한다. transform, scratch traffic, allocation, launch 비용은 포함하지 않는다. 작은 C에서는 이 비용이 절감된 곱셈보다 커서 오히려 느려졌고, 그런 shape는 v8에 남겼다.

dX는 전체 K tap을 먼저 뒤집어 \(w[K-1-(3j+u)]\)로 읽은 뒤 조각으로 분할한다. 조각 내부만 뒤집으면 K7/K11의 조각 순서와 zero padding 위치가 어긋난다. dW에는 변환된 gradient 알고리즘을 채택하지 않았다.

### 저장 형식과 cache

Forward BMM은 U[6,CO,J·CI] × V[6,J·CI,Nt] → M[6,CO,Nt]다. transform 산술은 FP32이며 U/V/M은 Half로 저장하고 GEMM은 기존 FP32 accumulation contract를 사용한다. Half 출력과 bias 반올림 경계를 유지했다.

U cache는 stream별 16-slot이고 weak storage identity, tensor version, storage offset, C/K family, fwd/dX 방향을 구분한다. version counter가 없는 inference tensor는 cache를 우회한다. 실제 inference-mode weight에서 처음 발견한 version-counter 예외를 이 경로로 수정했고, mutation/storage-offset/inference-tensor 회귀 검사를 추가했다.

16-slot cache의 단일-weight warm microbench는 전체 모델의 cache hit율을 보장하지 않는다. 최종 inference ABBA가 모델 전체에서의 실제 효과를 측정한다.

### 채택 범위

| 경로 | batch / 채널 / 정확한 길이 | K와 dilation |
|---|---|---|
| 학습 forward | B8, C128, T3200 | K3/7/11 × D1/3/5 |
| 학습 dX | B8, C128, T3200 | K3/7/11 × D1/3/5 |
| 학습 dX 추가 | B8, C256, T320 | K3/11 × D1/5 |
| 추론 forward | B1, C256, T4000 | K3/11 × D1/3/5 |
| 추론 forward | B1, C128, T40000 | K3/7/11 × D1/3/5 |
| 추론 forward | B1, C64, T80000 | K7/11 × D1/3/5 |

Coset mask는 train-fwd 261632, train-dX 261957, infer-fwd 132382663이다. 다른 batch/길이는 기존 v8 경로로 돌아간다. **이번 추론 가속 측정과 selector는 4초 입력의 정확한 stage 길이를 대상으로 한다. 다른 길이에서도 같은 가속률을 얻는다고 주장하지 않는다.**

## 2. Exact dW: arithmetic을 유지한 LDS 주소 개선

기존 fdot2 accumulation, split 순서, partial 저장과 reduction, 최종 Half 반올림은 그대로 둔다. 바꾼 것은 LDS의 물리 주소다.

C64 커널의 pitch를 68에서 64로 바꾸고 row r의 channel c를
\(p_r(c)=c\oplus(8\lfloor r/8\rfloor)\)로 저장한다. 이 mapping은 전단사이며 낮은 2 bit를 유지해 int4 묶음과 16-byte alignment를 보존한다.

Wave32에서 기존 store bank는 row subgroup과 무관해서 같은 bank에 서로 다른 주소 4개가 몰렸다. 새 mapping의 bank는 \(((8w+h)\oplus8s)\bmod32\)이므로 32 lane을 32 bank에 일대일로 배치한다. load에도 같은 mapping을 적용해 fdot2 operand 값과 순서를 유지한다.

C128은 기존 연속 channel store에 맞춰 pitch 132를 128로 줄였다.

| 커널 | LDS bytes/block | VGPR | compiler occupancy |
|---|---:|---:|---:|
| dW64, 기존 → v9 | 34,816 → 32,768 | 58 → 52 | 6 → 8 waves/SIMD |
| dW128, 기존 → v9 | 33,792 → 32,768 | 114 → 114 | 6 → 8 waves/SIMD |

Compiler occupancy는 자원 상한이며 hardware counter로 측정한 평균 occupancy가 아니다. 32 KiB 경계로 내려간 것은 LDS 예산에서 동시에 수용 가능한 workgroup 수를 늘릴 수 있는 변경이다.

30개 실제/경계 shape에서 v8와 다른 Half 원소 수가 0이었고, 양쪽 16회 int16-view 반복도 통과했다. 최대 FP32 NRMSE는 0.00020869731238236567이었다. 채택한 C64 전체, C128/K11, C256/K7의 microbench 개선은 약 1.03–1.086×였다. mask는 134185016(0x7ff8038)이며 C256/K11의 기존 BGEMM은 유지한다. dW 증명과 30개 결과 (`results/v9_dw_lds_derivation.md`)

## 3. MPD K5/S3: forward만 polyphase로 채택

원래 식과 residue sequence를

\[
y[t]=\sum_{k=0}^4W_kx[3t+k-2]+\beta,\quad
z_0[t]=x[3t-2],\ z_1[t]=x[3t-1],\ z_2[t]=x[3t]
\]

로 두면

\[
y[t]=W_0z_0[t]+W_3z_0[t+1]+W_1z_1[t]+W_4z_1[t+1]+W_2z_2[t]+\beta
\]

다. 두 길이 2 phase에 F(4,2)를 적용하고 W₂ tap은 직접 계산한다. 완전한 출력 4개 타일에서 곱은 20개에서 14개로 줄어든다. input transform과 direct phase pack은 하나의 HIP launch로 합쳤다.

Forward 알고리즘이 바뀌어도 실수 convolution의 adjoint는 같다. 최종 v9는 forward만 교체하고 dX/dW는 기존 v8 경로를 사용한다. **새로운 고속 polyphase backward를 완성했다고 주장하지 않는다.** 기존 polyphase backward에는 명시적 transpose/transform/pack/scatter/reduction launch 9개와 BLAS 호출 4개가 있었고, 측정에서도 기존 backward보다 느렸다. 이 구조의 비용을 없애지 못한 후보는 채택하지 않았다.

| 선택한 stage/period | full fwd+dX+dW+db 호출 절감 |
|---|---:|
| Stage 3, Q11 | 7.875 μs |
| Stage 3, Q23 | 11.846 μs |
| Stage 4, Q7 | 25.011 μs |
| Stage 4, Q11 | 34.739 μs |
| Stage 4, Q23 | 27.338 μs |

이것은 operator microbench의 절감이며 실제 training step이나 epoch 시간으로 곧바로 환산하지 않는다. 최종 mask는 stage 3=80, stage 4=88이다. 초기 추천 stage 3=208에 들어 있던 Q37은 forward 단독 이득이 확인되지 않아 제외했다. Stage 4 Q37은 output tail 때문에 곱 수 절감 자체도 사라진다. 정확한 계수, adjoint, 전체 표 (`results/v9/final_polyphase_wn_math.md`)

## 4. WeightNorm batching을 OFF로 남긴 이유

32개까지의 descriptor를 kernarg에 직접 전달해 별도 H2D pointer buffer 없이 여러 WN을 묶었다. FP32 master/독립 v·g freeze/unused gradient/Half shadow와 real/fake gradient 반올림 경계를 유지했다.

최종 frozen build에서 raw API fwd+bwd는 0.312681325 → 0.125089800 ms, 2.499655×였고, raw-byte equality·16회 반복·35-descriptor boundary·partial freeze autograd 검사를 통과했다.

그런데 실제 6-epoch pilot에서 epoch 3–6 중앙값은 ON 5.929444671 s, OFF 5.832438588 s였다. ON이 0.097006083 s(+1.6632%) 느렸다. ON은 558 scopes / 45,942 tensor hits / 0 fallbacks로 실제 적용됐고 peak VRAM은 5.020 GB vs 5.031 GB라 증가가 관측되지 않았다.

이 pilot은 WN만을 위한 대칭 ABBA가 아니고 GradScaler trajectory도 완전히 같지 않아 정확한 인과 효과량을 단정할 수 없다. module scan, Python multi-output autograd, gradient lifetime, scheduling 변화는 가능한 원인이며 원인별 profile은 수행하지 않았다. 전체 학습 순이익을 확인하지 못했으므로 APPLIO_HIP_V9_WN_BATCH는 기본 0이다. 선택 기록 (`results/v9_weightnorm_decision.md`)

## 5. 새 coset BMM에 필요한 offline tuning

기존 v8 CSV의 64행은 그대로 보존했다. 선택된 coset convolution 43개 alias가 만드는 28개 exact BMM key를 한 번 탐색하고, 별도 fresh process에서 cold/warm 전체 호출의 ABBA, NRMSE 및 16회 비트 반복으로 검증했다.

11개 key만 채택하고 17개는 default 유지·이득 미달·회귀로 거절했다. 따라서 v9 CSV는 75행이며 기존 64행의 바이트 전체가 prefix로 동일하다. 최종 preset은 v8에 64행, v9에 75행을 읽기 전용으로 로드한다. production 중 tuning/untuned recording은 OFF다.

Tuning 후보는 key당 817개 등록이었고 예산은 candidate당 20 ms/6 iterations, 900개 상한이었다. 실제 tune/replay coordinator wall은 20.307/6.940초였다. 이 시간은 전체 최적화 작업 시간이나 최종 모델 실행 시간이 아니다.

새 CSV SHA-256:
42c6412f084d5c18996187b0b0dcd9e604021df020250fbf6aeb459633e730cb

선택 28개 전체 기록 (`results/v9/coset_gemm_tuning/selection.json`), fresh replay (`results/v9/coset_gemm_tuning/replay.json`), 11개 채택 key와 실제 절감 (`results/v9/final_coset_dw_math.md`)

## 6. 검증의 정확한 의미

- Conv는 개별 연산과 실제 autograd 계약의 FP32-reference NRMSE ≤0.002로 검사했다. coset과 polyphase가 v8 출력과 모든 비트에서 같다는 의미는 아니다.
- MPD D-step gradient는 반올림하지 않은 원시 NRMSE ≤0.0007로 검사했다.
- ExactAdamW는 실제 G/D snapshot parameter의 FP64 raw-byte 일치와, 1,048,589-element 4-step torture에서 기존 v7 FP64 kernel 대비 p/m/v의 raw-byte 일치를 요구했다. 기존 PyTorch FP64 reference 대비 p/v 전체 step, m 첫 step도 raw-byte로 확인했다.
- async 8-step pinned ring은 기존 parameter max_abs ≤1e-9 검사다. 이것을 0-bit 증거로 부풀리지 않았다.
- raw-bit helper는 contiguous uint8 view를 비교해 signed zero까지 구별하며 finite 검사를 별도로 한다.
- inference FP16/AMP는 각각 실제 1+15회 반복했고, 동일 preset의 서로 다른 fresh process waveform도 raw-byte로 비교했다.
- WAV SNR/STFT는 수치 오디오 회귀 검사다. 인간 청취 인증이나 200-epoch 장기 학습 인증을 대신하지 않는다.

프로젝트의 ./build.sh는 HIP와 C++ 로그 모두 warning 0이었다. 별도의 MIOpen/Triton runtime에서 기존 환경의 CK library/database 부재와 compiler 설정 경고는 관측됐으며 로그에 남겼다. 이를 프로젝트 build의 warning으로 숨기거나 외부 환경을 수정하지 않았다.

## 7. 격리와 재현

기준은 handoff의 84499d2이며 branch는 main다. 실제 원본 runtime을 수정하지 않고 작업장 runtime/applio로 파일을 복제한 후 그 안에서 core.py train을 실행했다. Python executable은 지정된 기존 venv를 읽기 전용으로 사용했다. 데이터, pretrained weights, logs, caches, temp, MIOpen DB, tuning, source 및 결과 쓰기는 작업장 내부에 두었다.

원본 applio-lab의 최초 238 tracked-file SHA와 각 ABBA before/after 및 전체 종료 시 실제 SHA를 비교한다. forgem/github-export 및 rdna2-study 경로는 변경 대상으로 사용하지 않았다.

모든 GPU 작업은 bench/v9_guarded_job.py의 단일 lease로 직렬화했다. 각 시작은 VRAM <100 MiB, 종료는 <50 MiB를 요구하며, fresh inference/MPD 및 학습 arm에도 같은 gate가 있다.

재현은 작업장 root에서 수행한다. 학습 tag와 guarded job label은 새 이름으로 지정한다. v62/model 검증 JSON과 WAV는 스크립트의 고정 출력 경로에 다시 쓰므로, 현재 증거를 보존하려면 먼저 결과 파일과 WAV 디렉터리를 작업장 안의 별도 보관 경로로 복사해야 한다. V9_PY는 일반 shell 변수다.

~~~bash
cd ~/applio-rdna2-direct-hip
V9_PY=~/DevSpace/applio-lab/.venv-rocm10/bin/python

/usr/bin/python3 bench/v9_guarded_job.py --label repro-build --cpu -- /bin/bash build.sh

/usr/bin/python3 bench/v9_guarded_job.py --label repro-v62 -- \
  "$V9_PY" -B bench/v9_run_preset.py --preset v9 -- \
  "$V9_PY" -B bench/verify_v62_ops.py

/usr/bin/python3 bench/v9_guarded_job.py --label repro-model -- \
  "$V9_PY" -B bench/verify_v8_ops_and_wav.py --v9

/usr/bin/python3 bench/v9_guarded_job.py --label repro-v1-v9 -- \
  "$V9_PY" -B bench/bench_applio_train_ab.py \
  --comparison v1-v9 --only abba --epochs 6 --tag repro_v1_v9

/usr/bin/python3 bench/v9_guarded_job.py --label repro-v8-v9 -- \
  "$V9_PY" -B bench/bench_applio_train_ab.py \
  --comparison v8-v9 --only abba --epochs 6 --tag repro_v8_v9
~~~

Wrapper는 MIOPEN_DEBUG_CONV_IMPLICIT_GEMM_HIP_FWD_V4R1=0, MIOPEN_DEBUG_CONV_DIRECT_HIP_WRW53=0, MIOPEN_FIND_MODE=FAST, HSA_DISABLE_COREDUMP_ON_EXCEPTION=1, PYTHONDONTWRITEBYTECODE=1을 강제한다. 실제 --v9 --cli --help도 복제 runtime과 작업장 내 출력 경로에서 통과했다.

현재 gate를 다시 감사하는 CPU 명령은 /usr/bin/python3 -B results/v9/final_acceptance_audit.py --output results/v9/recheck_acceptance.json이다. 별도 출력 이름으로 기존 최종 감사 SHA를 보존한다. source/binary와 최종 JSON을 바꾸지 않은 상태의 확인용이며, 재현 tag가 다르면 해당 CLI 경로 인자를 지정해야 한다.

## 8. 남은 범위

현재 후보는 gfx1030 및 기록된 framework/CSV validator 조합, B8 실제 학습과 B1 4초 추론의 측정 범위에 맞춘 선택이다. 미측정 batch/length에는 v8 fallback을 유지한다. 작은 C에서 더 큰 transform tile을 무조건 켜거나, 수치 제한을 낮추거나, LeakyReLU를 합쳐 목표를 맞추지 않았다.

최종 목표 달성 여부와 실제 순이익은 앞부분의 측정 표에 그대로 기록한다. 추론 또는 학습 목표가 미달이면 그 상태를 완료된 조사·구현의 결과로 남기며, 목표를 달성한 것처럼 반올림하지 않는다.

추가 작업의 근거가 되는 것은 임의 길이에 대한 shape 범위 확장과 end-to-end profile이다. 이 작업에서는 그런 후속 실험을 수행했다고 주장하지 않는다.


## 최종 자료 위치

| 자료 | 경로 |
| --- | --- |
| 공식 v1-v9 ABBA | results/applio_train_ab/v9_vs_v1_final/summary.json |
| 공식 v8-v9 ABBA | results/applio_train_ab/v9_vs_v8_final/summary.json |
| v62 검증 | results/v62_op_verification.json |
| 전체 모델·WAV·추론 ABBA | results/v9_op_and_wav_verification.json |
| 수치·원시 epoch/blocks | results/v9/final_metrics.json |
| 상세 48-epoch/40-block/export 표 | results/v9/final_measurement_tables.md |
| coset/dW/tuning 수학 | results/v9/final_coset_dw_math.md |
| polyphase/WN 수학 | results/v9/final_polyphase_wn_math.md |
| 최종 SHA 목록 | results/v9/deliverable_manifest.json |

