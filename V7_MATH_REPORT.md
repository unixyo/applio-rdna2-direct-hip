# v7 수학·커널 최적화 보고서

날짜: 2026-11-27. 기준 태그: v6.2. 작업 브랜치: perf/v7-math-20261127.

**정식 ABBA의 최종 후보 중앙값은 6.285 s/epoch이며, 목표인 6.0 s/epoch 미만에는 도달하지 않았다.**
이번 세션의 v6.2 재측정 7.063 s/epoch보다 11.02% 단축됐다. 역사적 7.112 대비 단축은 11.63%다.
Winograd 추가 전 6.680 대비 단독 실행은 0.424초, 정식 ABBA 후보 중앙값은 약 0.395초/epoch가 줄었다.
빌드 → 공식 연산 검사 → 각 6epoch의 정식 ABBA를 완료했고 수치·안정성·저장·파일 보존 게이트는 모두 통과했다. 속도 목표는 미달이다.
100–200epoch 장기 학습과 사람의 음성 청감 검증은 수행하지 않았다.

## 1. 목표, 장비, 비교 기준

대상은 Applio RVC 40k HiFi-GAN, batch_size=8, RX 6900 XT/gfx1030이다.
실행 환경은 PyTorch 2.11.0+rocm10.0.0, HIP 7.15.26333, rocBLAS 5.6.0.8d1ae90e다.
출발점은 사용자가 지정한 [HANDOFF_FOR_GPT6PRO.md](HANDOFF_FOR_GPT6PRO.md)와 로컬 연구 코퍼스다. 브랜치 생성 전에 읽은 핸드오프의 연결 자료를 포함하며, 실제 경로와 원시 프로파일 근거는 [코퍼스 기록](results/v7_corpus_findings.md)에 남겼다.
사용자 지정 applio-lab의 추적 파일을 수정하지 않았고 GPU 작업은 직렬로 실행했다.

| 단계 | Steady median s/ep | 6ep CLI wall s | 근거 |
|---|---:|---:|---|
| 기존 v6.2 기록 | 7.112 | 기존 보고서 참조 | [이전 ABBA](results/final_v62_abba_summary.json) |
| 이번 세션 v6.2 재측정 | 7.063 | 68.39 | [fresh baseline](results/applio_train_ab/v7_v62_baseline_20261127/summary.json) |
| implicit + multi-r dW + WN/cast fusion | 6.790 | 65.44 | [four flags](results/applio_train_ab/v7_fourflags_20261127/summary.json) |
| 위 구성 + C++ autograd | 6.759 | 66.87 | [five flags](results/applio_train_ab/v7_fiveflags_20261127/summary.json) |
| 위 구성 + 기존 GEMM 46행 Tunable 표 | 6.680 | 65.50 | [tuned five flags](results/applio_train_ab/v7_tuned_fiveflags_20261127/summary.json) |
| 위 구성 + 실제 F(4,5) Winograd + 56행 표, 단독 실행 | 6.256 | 63.11 | [후보 6ep](results/applio_train_ab/v7_winograd_20261127/summary.json) |
| 최종 후보, 정식 ABBA의 두 B 실행 통합 | **6.285** | **63.155 (두 실행 평균)** | [보존한 정식 ABBA](results/v7_formal_abba_summary.json) |

단독 실행의 steady median은 첫 두 epoch를 제외한 epoch 3–6의 값이다. 정식 ABBA는 두 B 실행의 epoch 3–6, 총 8개 원시 시간을 합친다.
최종 원시 중앙값 6.284919619560242초의 100epoch 단순 환산은 10.474866분, 즉 약 10분 28.49초이며 실제 100epoch 실험값이 아니다.
추가 개선의 주된 비교 기준은 같은 세션의 v6.2 7.063이다. 31 step/epoch에서 목표까지 남은 0.28492초는 약 9.19 ms/step이다.
각 단독 실행의 시간·artifact 근거는 [단계별 보존 기록](results/v7_training_stages.json)에도 모았다. 작은 단계 간 차이는 독립 반복 실험의 인과 추정으로 취급하지 않는다.

**정식 ABBA의 A는 v1.0 B+native이며 v6.2가 아니다.**
ABBA의 A/B speedup을 v6.2→v7 speedup으로 보고하면 비교 기준이 바뀐다.
순서는 A/B/B/A이고 각 실행은 6epoch, steady 비교는 각 arm의 epoch 3–6 원시 시간을 모은다.
[하네스](bench/bench_applio_train_ab.py)는 CLI wall과 steady 환산을 별도로 기록한다.

## 2. 구현한 변경과 적용 범위

| 변경 | 실제 적용과 수치 계약 | 소스 / 검증 |
|---|---|---|
| Implicit GEMM | 입력을 LDS 타일에서 구성해 중간 im2col을 줄인다. B8, C32/T12800·C64/T6400 K3/7/11 및 C128/T3200 K3의 검증된 분기에 한정한다. | [HIP](src/v7_implicit.hip), [dispatch 검사](results/v7_dispatch_verification.json) |
| Multi-r dW | C32/T12800, K7/11, D1/3/5에서 두 tap을 함께 처리하는 경로를 선택한다. 전체 reduction과 FP32 부분합을 포함해 비교했다. | [HIP](src/v7_dw_multir.hip), [실험](results/v7_dw_prepacked.json) |
| WN/형 변환 fusion | FP32 normalized weight와 Half shadow, 입력·가중치·bias의 형 변환을 묶는다. 각 Conv 호출의 Half gradient를 FP32로 복원하는 경계를 유지한다. | [fusion](src/applio_cast_fusion.py), [검사](results/v7_fusion_verification.json) |
| C++ autograd | Python custom Function의 반복적인 호출·분기를 C++로 옮긴다. native fallback 순서, 선택적 gradient, FP32 master gradient 복원을 유지한다. | [C++](src/applio_autograd_cpp.h), [64-case 검사](results/v7_cpp_autograd_verification.json) |
| Read-only Tunable replay | 오프라인에서 고른 rocBLAS 해법만 읽는다. 실행 중 tuning/recording은 끄고 모든 validator 및 CSV SHA를 확인한다. | [helper](src/applio_gemm_tuning.py), [선택 근거](results/v7_tuning_merge_evidence.json) |
| F(4,5) Winograd | 최종 MPD C1024→1024/K5/S1/P2의 측정된 B8/H/Q 조합에서 기존 BGEMM 분기를 대체한다. | [HIP](src/v7_winograd.hip), [C++](src/v7_winograd_cpp.h) |

모든 새 경로는 명시적 opt-in이다. shape·mode guard는 [주 C++ dispatcher](src/applio_hip_cpp.cpp)에 있다.
기존 native/HIP mode 자체를 일괄 변경하지 않는다. 특히 기존 hook의 Q11 forward native 선택은 유지된다.
C++ autograd의 작은 호출 벤치 개선이 epoch 전체에 그대로 더해지지는 않았다. 단독 실행의 관측값은 6.790→6.759였으며 이 작은 차이를 확실한 단독 인과 효과로 단정하지 않는다.

## 3. 핵심 수학: F(4,5)

길이 5의 필터로 출력 4개를 직접 계산하면 입력 채널마다 공간 곱 20개가 필요하다.
F(4,5)는 길이 8 입력 타일을 변환하고 8개 변환 성분의 채널 GEMM으로 같은 선형 연산을 구성한다.
따라서 꽉 찬 타일의 핵심 곱 수는 **20→8**, 비율은 0.4다. 변환·할당·메모리 이동은 별도로 필요하다.

유한 보간점은 p={0, 1/2, -1/2, 1, -1, 2, -2}이며 infinity 성분을 추가한다.
P(t)=∏(t-p_i)라 두면 Bᵀ의 유한 행은 P(t)/(t-p_i)의 계수에 마지막 0을 붙인 것이다.
G의 유한 행은 G_ir=p_i^r/P′(p_i), r=0…4이며 Aᵀ의 유한 열은 p_i^j, j=0…3이다.
Infinity 성분은 Bᵀ에 P의 계수, G에 마지막 tap 선택, Aᵀ에 마지막 출력 선택을 더한다.

\[
U_r=G_rW,\qquad V_r=B_r^\top X,\qquad
M_r=U_rV_r,\qquad Y=A^\top M.
\]

실제 H=ceil(12800/(81Q)), 변환 열 수 Nw=8Q·ceil(H/4)다.
오른쪽에 (-H) mod 4개의 추가 zero tail을 두고, 역변환 뒤 실제 H만 저장한다.
곱 수 비율은 8·ceil(H/4)/(5H)이므로 짧거나 타일에 맞지 않는 H에서는 0.4보다 커진다.

| Q | H | Nw | 새 곱 수 / 기존 곱 수 |
|---:|---:|---:|---:|
| 2 | 80 | 320 | 0.4000 |
| 3 | 53 | 336 | 0.4226 |
| 5 | 32 | 320 | 0.4000 |
| 7 | 23 | 336 | 0.4174 |
| 11 | 15 | 352 | 0.4267 |
| 17 | 10 | 408 | 0.4800 |
| 23 | 7 | 368 | 0.4571 |
| 37 | 5 | 592 | 0.6400 |

저장·계산 순서는 **FP32 transform → Half U/V → FP32 누적 bmm → Half M → FP32 inverse → Half output**이다.
Bias는 이미 Half로 반올림된 Conv 출력에 별도로 더하고 다시 Half로 반올림한다.
dW는 Z=A·dY, dU=Z·Vᵀ, dW=Gᵀ·dU라는 adjoint를 사용한다.
한 bmm reduction이 모든 batch·tile·period를 포함하며, batch별 Half dW를 따로 합산하지 않는다.
Z/V/dU의 Half 저장 때문에 오차가 추가되므로 곱 수 절감만으로 수치 통과를 가정하지 않았다.

근거: [수치 prototype](bench/verify_v7_winograd_screen.py), [F4 수치 결과](results/v7_winograd_tile4_screen.json),
[전체 MPD 수치 스크린](results/v7_winograd_tile4_mpd.json), [실제 HIP 구현](src/v7_winograd.hip).

## 4. dX 가중치 변환: transpose 대신 배치를 유지

처음 dX 변환은 가중치의 CI/CO를 교환한 순서로 저장하면서 비연속 접근 비용이 컸다.
최종 방식은 tap만 뒤집고 U를 [alpha, original_CO, original_CI]로 연속 저장한 뒤,
bmm(U.transpose(1,2), V)로 채널 transpose를 표현한다. 이에 따라 GEMM key도 NN과 별개의 NT가 된다.

같은 1024×1024, m4 가중치 변환만 측정한 결과 **0.113665→0.024870 ms**였다.
전체 Conv 시간과 구분해야 하는 kernel-only 수치이며, 대칭 순서로 비교했다.
54개 shape/mode/tile 사례에서 원래 변환과 Half bit가 같고, guard·입력 불변·각 구현의 반복성을 통과했다.
[reverse-only 결과](results/v7_winograd_weight_reverse.json)에 aligned timing과 offset=17 correctness 조건이 구분돼 있다.

LDS tiled transpose 시도는 다른 결과다: m4 **0.284071 ms 대 scalar 0.124046 ms**로 느렸고 교차 구현 bit 비교도 실패했다.
이를 최종 경로로 쓰지 않았다. 교차 구현 bit 불일치만으로 비결정적 실행이라고 단정하지 않는다.
[탈락한 tiled 실험](results/v7_winograd_weight_tiled.json)과 위 reverse-only 통과 결과를 각각 보존했다.

## 5. 오프라인 GEMM 선택과 실제 Conv 비용

[Winograd 튜너](bench/tune_v7_winograd.py)는 8 period × FWD/dX/dW의 24개 전체 Conv를 다룬다.
Nw 재사용을 고려하면 고유 bmm signature는 NN/NT/TN 각 6개, 총 18개다.
탐색은 기존 CSV와 분리한 프로세스에서 1e-3 allclose filter, 후보당 최대 100ms/20 iterations로 제한했다.
그 다음 새 프로세스에서 tuning/recording을 끄고 전체 Conv 비용·FP32 오차·16회 반복성을 검사했다.

1e-3은 Half GEMM 후보 탐색의 elementwise filter다. 최종 Conv 0.002와 MPD D-step 0.0007 기준을 완화한 값이 아니다.
기존 1e-5 filter는 Half 마지막 bit 차이도 거절할 수 있었다. 거절 후보가 많다는 것과 빠른 해법이 없다는 것은 구분했다.
선택은 Default 제외, 전체 Conv 절감 ≥2% 또는 ≥0.005ms, 같은 key를 쓰는 모든 측정 case의 비회귀를 요구했다.
18개 중 10개 새 행이 남았고 기존 46행과 합쳐 56행을 만들었다.

- 최종 표: [gfx1030_torch211_rocblas56_winograd.csv](src/tuning/gfx1030_torch211_rocblas56_winograd.csv).
- SHA-256: **1f42809758758fcbf5ed3542d9926d17e14afa320ff49cd213c9301d1d0111ba**.
- 기존 46행 표 SHA: eabec977d2158186a6332161f521561bb8526ea06dcade1220570be483be86ce.
- 선택 및 제외 근거: [selection.json](results/v7_winograd_tuning/selection.json), [replay.json](results/v7_winograd_tuning/replay.json).
- 24개 전체 Conv의 FP32 NRMSE는 모두 ≤0.002, 최대 0.001624341이며 세 비교 arm 모두 16회 비트 반복성을 통과했다.

아래는 별도 오프라인 replay의 전체 C++ 호출 ms/call이다. 할당·변환·bmm·역변환을 포함한다.
각 칸은 기존 BGEMM+46행 → 최종 선택한 Winograd 경로의 측정값이다.
채택된 새 CSV 행은 tuned arm, 나머지는 default arm의 값을 사용하며 epoch 시간으로 합산하지 않았다.

| Q | FWD ms | dX ms | dW ms |
|---:|---:|---:|---:|
| 2 | 0.3975 → 0.2199 | 0.3663 → 0.2251 | 0.4188 → 0.2058 |
| 3 | 0.4514 → 0.2523 | 0.4008 → 0.2426 | 0.4181 → 0.2258 |
| 5 | 0.4545 → 0.2499 | 0.3908 → 0.2415 | 0.4459 → 0.2163 |
| 7 | 0.4921 → 0.2541 | 0.4371 → 0.2424 | 0.4260 → 0.2264 |
| 11 | 0.4940 → 0.2525 | 0.4377 → 0.2410 | 0.4359 → 0.2337 |
| 17 | 0.4899 → 0.3274 | 0.4363 → 0.3140 | 0.4645 → 0.2760 |
| 23 | 0.4955 → 0.2531 | 0.4387 → 0.2419 | 0.4275 → 0.2432 |
| 37 | 0.5463 → 0.3726 | 0.4802 → 0.3575 | 0.4786 → 0.3625 |

Q11 forward 숫자는 직접 BGEMM 호출과의 비교다. 실제 학습은 기존 native forward를 유지하므로 이 칸을 학습 절감량에 넣지 않는다.

런타임은 validator 키 집합·값과 실제 로드된 solution을 확인하고, enabled=true/tuning=false/record=false를 기록한다.
자동 출력 경로는 별도 private CSV이며 입력 표의 SHA 변경은 실패다. A arm은 CSV를 전달하지 않고 명시적으로 끈다.
[공식 검사 결과](results/v62_op_verification.json)에도 56행 로드·위 SHA·실제 flags·입력 불변 증거가 있다.

## 6. 최종 검증과 실제 학습

최종 build job은 c7fb1287-c2e3-4de8-ab82-0a39e01f8de6이며 exit code 0이다.
121개 kernel의 VGPR/SGPR spill·nonzero scratch·compiler warning은 모두 0이고 C++ stderr도 0 byte다.
[최종 빌드 증거 및 전체 source/binary manifest](results/v7_final_build.json)의 SHA는
942452c3c2f21c67161227b5e3c4fd7c913605767fa84f41c37fcdcb5e63ae03이다.
현재 구현에 대해 독립적인 두 소스 검토를 거친 뒤 실제 GPU 검사를 수행했다.

| 검증 | 결과 | 근거 |
|---|---|---|
| 공식 operator suite | 38개 항목 통과, 최대 Conv NRMSE 0.001622 ≤0.002 | [v62_op_verification.json](results/v62_op_verification.json) |
| 전체 MPD D-step | **0.0005572645676940814 ≤0.0007** | 같은 공식 결과의 raw 값 |
| Exact AdamW | G/D FP64 reference 대비 최대 오차 0, found_inf skip 및 resume/fallback 통과 | 같은 공식 결과 |
| 전체 MPD G-step | native/FP32 0.004786, HIP/FP32 0.004321, HIP/native 0.003835; finite | 같은 공식 결과 |
| 후보 단독 6epoch | median 6.256 s/ep, CLI 63.11s, nonfinite loss 0 | [실제 학습 summary](results/applio_train_ab/v7_winograd_20261127/summary.json) |
| 정식 ABBA 6epoch ×4 | B pooled median 6.285 s/ep, B CLI 평균 63.155s, 모든 arm nonfinite loss 0 | [정식 결과](results/v7_formal_abba_summary.json) |
| 저장 모델·파일 보존 | 실제 export CPU load 및 finite 통과, 추적 파일 238개·source·CSV 불변 | 같은 학습 summary |

G-step은 다층 AMP 네트워크 결과이므로 개별 Conv의 0.002 기준을 그대로 적용하지 않는다.
이번에는 native G-step을 전역 HIP patch 전에 계산하도록 검사 순서를 바로잡아 독립적인 대조를 확보했다.
D-step 0.0007은 반올림하지 않은 raw 값에 실제 assertion을 건다.

단독 후보 6epoch 원시 시간은 [9.8909693, 6.3301692, 6.2496636, 6.2478559, 6.2873065, 6.2627478]초다.
AMP의 D/G nonfinite-gradient 관측은 5/10, 마지막 scale은 64, peak VRAM은 4.823GB였다.
이 수치를 nonfinite loss 0과 혼동하지 않는다.
학습 summary SHA: 1ee876f4319fa79cfbd1828a8a00050ffcf1e704605e8d637469d10bc0be4275.

검사 과정에서는 storage_offset가 있는 연속 Half 입력의 16-byte vector-load guard 누락을 수정했고
[unaligned regression](results/v7_unaligned_regression.json)을 통과했다.
C++ autograd의 초기 undefined Tensor 입력은 실제 device metadata 예외가 났으며 OptionalTensor로 수정했다.
하네스는 시작/종료 artifact, 전체 tracked-file hash, 실제 hook·shim 실행, export tensor finite를 확인한다.
기존 CN bias-gradient summation과 D real/fake 각각의 Half→FP32 gradient 복원 경계도 유지했다.
초기 Q5 backward의 CN/BCL bias bit 불일치는 같은 CN reducer를 사용하도록 고쳤다. 최종 바이너리에서 해당 m2/m4 두 경우를 다시 실행해 정확도·db bit equality·16회 반복성을 모두 통과했다([복구 검증](results/v7_winograd_db_final.json)).

## 7. 탈락한 실험과 코퍼스에서 이어받은 제한

| 시도 | 판단과 기록 |
|---|---|
| 큰 MPD implicit GEMM | 기존 GEMM보다 느려 채택하지 않음. [측정](results/v7_implicit_mpd.json) |
| GEMM 피연산자·출력 배치 교환 | 큰 MPD에서 2–3배 느린 경우가 있어 제외. [측정](results/v7_layout_mpd_full.json) |
| C64/C128 multi-r dW 확대 | 미시 회귀를 확인해 검증된 C32 분기만 선택. [측정](results/v7_dw_full.json) |
| packed-X, padding, N-split, split_t 조정 | 일부 국소 개선을 전체 학습 개선으로 취급하지 않았고 최종 경로에서 제외. [packed](results/v7_packedx.json), [padding](results/v7_padded_mpd.json), [N-split](results/v7_split_gemm_mpd.json), [split_t](results/v7_split_t_c128_d1.json) |
| 잘못 추정한 C256/T1600 | 실제 C256/T320 개선 근거에서 제외. [실제 shape 재측정](results/v7_layout_c256k11_t320.json) |
| LDS tiled dX weight transpose | 느리고 교차 구현 bit 불일치. reverse-only + transposed bmm로 대체. §4 참조 |
| feature_loss/grad_norm 추가 fusion | grad_norm은 이미 foreach 경로였고 작은 kernel 합을 큰 wall-time 이득으로 가정할 근거가 없어 구현 확대를 멈춤. [분석](results/v7_remaining_bottlenecks.md) |

MIOpen V4R1 forward와 HIP WRW53은 기존 코퍼스의 오류 사례 때문에 계속 비활성화했다.
기존 solver84의 K3 dX 실패는 다른 문제이며 이번 커스텀 K5 Winograd의 실패 증거로 대신 쓰지 않았다.
기존 B-prime ResBlock fusion의 수치 통과 뒤 청감 탈락도 유지한 제한이다. 해당 fusion은 켜지 않았다.
근거는 [handoff](HANDOFF_FOR_GPT6PRO.md) 및 [코퍼스·외부감사 경로 기록](results/v7_corpus_findings.md)에 있다.

## 8. 프로파일 예산을 바로잡은 부분과 미구현 후보

역사적 raw profile에서 이름이 확인되는 DirectHIP im2col/col2im/transpose 여섯 계열의 합은 **10.1000682 ms/step**이다.
handoff의 28.86 ms/step “Im2Col/Col2Im/Misc” 전체를 제거 가능한 변환 비용으로 간주하지 않았다.
5개 profiled step의 GPU μs를 5000으로 나누고 parent operator와 kernel row를 중복 합산하지 않았다.
[코퍼스 분석](results/v7_corpus_findings.md)에는 raw 파일 전체 경로·SHA·추출 정의가 있고,
[새 profile 집계](results/v7_fourflags_profile_findings.json)는 현재 실험 초반의 활성 kernel과 CPU self 비용을 분리한다.
CPU self time과 device time의 합, profiler를 켠 epoch 시간은 실제 정상 학습 wall time의 절감량이 아니다.

S3/K5의 polyphase 분해는 두 길이-2 필터와 한 직접 항으로 구성할 수 있다.
[Stride-3 타당성 기록](results/v7_stride3_feasibility.md)의 정확한 유리수 항등식 검사는 통과했지만 HIP 구현·GPU 실험은 하지 않았다.
이전 profile의 15.0507424 ms/step GEMM에 같은 throughput을 가정한 낙관적 절감 예산은 **3.3973071 ms/step**이다.
새 변환·packing·allocation·GEMM geometry 비용을 빼기 전 값이고, 최신 Tunable 이후의 남은 예산은 더 작을 수 있다.
이 수치를 측정된 개선이나 엄격한 wall-time 상한으로 보고하지 않는다.

## 9. 재현과 남은 완료 조건

GPU가 유휴 상태일 때 repository root에서 다음 한 명령으로 build → 공식 검증 → 직렬 ABBA를 재현한다.

~~~bash
bash bench/run_v7_gates.sh v7_math_abba_repro
~~~

[재현 스크립트](bench/run_v7_gates.sh)는 6개 opt-in flag와 최종 56행 CSV를 지정하고
./build.sh → bench/verify_v62_ops.py → bench/bench_applio_train_ab.py --only abba --epochs 6 순서로 실행한다.
applio-lab tracked 파일을 수정하는 단계는 없다.

### 최종 정식 ABBA — 수치·안정성 게이트 통과, 속도 목표 미달

Job: 98619b69-6234-40a8-86f8-dfce0f0fa9ef. Tag: v7_math_abba_20261127.
실행 순서는 base_1 → hip_1 → hip_2 → base_2이며 모두 6epoch, 186step을 완료했다.

| Arm | Steady median s/ep | 6ep CLI wall s | Nonfinite loss | D/G AMP gradient backoff | 저장 모델 |
|---|---:|---:|---:|---:|---|
| A1: v1.0 B+native | 11.406 | 93.41 | 0 | 5 / 11 | CPU load·finite 통과 |
| B1: 최종 후보 | 6.290 | 63.90 | 0 | 5 / 11 | CPU load·finite 통과 |
| B2: 최종 후보 | 6.285 | 62.41 | 0 | 5 / 10 | CPU load·finite 통과 |
| A2: v1.0 B+native | 11.496 | 93.88 | 0 | 5 / 10 | CPU load·finite 통과 |

A의 pooled steady median은 11.436초, B는 **6.285초**다. B 원시 중앙값은 6.284919619560242초, 원시 평균은 약 6.302초다.
A/B steady speedup은 1.820배이며, CLI 평균은 A 93.645초 / B 63.155초로 CLI speedup은 1.483배다.
이는 v1.0 대비 비교이며, v6.2 대비 1.820배라는 뜻이 아니다.

모든 arm에서 실제 저장한 457개 weight tensor를 CPU로 읽어 finite와 epoch/step을 확인했다.
전체 applio-lab tracked 238개 파일, 빌드 소스·HIP/C++ 바이너리·hook·하네스, 입력 CSV가 실행 전후 동일했다.
B의 최대 VRAM은 4.823GB였다. A는 새 flag와 Tunable을 명시적으로 끄고, B는 여섯 flag와 불변 56행 CSV를 사용했다.

정식 결과의 보존 사본은 [results/v7_formal_abba_summary.json](results/v7_formal_abba_summary.json)이다.
원본 경로는 results/applio_train_ab/v7_math_abba_20261127/summary.json이며 두 파일의 SHA는 같다:
**5dee23787c9613aafacbce6e4b87388784abe2da6b34f9b00a3f25e56341552b**.

빌드·수치·안정성 검증은 완료됐고 **6초 미만이라는 성능 목표는 미달**이다.
장기 100–200epoch 비교와 사람의 음성 청감 검증은 미실시이며, 이 보고서는 최종 품질 승인이나 운영 채택을 선언하지 않는다.
