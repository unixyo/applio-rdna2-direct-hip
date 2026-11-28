# REPORT_APPLIO_V10 — final08 검증과 RDNA2 최적화 결과

작성 기준: 2026-11-28 KST. **final08 단일 frozen build의 모든 정식 측정과 CPU WAV 평가를 완료했다. 요청된 45-case FP32 autograd, fresh-v9 ResBlock parity, MPD, ExactAdamW, cache/universal 및 9-case 추론·실제 pipeline 5 cases의 음성 기준은 통과했다. 273.9181875초 전체 로컬 녹음의 primary E2E는 10.034111295000912→5.619007954999688초로 44.000940493861876% 줄었다. 동일 binary의 shared-input만 켜고 끈 실험에서는 2.0181569563440194% 감소와 파형 차이 0을 확인했다. 두 학습 ABBA의 총 48 epochs·1,488 steps에서 nonfinite loss는 0이었다. 다만 v9 대비 추가 학습 가속은 작고, 5.91 s/epoch 및 4초 추론 18 ms 목표는 미달했다.**

**추가 whole-block 진단의 한계도 공개한다.** FP32와 비교한 전체 nonlinear ResBlock gradient는 최대0.024648392781194538, native FP16과의 비교는 최대0.024666257201940524로 일부 값이0.002를 넘었다. 요청된45-case FP32 Conv/autograd gate와, fresh-v9 실행을 기준으로 한 ResBlock parity gate는 별도로 통과했다. 핸드오프§0.1은45-case autograd0.002를, §3은 Op/ResBlock/autograd parity를 명시하며 whole-block FP32 reference를 별도 지정하지 않는다. 이 문서는 추가 진단 실패를 숨기지 않되 사용자가 지정한 reference 범위를 확대해서 서술하지 않는다. 08의4초 추론18 ms 및 두 학습 비교의5.91 s/epoch 목표는 모두MISS다.

## 1. final08 동결과 기존 버전 보존

유일한 작업장은 `~/applio-rdna2-direct-hip`, 브랜치는 `main`, base는 사인오프된 v9.0의 `e6932c05c3d1406c922c6e66205ecafef89462bc`다. 원본 applio-lab, github-export, rdna2-study 및 이전 applio-v9는 읽기 전용으로 참조한다.

final08 frozen manifest (`results/v10/final08/frozen_manifest.json`)는2026-11-28T11:25:57.746908+00:00에 source·binary·preset·bench101개 artifact를 고정했다. aggregate SHA-256:

`5c378f6c4ee09a8c260f7361ae0e0a67a9b0c4f3d7f16dc3750e6df3a1d3c5cd`

manifest 파일 자체의 SHA는 `db192d4b3c5d38694d527f83b83cf518947b4f8f0b3ef9fef7becb1a00ca6ba4`다. final07과 비교하여 변경된 artifact는 정확히 다음 두 개다.

| Artifact | final08 SHA-256 | 변경 이유 |
| --- | --- | --- |
| `src/v7_winograd_cpp.h` | `f3a2ebb66a8a38e60b68eed084ef819d8ba6c7223cc3ac8efc51350a5d77b5c8` | v10-off legacy K5 cache 동작 복원 |
| `src/applio_hip_cpp.cpython-312-x86_64-linux-gnu.so` | `d558ffaaabf24d7f922296689a962acb062835fb064f636234450613db08d138` | 해당 C++ header를 반영한 재빌드 |

HIP binary `src/librdna2_applio_full.so`의 SHA는 `94d252f16d5e8ae175bd70a7cae3e4ffaddc549d48697c1fcea4c13f28bd4346`로07과 같다. Python hooks, numerical HIP kernels, policy mask, GEMM CSV도 바뀌지 않았다. 비교 대상 v9의 cache 동작이 복원됐으므로 07 v9 시간과 08 v10 시간을 섞지 않고 모든 formal arms를 다시 실행했다.

### Legacy K5 cache 복원 범위

`get_or_compute_wino_u` 첫머리에서 v10이 꺼져 있으면 `get_or_compute_wino_u_legacy`로 반환한다. legacy helper는 기준 커밋의 함수 본문을 가져와 원래16 live slots, version 접근 순서, expired-storage victim 선택, allocation·transform·metadata 갱신 순서를 보존한다. versionless input의 원래 `_version()` 예외 동작도 legacy 경로에서 유지한다. v10이 켜졌을 때의 versionless uncached 안전 처리·96/128-slot cache·예산·counter 경로는 guard 뒤에 그대로 남긴다. selector와 수치 transform은 변경하지 않았다.

적용 후 검증 (`results/v10/final08/legacy_compatibility_validation.json`)은 `applied:true`, 현재 legacy helper 본문과 `e6932c0` 함수 본문의 verbatim equality, 첫 dispatch guard의 v10-off 분기를 모두 확인했다. 이 파일의 SHA는 `a6941218003d43879960c1f2bab391c12e5bf18237c66f77f25fda8eca6625a1`이며, 실제 header SHA가 위 08 freeze와 일치한다. 이는 활성 source의 정적 동일성 검증이고 기존 모든 모드의 exhaustive runtime 검증을 뜻하지 않는다.

적용 전 제안 검증 (`results/v10/legacy_k5_proposal_validation.json`)은 base 본문 동일 및 guard 뒤 v10 본문 불변을 확인했던 `applied:false`의 개발 기록으로 따로 보존한다. 제안 diff (`results/v10/legacy_k5_compatibility_proposal.diff`)를 적용한 뒤 08을 다시 빌드하고 모든 formal 비교를 재측정했다.

### 현재 판정

| 항목 | final08 실측 상태 | 범위 |
| --- | --- | --- |
| gfx1030/gfx1031/gfx1032 빌드 | **PASS**, 각213 kernels, spill/scratch/warnings0 | 성능 GPU는 RX6900 XT 한 대 |
| 45-case FP32 Conv/autograd | **PASS**, 최대0.0011316059869116797 |36 active HIP +9 native fallback |
| 비정렬 T autograd9개 | **PASS**, 최대0.0011372350985557455 |9 active HIP,6 Coset+3 implicit |
| ResBlock fresh-v9 parity | **PASS15/15**, 최대0.00174829683356994 | 같은 FP16 실행 precision reference |
| 추가 whole-block FP32/native 진단 | **0.002 초과 관측** | FP32 비교15/15, native FP16 비교7/15 cases |
| MPD D-step | **PASS**,0.0005739097323776684 | 원래0.0007 기준 |
| ExactAdamW·unscale | **PASS**, 기존 FP64/raw-bit 계약 | 아래 상세 범위 |
| 72-weight cache·universal gear | **PASS**, warm hits72/eviction0 | flagship128 / universal96 slots |
| 9-case Synthesizer ABBA | **품질9/9 PASS, 모든 case 시간 감소** |32/40/48k ×1.37/4/9.63초, fresh controls |
| B8·두6-epoch training ABBA | **8 arms finite-loss·export PASS** |48 epochs·1,488 steps, nonfinite loss0 |
| 실제 pipeline 4 cases | **오디오·repeat·metadata PASS** | primary 30.58–46.56%, matched AMP 0.69–5.79% 시간 감소 |
| 273.9181875초 전체 녹음 | **8 chunks, 오디오·metadata PASS** | primary 10.034111295→5.619007955초, 44.000940% 감소; native controls 포함 |
| Shared-input off/on/on/off | **2.018157% 시간 감소, 파형 차이 0** | 동일 08 binary, resident 40k/4초, 8 waveform 비교 |
|5.91 s/epoch·4초18 ms 목표 | **두 학습5.91초 MISS / 추론18 ms MISS** | v10 steady5.993564248085022/5.974430680274963초,40k/4초21.95863545735677 ms |
| 보호 대상 최종 감사·PATCH | **PASS** | 보호 13 entries의 Git 상태 및 원본 238 source SHA 보존, patch apply/reverse/whitespace 검사 통과 |

## 2. final08 정확도·cache·resource 결과

Op 원자료 (`results/v10/final08/ops/summary.json`)는 논리7종과 fresh-process v9 reference1개, 총8 workers를 실행했다. 모든 report의 pass/artifact invariant가 true이고08 manifest의101개 artifact와 일치했다. raw forward shape34개는 B1..16 primitive와3 sample rates×3 durations×B4/B8 조합이며 최대 NRMSE0.0011436688502715925였다. 이 forward coverage를 모든 조합의 전체 모델 학습 검증으로 확대하지 않는다.

### Reference를 구분한 ResBlock 검증

ResBlock 결과 (`results/v10/final08/ops/resblock.json`)의 주 parity gate는 별도 fresh-process v9 composed FP16 실행이다.15/15가0.002 이내이며 최대0.00174829683356994였다. signed-zero backward와 masked fallback NRMSE는0, weight-norm gradient 및 frozen input으로부터 weight gradient를 얻는 hook 검증도 통과했다.

추가 진단은 다음과 같으며 주 parity 결과를 대신하지 않는다.

| 추가 reference 비교 | 최대 NRMSE | 일부 gradient가0.002를 초과한 case |
| --- | ---: | ---: |
| v10 whole-block 대 FP32 |0.024648392781194538|15/15|
| v10 whole-block 대 native FP16 |0.024666257201940524|7/15|
| native FP16 whole-block 대 FP32 |0.016253085008026635|15/15|

특히 nonlinear activation의 부호 경계와 backward의 작은 gradient는 같은 convolution forward 오차보다 크게 달라질 수 있다. 위 숫자를 “전체 block이 FP32와0.002 이내”라는 주장으로 바꾸지 않는다. 같은-precision v9 parity, isolated45-case FP32 gate, 실제 학습의 finite-loss, 최종 음성 파형 검증을 각자의 reference와 함께 보고한다. 수치 기준이나 테스트 코드를 이 설명에 맞춰 변경하지 않았다.

### ExactAdamW와 eval cache

AdamW 원자료 (`results/v10/final08/ops/adamw.json`)는1,048,589 elements×4 steps에서 기존 v7 FP64 kernel 대비 p/m/v raw-bit 일치를 확인했다. 기존 PyTorch FP64 reference와의 raw-bit 검증 범위는 p/v 전체 step 및 m step1이다. unscale은 raw-bit 비교이며 async8-step ring은 tolerance 비교이므로 서로 구분한다.

실제 HIP optimizer의 eval→step→eval에서 parameter version1→2와 FP16 shadow 갱신·Parameter identity 보존을 확인했다. found-inf skip은 version2→3으로 보수적 cache invalidation을 수행하면서 parameter·moments·step의 raw-bit 상태를 바꾸지 않았다. versionless/mutation/storage offset 및 inference scope 복귀도 검사했다. C128/K11 D1/3/5는 training true→inference false→training true로 돌아오며 K3/K7 선택과 thread-local scope도 보존됐다.

### Universal와 RX6900 XT gear

flagship cache (`results/v10/final08/ops/cache.json`) 및 universal cache (`results/v10/final08/universal/cache.json`) 모두72 weights를 재순회하여 hits72/misses72/entries72/evictions0을 기록했다. universal은 동일 RX6900 XT에서 강제한96-slot 분기다. 실제 gfx1031/1032 하드웨어에서 실행한 결과는 아니다.

| 본 RX6900 XT에서 관측한 설정 | 강제 Universal | 자동 Flagship |
| --- | ---: | ---: |
| U-cache slots |96|128|
| transform scratch budget |256 MiB|512 MiB|
| transformed-U cache budget |192 MiB|384 MiB|
| `split_t_target` 진단값 |64|80|

이 표의 universal transform256 MiB와 split hint64는 본 RX6900 XT에서 universal을 강제했을 때의 관측값이다. 실제 universal transform budget은 `min(256 MiB, max(64 MiB, totalVRAM/32))`로64–256 MiB 범위이며, split hint는 `max(8, min(64, CU))`라 다른 보드에서는 달라진다. 예산은 C++ transformed-U cache 및 transform buffer를 뜻하고 Python normalized-weight cache 예산이 아니다. `split_t_target`는 현재 dispatch나 실제 split 선택에 소비되지 않는 diagnostic hint다. Runtime은 gfx1030/80 physical CU/16 GiB 조건을 확인하여 flagship을 고른다. ROCm의 reported multiprocessor40과 physical CU80을 구분하여 기록한다.

Universal에서는 flagship용 bundled TunableOp CSV를 로드하지 않았으며 loaded rows0, enabled/tuning/record flags가 모두 false였다. unsupported signature에는 안전 fallback을 사용한다. [3 architecture resource manifest](results/v10/final08/build_manifest.json)의 gfx1030/1031/1032는 각각213 kernels, VGPR/SGPR spill0, scratch0, compiler warnings0이다.

## 3. 구현과 수학적 개선

v10은 `--v10` 또는 `APPLIO_HIP_V10=1` opt-in이다. 기존 v6.2/v7/v8/v9의 selector·수치 경로를 보존하며, 이번08의 legacy helper 복원은 그 범위를 다시 명확히 한 수정이다.

비선형 ResBlock은 `x_mask is None`일 때 LeakyReLU(0.1)를 Coset F(4,3) 및 implicit fdot2 입력 프롤로그에, conv2의 residual add를 출력 에필로그에 합친다. 1차 gradient를 지원하는 C++ autograd node가 전체 residual pairs를 담당하며, dW 계산에도 필요한 saved pre-activation x/h에서 backward의 부호를 다시 얻는다. 별도 packed1-bit mask나 floating sign tensor를 저장하는 구현은 아니다. 내부의 transform·GEMM·convolution·backward kernels는 여러 번 실행되므로 전체 block의 단일 autograd node를 단일 GPU launch와 구분한다. 지원하지 않는 입력 계약과 masked input은 기존 경로로 돌아간다. 세 residual pairs를 가진 실제 block과 개발 중 단일-pair crossover 시간도 구분한다.

K7/K11 Coset의 overlapping input windows를 공유하여 논리 입력·activation 계산을18→12,24→15로 줄였다. 이는 수학적 재사용량이며 곧바로 전체 모델의 속도 개선율은 아니다.08의 동일 binary off/on/on/off 실측 결과는 아래 별도 절에서 판정한다.

반올림 순서도 경로별로 유지한다. `H`를 FP16 rounding, `c`를 accumulated convolution 값, `b`를 bias, `r`를 residual이라 하면 Coset/C32는 `z=H(H(c)+b)`, C64 implicit은 기존 v7에 맞춘 `z=H(c+b)`이고 둘 다 마지막 residual은 `H(z+r)`다. 이를 모든 경로가 같은 two-round 식이라고 단순화하지 않는다.

추론에서는 수치 screening에 따라 C128/K11 Coset forward만 기존 경로로 돌리고 K3/K7은 유지한다. release masks는 training forward132382663, dx261957, inference forward132153287이며 FP32 M storage의 기본 mode는0이다. 실험 경로는 binary에 남아 있지만 기본 품질 판정에 다른 mode를 몰래 섞지 않는다.

실제 학습된 checkpoint의 품질 진단에서 eval WeightNorm이 주요 차이를 만들었다. v10 opt-in·eval·no-grad에서 원본 native WN을 사용하고, training/grad 및 기존 버전의 custom WN을 유지한다. versioned normalized weights·FP16 shadows·U-cache는 계속 재사용한다. source linear1의 별도 Half 곱셈/덧셈은 v10 eval/no-grad에서 addcmul로 합쳤다. final05/06의 원인 분리 raw 값과 실패 기록은 개발 부록7.7–7.8절에 있다.

원본 weight-norm parametrization과 Parameter identity를 영구 변경하지 않는다. train/grad 진입 시 eval cache를 지우고, 원본 parameter identity·version·storage·dtype/device와 parametrization 구조가 달라지면 무효화한다. 알려진 torch WeightNorm에만 이 cache를 적용하며 unknown/custom parametrization과 versionless inputs는 안전한 uncached 경로를 따른다.

임의 T는 ceil/tail 처리 및 shape·memory budget fallback으로 일반화했다. 실제 검증 범위 B1..16 primitive, B4/B8 ragged/autograd,32/40/48k 모델을 따로 기록한다.54개라는 초기 추정과 달리 실제40k 모델은12 ResBlocks×3 pairs×2 convolution으로 **72 weights**다.

실제 source pipeline은 FP32 Synthesizer를 쓰므로 primary는 v9 FP32 대 v10 scoped AMP, matched는 동일 AMP의 v9 대 v10이다. source default chunk 정책은 유지한다. per-chunk `empty_cache()`만 함수의 private CUDA view에서 생략하고 pipeline 종료 purge 및 다른 threads/modules의 동작은 보존한다.

## 4. final08 성능과 실제 오디오 결과

### Synthesizer.infer

08 정식 inference ABBA (`results/v10/final08/inference/summary.json`)는 native FP32/native FP16 controls와 A1/B1/B2/A2의6개 fresh workers를 사용했고 **9개 case 모두 기존 오디오 기준을 통과했다.** resident-model의 원래 `Synthesizer.infer` 시간이며 HuBERT/RMVPE와 WAV I/O는 포함하지 않는다. 모든 worker의 loaded artifact는08 freeze와 일치했고 전후 VRAM gate도 통과했다. 종료 VRAM은 모든 worker가 같은 값은 아니며 일부는 약31.0742 MiB였다.

|Sample rate|입력 길이|v9 중앙값 ms|v10 중앙값 ms|시간 감소|오디오|
| --- | ---: | ---: | ---: | ---: | --- |
|32k|1.37 s|13.011192|11.180818|14.067690%|PASS|
|32k|4.00 s|22.403893|19.706694|12.038977%|PASS|
|32k|9.63 s|55.786867|44.785358|19.720608%|PASS|
|40k|1.37 s|15.428072|13.820111|10.422304%|PASS|
|40k|4.00 s|22.756909|21.958635|3.507830%|PASS|
|40k|9.63 s|73.877625|57.225618|22.539986%|PASS|
|48k|1.37 s|15.362272|13.912069|9.440026%|PASS|
|48k|4.00 s|31.016386|27.903127|10.037465%|PASS|
|48k|9.63 s|73.123531|60.661035|17.043072%|PASS|

**40k/4초는22.7569091796875→21.95863545735677 ms**, 시간 감소3.507830154031899%였다.32k/4초19.706693522135417 ms와48k/4초27.90312703450521 ms도18 ms 이상이다. 따라서4초18 ms 목표는 세 sample rates 모두MISS다.1.37초 case의18 ms 미만 시간을4초 목표 달성으로 대신 제시하지 않는다.

반올림 전 FP32-reference SNR 최저는43.152817993016875 dB, native FP16 pair 최저57.14905070959855 dB였다. native floor 대비 가장 큰 추가 SNR 손실은0.2925792853990572 dB로 기존0.5 dB 기준 안이었다. native 대비 Multi-STFT magnitude NRMSE 평균의 최댓값은0.0009053420424461111, fresh-process v10 반복 NRMSE는9개 모두0이었다. finite·FP32 SNR40 dB·native pair55 dB·relative0.5 dB·unmodified native pair·cross-process repeat 게이트를 그대로 적용했다.

각 v10 case에서996 ResBlock calls와 U-cache eviction0을 기록했고 FP32 M 경로의 calls는0이었다. 실제 fused 실행과 기본 mode0의 오디오 결과를 확인한 것이다. 이 resident infer 개선율을 실제 pipeline E2E 개선율로 재사용하지 않는다.

### 두6-epoch 학습

동일 B8·dataset·config,31 steps/epoch의 v9-v10와 v1-v10을 각각 symmetric ABBA로 완료했다. signed-off steady window는 **epochs3–6**이다. B4/B8은 별도 primitive/ragged coverage이며 이 두 학습 비교의 차이를 뜻하지 않는다. v1은 DirectHIP off control로 v6.2와 다르다. v1 대비 전체 stack 효과를 v9에 추가한 v10 효과로 부르지 않는다.

#### v9-v10: finite-loss PASS, 추가 속도 차이는 작고5.91초 목표 미달

08 v9-v10 학습 원자료 (`results/v10/train/final08_v9_v10/summary.json`)의 네 arms는 각각6 epochs/186 steps를 완료했다. 모든 raw step 및 epoch-final loss는 finite, **nonfinite loss0**, 각 export의 generator457 tensors는 finite였다. loaded binary·hook 등5종 SHA가08과 일치하고, source/artifact/CSV 전후 불변 및 VRAM gate를 통과했다.

|Arm|Preset|epochs3–6 중앙값 s|Nonfinite loss|D/G nonfinite grad 총수|
| --- | --- | ---: | ---: | ---: |
|A1|v9|6.089445948600769|0|5/10|
|B1|v10|5.943323731422424|0|5/11|
|B2|v10|6.012734413146973|0|5/10|
|A2|v9|5.984930157661438|0|5/10|

pooled steady 중앙값은 **6.011980652809143→5.993564248085022 s/epoch**,1.0030726966395673배, 시간 감소0.30632840968168873%다. steady 평균은6.029222667217255→5.98084682226181초, CLI wall 평균은59.08803000750049→58.037941005501125초였다. 중앙값 차이 약0.0184초는 arm 사이의 변동보다 작다. 따라서 이 측정만으로 뚜렷한 v9 대비 추가 훈련 가속을 주장하지 않는다. **5.91 s/epoch 목표도 미달**이다.

각 v10 arm은2,232 fused ResBlock calls를 기록했다. 위 D/G 수치는 AMP gradient overflow/backoff이며 finite-loss 기준과 다른 지표다. nonfinite loss0를 gradient overflow0으로 바꾸어 표현하지 않는다. 이 검증의 finite export 대상은 generator457 tensors이며 별도로 optimizer-state 전체 tensor scan을 했다는 뜻은 아니다.

#### v1-v10: 전체 stack의 효과

08 v1-v10 학습 원자료 (`results/v10/train/final08_v1_v10/summary.json`)도 네 arms의6 epochs/186 steps, nonfinite loss0 및 각457 tensors의 finite export를 확인했다. loaded5종 SHA는08 snapshot과 같고 source/artifacts/CSV가 변하지 않았다.

|Arm|Preset|epochs3–6 중앙값 s|CLI wall s|Nonfinite loss|
| --- | --- | ---: | ---: | ---: |
|A1|v1|11.65428364276886|93.49251331600317|0|
|B1|v10|5.968531131744385|59.5891238990007|0|
|B2|v10|5.974430680274963|57.06549968000036|0|
|A2|v1|11.623143792152405|91.72886985800142|0|

pooled steady 중앙값은 **11.623143792152405→5.974430680274963 s/epoch**,1.945481404701388배, 시간 감소48.59884049349266%다. steady 평균은11.635086745023727→5.992406338453293초, CLI wall 평균은92.6106915870023→58.32731178950053초로1.587775756256833배였다.

이 결과는 기존 v9까지의 최적화를 포함한 **v1 대비 전체 HIP stack 효과**다. v10의 v9 대비 증분으로 바꾸어 표현하지 않는다.5.974430680274963초는 이 비교에서도5.91초보다 길다.

두 비교를 합친8 arms는 총48 epochs·1,488 steps에서 nonfinite loss0이며, 모든 최종 export가 epoch6/step186·457 finite generator weights였다. 네 v10 arms는 각각2,232 ResBlock calls/6,696 pairs/fallback0을 기록했다.8 arms 모두 전후 VRAM17,182,720 bytes(16.38671875 MiB)로 gate를 통과했다. GradScaler의 D5/G10–11 backoff가 있으므로 gradient nonfinite0인 결과로 해석하지 않는다.

### 실제 RMVPE + HuBERT + Synthesizer

08 pipeline 원자료 (`results/v10/final08/pipeline/summary.json`)와 전체 녹음 원자료 (`results/v10/final08/full_song/summary.json`)를 모두 측정한 뒤, 모든 GPU timing이 끝난 상태에서 4-case CPU 품질 평가 (`results/v10/final08/pipeline/quality_assessment.json`) 및 전체 녹음 CPU 품질 평가 (`results/v10/final08/full_song/quality_assessment.json`)를 수행했다. 두 평가의 `all_measured_gates_pass`, 현재 artifact·worker 기록과 freeze의 일치, input manifest SHA 일치가 모두 true였다. 평가 파일 SHA는 각각 `119271923ed631120ef9c5a4e4dfb69cb37c71e8662ee5505da033ccc2fef1e2`, `96430707fed48e9a580e7f1ebdffabc9a951aae98c94a96cc416ed19128155f8`다.

Primary는 원본대로 실행한 **v9 FP32 대 v10 scoped AMP**다. 네 clip/stress case는 primary와 matched AMP를 각각 A1/B1/B2/A2의 fresh-process ABBA로 측정했고, 각 case에 warmup 1회와 timed repeat 3회를 썼다. 전체 파일은 primary ABBA에 warmup 1회·timed repeat 1회이며, 별도의 native FP32/native AMP controls도 포함했다. 전체 파일의 matched v9 AMP ABBA는 수행하지 않았다.

E2E wall은 입력 WAV 읽기, 매 변환의 fresh RMVPE loading/F0, HuBERT features, Synthesizer, 청크 결합, 종료 purge 및 WAV 쓰기를 포함한다. resident HuBERT/Synthesizer setup과 seed reset은 제외한다. 아래 중앙값은 두 arms의 원시 timed samples를 합친 pooled median이다.

| Case | 실제 청크 수 | Primary v9 FP32 s | Primary v10 AMP s | 시간 감소 |
| --- | ---: | ---: | ---: | ---: |
| stock16 | 1 | 0.866218663 | 0.601343890 | 30.578281% |
| stock60 | 2 | 2.355040874 | 1.362351472 | 42.151685% |
| short16 | 4 | 1.016537835 | 0.657605652 | 35.309279% |
| short60 | 15 | 2.917516054 | 1.559117745 | 46.560097% |
| stockfull, 273.9181875초 전체 입력 | 8 | 10.034111295 | 5.619007955 | 44.000940% |

Primary에는 precision 전환의 효과도 들어 있다. 같은 AMP에서의 추가 경로 효과를 보는 matched ABBA는 별도로 다음과 같다.

| Case | Matched v9 AMP s | Matched v10 AMP s | 시간 감소 |
| --- | ---: | ---: | ---: |
| stock16 | 0.633886805 | 0.629493001 | 0.693153% |
| stock60 | 1.447352985 | 1.363497573 | 5.793708% |
| short16 | 0.694155608 | 0.667419318 | 3.851628% |
| short60 | 1.656692630 | 1.564115230 | 5.588085% |

특히 stock16의 matched 개선은 0.6931527782558344%로 작다. primary의 30–46%를 새 fused kernels만의 기여로 해석하지 않는다. stock16/stock60은 source default chunk 정책이고 short16/short60은 짧은 청크 stress 조건이다. production chunk policy를 변경해서 얻은 결과가 아니다.

#### 실제 WAV의 수치 기준

다섯 case 모두 finite/shape/chunk, FP32-reference SNR 40 dB 이상, native AMP pair SNR 55 dB 이상, native AMP 자체의 FP32-reference SNR보다 추가 손실 0.5 dB 이하, 독립 반복 NRMSE 0.002 이하 기준을 통과했다. 같은 seed라도 source의 dtype을 따르는 `randn_like` 때문에 FP32/AMP latent noise가 동일하다고 보장하지 않는다. native controls와 matched AMP를 함께 두고 실제 출력 오차를 평가했다. 아래 native floor 손실은 `SNR(nativeAMP, nativeFP32) - SNR(v10, nativeFP32)`이며, Multi-STFT는 magnitude NRMSE의 평균이다. 새로운 STFT threshold를 임의로 만들지는 않았다.

| Case | v10 대 native FP32 SNR dB | v10 대 native AMP SNR dB | Native floor 추가 손실 dB | STFT NRMSE 평균, native AMP 기준 | STFT NRMSE 평균, FP32 기준 |
| --- | ---: | ---: | ---: | ---: | ---: |
| stock16 | 48.900844552 | 61.720754272 | 0.180485572 | 0.000554589 | 0.002090823 |
| stock60 | 50.436323958 | 61.471573701 | 0.098318050 | 0.000574199 | 0.002011320 |
| short16 | 48.854376899 | 61.671855969 | 0.331662476 | 0.000553598 | 0.001851361 |
| short60 | 52.129022231 | 61.088689788 | 0.143851264 | 0.000597024 | 0.001630602 |
| stockfull | 52.374382702 | 61.532517586 | 0.220814842 | 0.000563173 | 0.001586947 |

이 표는 반올림 전 값으로 판정한 결과다. 전체 녹음의 실제 FP32 SNR은 **52.37438270230142 dB**, native pair는 **61.532517586396565 dB**, native AMP 자체의 FP32 SNR은 **52.59519754469715 dB**여서 추가 손실은 **0.22081484239573257 dB**다. 네 clip/stress case의 같은 worker 내 독립 timed 반복과 모든 case의 fresh-process A1/A2·B1/B2 반복은 NRMSE 0이었다. 전체 파일은 timed repeat 1회이므로 같은 worker의 first/last 파일 일치를 독립 반복으로 세지 않고, 별도 fresh-process 반복 결과로 확인했다.

Primary·matched·control workers의 전후 VRAM은 모두 17,182,720 bytes로 gate를 통과했다. 실제 v10 경로 사용도 확인했다. stock16/stock60/short16/short60은 각 v10 arm에서 48/96/192/720 fused ResBlock calls, fallback 0을 기록했다. 이 counter는 case별 warmup과 timed 호출을 포함한다. 전체 파일은 각 v10 arm에서 **192 calls·576 pairs·fallback 0**, normalized-weight cache hits 1,080/misses 72, U-cache entries 24/misses 24/hits 288/evictions 0이었다. FP32 M mode/calls는 0이며 inference scope는 종료 후 복원됐다.

전체 파일의 실제 16k 단위 청크 길이는 `[613760, 723360, 626720, 519200, 681280, 654080, 630880, 190531]`이었다. 이 값은 모델에 전달되는 padding 포함 길이이므로 입력 파일 길이와 단순 합산 비교하지 않는다. warmup 1회와 timed 1회에 각각 8 chunks가 돌아 v10의 scoped Synthesizer AMP calls와 생략된 per-chunk purge가 각각 16회였다. RMVPE 자체 purge 및 pipeline 종료 purge는 보존됐다.

#### 입력과 직접 들어 볼 수 있는 전체 출력

입력 `assets/datasets/bench/full_recording_A.wav`는 48k/13,148,073 samples, **273.9181875초**이며 16/60초는 excerpt다. 원본 SHA는 `e8254976c59cf1294af7d2e81f178f8e12c01e2bd1b34b701944f917b3b47871`이다. stock chunk 설정 (1,6,38,41)과 stress (1,1,4,6)를 구분했다. **곡명·가수·음악/대사 분류는 확인하지 않았으므로 실제 음악 한 곡의 coverage로 단정하지 않는다.** `stockfull/full_song`은 이 전체 로컬 recording을 사용하는 harness 이름이다. 입력 manifest (`results/v10/pipeline_inputs/manifest.json`)

전체 녹음의 primary 원시 시간은 A1 10.030111328000203초, B1 5.534409723000863초, B2 5.703606186998513초, A2 10.038111262001621초다. pooled median **10.034111295000912→5.619007954999688초**, 1.7857442764559084배, 시간 감소 **44.000940493861876%**를 기록했다. 별도의 native AMP control은 있으나 전체 파일의 matched-v9-AMP ABBA는 없으므로, 전체 녹음에서 precision 효과와 커널 효과를 별도로 분리했다고 주장하지 않는다.

이미 저장된 아래 세 파일은 모두 **mono FLOAT WAV, 40,000 Hz, 10,955,200 samples, 273.88초**다. header와 파일 내용을 CPU에서 확인했다. 원본 입력의 273.9181875초와 출력 273.88초를 구분한다.

| 전체 출력 | 실제 저장 파일 | Peak | RMS |
| --- | --- | ---: | ---: |
| Native FP32 control | native_fp32/stockfull.wav (`results/v10/final08/full_song/native_fp32/stockfull.wav`) | 0.9813016653060913 | 0.2295572339207737 |
| Native AMP control | native_amp/stockfull.wav (`results/v10/final08/full_song/native_amp/stockfull.wav`) | 0.9814453125 | 0.22961979476479336 |
| v10 primary B1 | primary_b1/stockfull.wav (`results/v10/final08/full_song/primary_b1/stockfull.wav`) | 0.9814453125 | 0.2296453026668853 |

현재 source pipeline은 float waveform을 반환하며 int16 값을 그대로 FLOAT에 기록한 파일이 아니다. 값은 위 peak처럼 정상적인 ±1 범위에 있다. 이번 검증은 저장 WAV의 수치 평가이며 **주관적인 청취 판정은 수행하지 않았다.** 위 파일들은 동일 전체 구간을 사용자가 직접 A/B 청취할 수 있도록 연결한 원시 출력이다.

### Target3 inspect: RMVPE·HuBERT까지 관측한 기존 profile

08 operator profile (`results/v10/final08/pipeline/primary_b1/operator_profile.json`)은 `primary_b1`의 **short16·4개 청크를 대상으로 한 추가 untimed1회**다. 파일 SHA는 `0efd77a6e2406c891a131b468971ba48f0a9da2c30daffe4c2a240b7099bec21`이다. [하네스](bench/v10_pipeline_abba.py)는 WAV를 먼저 읽은 뒤 `pipe.pipeline(...)` 전체를 CPU+CUDA profiler의 `record_shapes=True` 범위에 넣는다.

이 범위에는 그 호출에서 새로 만드는 RMVPE의 load/device transfer·mel/F0 forward, 각 무음 청크의 HuBERT feature forward, Synthesizer 및 pipeline 내부 cleanup이 들어간다. resident HuBERT/Synthesizer setup은 앞서 끝났고, 이 pass의 WAV read와 최종 WAV write는 profiling 범위 밖이다. 따라서 앞의 실제 E2E wall과 동일한 timing scope가 아니며 latency 표본으로 사용하지 않는다.

저장된 JSON은 input-shape별 `key_averages`를 `device_self_us`로 정렬한 상위100개다. 하네스에서 RMVPE/HuBERT/Synth의 새 stage별 `record_function` annotation을 넣지는 않았다. 실제 관측된 대표 row는 아래와 같다.

|관측 row|Count|입력 shape 등 근거|개별 row의 device self time ms|
| --- | ---: | --- | ---: |
|`aten::miopen_rnn`|1|sequence [1,1824,384], hidden [2,1,256]|65.552773|
|`Op2dTensorLite`|18,244|실제 GPU kernel 이름, 별도 module attribution 없음|29.760345|
|Host→Device memcpy|755|실제 device-transfer events|16.969817|
|`aten::addmm`|12|[300,3072] × [3072,768], bias [768]|3.375486|
|`aten::addmm`|12|[327,3072] × [3072,768], bias [768]|3.242886|
|C32 fused implicit, residual epilogue|36|`c32_fused_implicit<true,true>`|6.699341|
|C64 fused implicit, residual epilogue|24|`c64_fused_implicit<true,true>`|6.664356|
|K7 shared input|48|`input_shared_kernel<7>`|3.701224|

RMVPE source의 BiGRU와 RNN shape가 일치하며, HuBERT config의 hidden768/intermediate3072/12 layers는 위 FFN projection shape와 일치한다. 이는 operator 이름·shape·실제 model 코드로 연결한 관측이다. module annotation을 통해 분리한 독립 stage별 GPU 총시간을 뜻하지 않는다. 특히 ATen parent와 실제 GPU kernel row는 같은 device work를 함께 표현할 수 있으므로 **표의 값이나 다른 inclusive rows를 더해 전체 시간·stage 비율·개선 기여율을 계산하지 않는다.** 이 단일 v10 profile만으로 해당 operator의 v9 대비 가속을 주장하지도 않는다.

#### 변경한 계산과 유지한 계산

RMVPE0Predictor (`runtime/applio/rvc/lib/predictors/RMVPE.py`)는 FP32 E2E model을 load하고 입력 audio를 `.float()`로 만든 뒤 원래 mel·Conv2d·BiGRU 계산을 수행한다. 하네스는 HuBERT도 FP32 `.float()` model로 load하고 source pipeline (`runtime/applio/rvc/infer/pipeline.py`)은 FP32 features로 호출한다. [v10 AMP adapter](src/v10_pipeline_hook.py)의 autocast는 `net_g.infer`에만 걸려 RMVPE/HuBERT를 감싸지 않는다. 두 모델의 architecture·weight·수치 precision은 변경하지 않았다. RMVPE 내부의 원래 `empty_cache()`도 유지하며, 생략 대상은 `voice_conversion`의 청크 종료 purge다.

따라서 이번 profile은 실제 E2E에 RMVPE/HuBERT의 GPU work와 transfer/launch 비용이 존재함을 확인한다. RMVPE Conv2d/BiGRU 또는 HuBERT attention/FFN을 새 kernel로 바꾸거나 낮은 precision으로 전환한 실험은 하지 않았고, 그 경로에서 추가 성능 이득을 검증했다고 표현하지 않는다. 이번에 채택한 개선은 Synthesizer의 v10 경로·cache와 청크 purge 범위에 한정한다.

### Shared-input 최종 ablation

[08 shared-input ABBA](results/v10/final08/shared_input/summary.json)는 같은 binary에서 `off/on/on/off`의 네 fresh processes를 사용했다. resident FP16 `Synthesizer.infer`, 40k·400 frames·4초를 각 arm의 warmup 5회 뒤 5 blocks×15 iterations로 측정했다. 최종 inference mask 132153287, FP32 M mode 0 및 다른 설정은 같고, 실제 profile/env의 shared flag만 0/1/1/0이었다.

| Arm | Shared input | 중앙값 ms |
| --- | --- | ---: |
| A1 | off | 22.39803670247396 |
| B1 | on | 21.938545735677085 |
| B2 | on | 21.936468505859374 |
| A2 | off | 22.380682373046874 |

Pooled median은 **22.389359537760416→21.93750712076823 ms**, 0.45185241699218537 ms 감소였다. 시간 감소 **2.0181569563440194%**, speedup 1.0205972544876996배이며 평균은 22.369566243489583→21.910614827473957 ms였다. 논리 입력/activation 재사용량 18→12와 24→15가 전체 모델에서 만드는 실제 기여는 이 수치로 보고한다. 개발 screen04의 3.177%는 당시 채택 근거로만 부록에 보존한다.

Matched/unmodified waveform의 on/off와 같은 mode의 fresh-process 비교 8개가 모두 160,000 samples에서 **NRMSE 0, max-abs 0, finite=true**였다. arm 내부 반복도 NRMSE 0이다. 네 workers의 101 artifacts가 08 freeze와 같고, artifact/VRAM gates가 통과했다. 각 arm의 U-cache는 entries 36/hits 2,844/misses 36/evictions 0, peak VRAM은 461.6533203125 MiB였다.

이 ablation에는 별도 native controls가 없으므로 여기서 독립적인 native-SNR gate 통과를 주장하지 않는다. native-reference 품질 근거는 위 정식 9-case inference 결과다. 21.93750712076823 ms이므로 이 ablation에서도 **4초 18 ms 목표는 MISS**다. 원자료 SHA: `ea58d9551d3776bbec8d17493e5be61833acd090ff2121dc906fb8ee2c14c192`.

## 5. 실행·재현과 원본 보존

모든 formal GPU 작업은 `bench/v10_guarded_job.py`의 단일 lease로 직렬화한다. 시작 VRAM100 MiB 미만·종료50 MiB 미만, 두 MIOpen solver 안전 설정, `PYTHONDONTWRITEBYTECODE=1`을 유지한다. guard가 `APPLIO_DIR=runtime/applio`, 앱 출력·cache·tmp를 작업장 내부로 지정한다. 원본 source venv는 읽기만 한다.

실제08 전체 측정 command는 다음과 같다. 이 coordinator는 지정된 final08 경로에 기록하는 실행 이력이며 재실행 시 이미 보존된 결과와 구분해야 한다.

```bash
cd ~/applio-rdna2-direct-hip
/usr/bin/python3 -B bench/v10_guarded_job.py --label formal08-measurements -- \
  ~/DevSpace/applio-lab/.venv-rocm10/bin/python -B \
  results/v10/run_final08_measurements.py
```

실행 완료 기록 (`results/v10/final08/measurement_progress.json`)의 ops→universal→infer→training 두 묶음→pipeline→전체 파일→shared-input, 총 8 stages는 2026-11-28 11:49:00.906 UTC에 모두 exit 0으로 끝났다. 각 stage의 전후 artifact·VRAM을 기록했고, 모든 GPU timing이 끝난 뒤 CPU WAV 평가를 수행했다. CPU 평가 시점에도 현재 101 artifacts가 08 freeze와 같음을 확인했다. [간결한 ops/infer/train 집계](results/v10/final08/concise_summary.json)는 품질·finite-loss와 5.91초/18 ms 성능 목표를 별도 항목으로 기록한다.

재빌드가 필요하면 측정 시작 전에 같은 작업장에서3 targets를 명시한다. 이후 source/binary/preset/CSV를 변경하지 않은 상태에서 비교한다.

```bash
GPU_ARCH='gfx1030;gfx1031;gfx1032' \
  /usr/bin/python3 -B bench/v10_guarded_job.py --label v10-rebuild-repro --cpu -- \
  /bin/bash build.sh
```

별도 재현은 새 결과 ID를 사용하여 원자료를 보존한다. 아래 예시는 이미 준비된 private runtime과 입력 manifest를 사용한다. 빌드를 바꿀 경우 위 재빌드를 먼저 끝내고, 아래 snapshot부터 모든 비교가 끝날 때까지 source/binary/preset/CSV를 동결한다.

```bash
cd ~/applio-rdna2-direct-hip
APPLIO_REPRO_ID=v10-repro-20261128-01
APPLIO_TASK_PY=~/DevSpace/applio-lab/.venv-rocm10/bin/python
APPLIO_REPRO_DIR="$PWD/results/repro/$APPLIO_REPRO_ID"
mkdir -p "$APPLIO_REPRO_DIR"

/usr/bin/python3 -B bench/v10_guarded_job.py --label "$APPLIO_REPRO_ID-freeze" --cpu -- \
  "$APPLIO_TASK_PY" -B - "$APPLIO_REPRO_DIR/frozen_manifest.json" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

root = Path.cwd().resolve()
assert root.is_dir()
sys.path.insert(0, str(root / 'bench'))
from v10_harness_common import frozen_artifacts, inside_repo

output = inside_repo(Path(sys.argv[1]))
artifacts = frozen_artifacts()
manifest = {
    'schema': 'applio_v10_reproduction_freeze',
    'artifacts': artifacts,
    'artifact_digest_sha256': hashlib.sha256(
        json.dumps(artifacts, sort_keys=True, separators=(',', ':')).encode()
    ).hexdigest(),
    'input_manifest_sha256': hashlib.sha256(
        (root / 'results/v10/pipeline_inputs/manifest.json').read_bytes()
    ).hexdigest(),
}
with output.open('x', encoding='utf-8') as handle:
    handle.write(json.dumps(manifest, indent=2) + '\n')
print(output)
PY

/usr/bin/python3 -B bench/v10_guarded_job.py --label "$APPLIO_REPRO_ID-ops" -- \
  "$APPLIO_TASK_PY" -B bench/verify_v10_ops.py \
  --output "$APPLIO_REPRO_DIR/ops/summary.json"

APPLIO_HIP_V10_GEAR=universal \
  /usr/bin/python3 -B bench/v10_guarded_job.py --label "$APPLIO_REPRO_ID-universal" -- \
  "$APPLIO_TASK_PY" -B bench/verify_v10_ops.py --groups cache \
  --output "$APPLIO_REPRO_DIR/universal/summary.json"

/usr/bin/python3 -B bench/v10_guarded_job.py --label "$APPLIO_REPRO_ID-infer" -- \
  "$APPLIO_TASK_PY" -B bench/v10_inference_audit.py \
  --output "$APPLIO_REPRO_DIR/infer/summary.json"

/usr/bin/python3 -B bench/v10_guarded_job.py --label "$APPLIO_REPRO_ID-v9-train" -- \
  "$APPLIO_TASK_PY" -B bench/bench_applio_train_ab.py \
  --comparison v9-v10 --only abba --epochs 6 --tag "$APPLIO_REPRO_ID-v9-v10"

/usr/bin/python3 -B bench/v10_guarded_job.py --label "$APPLIO_REPRO_ID-v1-train" -- \
  "$APPLIO_TASK_PY" -B bench/bench_applio_train_ab.py \
  --comparison v1-v10 --only abba --epochs 6 --tag "$APPLIO_REPRO_ID-v1-v10"

/usr/bin/python3 -B bench/v10_guarded_job.py --label "$APPLIO_REPRO_ID-pipeline" -- \
  "$APPLIO_TASK_PY" -B bench/v10_pipeline_abba.py \
  --suite all --cases stock16,stock60,short16,short60 \
  --warmups 1 --repeats 3 --profile --output "$APPLIO_REPRO_DIR/pipeline"

/usr/bin/python3 -B bench/v10_guarded_job.py --label "$APPLIO_REPRO_ID-full" -- \
  "$APPLIO_TASK_PY" -B bench/v10_pipeline_abba.py \
  --suite primary --cases stockfull --warmups 1 --repeats 1 \
  --output "$APPLIO_REPRO_DIR/full_song"

/usr/bin/python3 -B bench/v10_guarded_job.py --label "$APPLIO_REPRO_ID-shared-input" -- \
  "$APPLIO_TASK_PY" -B bench/v10_compare_shared_input.py \
  --blocks 5 --iterations 15 --output "$APPLIO_REPRO_DIR/shared_input/summary.json"

# 모든 GPU timing이 끝난 뒤에만 저장 WAV를 CPU에서 평가한다.
/usr/bin/python3 -B bench/v10_guarded_job.py --label "$APPLIO_REPRO_ID-quality-pipeline" --cpu -- \
  "$APPLIO_TASK_PY" -B results/v10/assess_pipeline_quality.py \
  --summary "$APPLIO_REPRO_DIR/pipeline/summary.json" \
  --frozen-manifest "$APPLIO_REPRO_DIR/frozen_manifest.json" \
  --output "$APPLIO_REPRO_DIR/pipeline/quality_assessment.json"

/usr/bin/python3 -B bench/v10_guarded_job.py --label "$APPLIO_REPRO_ID-quality-full" --cpu -- \
  "$APPLIO_TASK_PY" -B results/v10/assess_pipeline_quality.py \
  --summary "$APPLIO_REPRO_DIR/full_song/summary.json" \
  --frozen-manifest "$APPLIO_REPRO_DIR/frozen_manifest.json" \
  --output "$APPLIO_REPRO_DIR/full_song/quality_assessment.json"
```

새 snapshot은 기존 manifest를 덮지 않는 `open('x')`와 작업장 경계를 검사하는 `inside_repo`를 사용한다. 새로 빌드한 artifact에 과거08 manifest를 억지로 연결하지 않는다. 이 CPU WAV evaluator는 patch에 포함되는 일반 스크립트이며, history coordinator/freeze script가 없어도 위 순서로 재현할 수 있다.

학습 출력은 `results/v10/train/<tag>`에 기록되며 `--output`으로 지정하지 않는다. guard label에는 slash를 쓰지 않는다. launcher의 기본값이 원본을 가리키지 않도록 실행은 위 격리 환경을 통한다. runtime preparation은 최초1회용으로 기존 DEST에 재실행하지 않으며, inputs manifest도 기존 파일을 재사용한다.

준비 시 `results/v10/runtime_isolation.json`과 초기 보호 감사 (`results/v10/protected_source_audit.json`)에 원본 source tracked 238 files의 SHA와 보호 대상 Git 상태를 기록했다. 전체 측정 후에도 원본 238 source SHA 불변을 확인했다. 최종 보호 감사 (`results/v10/protected_source_audit_final.json`)는 **13 protected entries**의 HEAD/branch/tracked status 및 기준 HEAD 불변을 확인했다. 모든 untracked 파일이나 거대한 전체 디렉터리를 hash한 감사로 확대하지 않는다. 최종 감사 파일 SHA는 `c59c47ad43d464b504e2f2939aa416e5d4a92fe9df8f72729f85e94fc51909fb`다.

`PATCH_APPLIO_V10.diff`는 **246,956 bytes, 37 files(12 tracked+25 new)**이며 SHA는 `96c9bdf4552d0953fefea9974da0e5009520856d112761c4021cc2cc1acb4530`다. source/bench/build/launcher 변경과 일반 CPU WAV 평가 스크립트를 포함하며 모델·WAV·측정 JSON·개발 이력 coordinator는 포함하지 않는다. 보고서는 별도 deliverable이다. Patch 검증 (`results/v10/final08/patch_validation.json`)은 기준 base index에서 apply, 현재 tree에서 reverse-apply, `whitespace=error`, frozen artifacts 불변을 모두 통과했다. 해당 검증 파일 SHA는 `e24c01521a03204a6093e574e8b76198a49cda38b886bcb0c2ef93fccc6e05b5`다.

## 6. final07의 역사적 결과 —08과 구분

완결된07 보고서는 `results/v10/final07/REPORT_snapshot.md`에 원래98,134 bytes·SHA `38bcfff738e17b5a3bb772743d5c1d700561a43431a70662ebc716c880107a4f` 그대로 저장했다. reference 범위의 현재 설명은 이 보고서의 앞부분을 따르며, snapshot의 표현을 사용자가 whole-block FP32를 별도 지정했다는 주장에 사용하지 않는다.

|07에서 실측한 항목|결과|
| --- | --- |
|45-case FP32·fresh-v9 block parity·MPD·ExactAdamW|각 주 게이트PASS. 추가 whole-block FP32/native 진단의 초과는08 본문과 같은 범위로 공개|
|9-case Synthesizer|음성 게이트9/9 PASS,40k/4초22.752992757161458→21.94328409830729 ms,18 ms MISS|
|v9-v10 학습|6.017979383468628→6.002633690834045 s/epoch, 실질적인 추가 가속을 입증하지 못함,5.91 MISS|
|v1-v10 학습|11.666295289993286→5.9926124811172485 s/epoch, 전체 stack1.946779526751286배,5.91 MISS|
|실제 pipeline4 cases|모든 음성 게이트PASS, primary33.25–46.34%, matched AMP2.72–5.85% 감소|
|273.9181875초 전체 recording|8 chunks,10.1478461575025→5.81910104599956 s,42.656786911404% 감소, 음성 게이트PASS|

07의 두 학습ABBA는 전체8 arms에서 nonfinite loss0·457 tensors finite였다. 전체 recording의 FP32-reference SNR52.37438270230142 dB, native AMP pair61.532517586396565 dB, native floor 추가 손실0.22081484239573257 dB, 독립 반복NRMSE0이었다. 음악 내용을 확인하지 않았다는 범위도 유지한다.

07 concise ops/infer/train (`results/v10/final07/concise_summary.json`), 07 pipeline concise (`results/v10/final07/pipeline_concise_review.json`), 07 full WAV assessment (`results/v10/final07/full_song/quality_assessment.json`)는 위의 역사적 측정으로 남긴다. v10-off K5 cache 복원으로 새로운 C++ artifact가 만들어졌으므로 이 결과를08의 최종 대표값으로 쓰지 않는다.

---

# 개발 기록 부록 — final05·candidate06·초기 screening

아래는 개발 당시의 결과와 판단을 보존한 기록이다. 여기의 **“최종”, “PENDING”, pass/fail, kernel 수, timing**은 각 절에 명시된 당시 빌드를 가리키며 현재 final08 판정은 위 본문을 따른다. final07의 상세 결과는 별도 REPORT_snapshot.md와 당시 원자료에 보존했다. 실패한 후보의 자료를 삭제하거나 새 후보로 덮어쓰지 않았다. 특히 final05의 relative-SNR3개 실패와 candidate06의 실제 pipeline 실패는 그대로 남긴다.

## 1. 작업 범위와 기준점

- 유일한 수정·빌드·실행·출력 작업장: `~/applio-rdna2-direct-hip`
- 브랜치: `main`
- 실제 확인한 HEAD: `e6932c05c3d1406c922c6e66205ecafef89462bc`
- 사인오프된 v9.0 코드가 포함된 기준점 위에서 v10 opt-in을 구현한다.
- `--v10` 또는 `APPLIO_HIP_V10=1`로 활성화하며 기본 v6.2 및 v7/v8/v9 경로는 보존한다.
- 원본 applio-lab, github-export, rdna2-study, 이전 applio-v9는 읽기 전용으로 취급한다.

HEAD·브랜치의 실제 CPU 검증 및 보호 대상 git 상태는 `results/v10/protected_source_audit.json`에 있다. 이 감사는 git HEAD와 tracked 상태를 기록하며, 보호 디렉터리의 모든 untracked 파일을 해시한 감사는 아니다. git 조회에는 `GIT_OPTIONAL_LOCKS=0`을 사용했다.

### 역사적 v9 측정값

| 항목 | 기존 v9 보고서 값 | 이번 v10의 비교 상태 |
| --- | ---: | --- |
| v8 대비 v9 실제 학습 steady 중앙값 | 5.910479 s/epoch | 역사적 baseline; 동일 bundle 재측정은 final07 보존 snapshot |
| 4초 FP16 Synthesizer.infer | 22.756702 ms | 역사적 baseline; 동일 bundle 재측정은 final07 보존 snapshot |
| 목표 | 5.91 s/epoch 벽 돌파, 18 ms 미만 추론 도전 | 현재 판정은 final07 보존 snapshot |

위 값은 [REPORT_APPLIO_V9.md](REPORT_APPLIO_V9.md)의 역사적 결과다. 새로운 빌드나 실제 파일 변환의 E2E latency로 재사용하지 않는다.

## 2. 실제 소스에서 확인한 핸드오프 정정

### 2.1 40k 모델에는 ResBlock convolution이 72개다

실제 voice_model_A/KLM 40k 설정의 upsample rates는 `[10, 10, 2, 2]`다. 네 upsample 단계에 각각 세 ResBlock, 각 ResBlock에 세 conv1/conv2 쌍이 있어 **12 ResBlock × 6 convolution = 72 weights**다. 따라서 이 모델의 전체 경로는 36개 residual pair이며, standalone 활성화는 72회, residual add는 36회다.

핸드오프의 9 ResBlock/54 weights/27 pairs는 이번 실제 40k 설정의 개수와 다르다. 캐시 용량 및 launch 수의 설명에는 실제 설정을 사용한다. 실제 checkpoint config (`results/v10/pipeline_inputs/manifest.json`)

### 2.2 stock 파이프라인의 청크 길이는 짧은 stress 설정과 다르다

원본 `rvc/configs/config.py`의 기본 `x_pad, x_query, x_center, x_max`는 `(1, 6, 38, 41)`이다. 16초 입력은 stock 설정에서 한 청크이며, 60초 입력은 silence-minimum 알고리즘을 통한 다중 청크다.

| 평가 경로 | 설정 | 의미 |
| --- | --- | --- |
| stock16 | (1, 6, 38, 41) | 실제 기본 정책의 16초 변환 |
| stock60 | (1, 6, 38, 41) | 실제 기본 정책의 다중 청크 60초 변환 |
| stockfull | (1, 6, 38, 41) | 원본 273.9181875초 전체의 다중 청크 변환 |
| short16 | (1, 1, 4, 6) | 가변 길이·다수 청크를 위한 명시적 stress 설정 |
| short60 | (1, 1, 4, 6) | 같은 stress 설정의 60초 변환 |

프로덕션의 분할 정책은 변경하지 않는다. stress 설정을 stock 정책으로 표현하지 않는다. 최종 보고에는 각 청크의 실제 16k 입력 샘플 수와 Synthesizer frame 수를 기록한다.

### 2.3 원본 파일 변환은 FP32 Synthesizer를 사용한다

원본 `VoiceConverter.setup_network`는 모델을 FP32로 올리고, `Pipeline.voice_conversion`도 features를 FP32로 전달한다. 따라서 synthetic FP16 추론 벤치를 그대로 실제 배포 E2E 성능으로 간주할 수 없다.

이번 v10 파이프라인 훅은 **Synthesizer.infer 호출에만 FP16 autocast**를 적용한다. FP32 master weights와 HuBERT/RMVPE의 FP32 연산은 유지한다. 기본 E2E 비교는 v9 FP32 대 v10 scoped AMP이며, 별도의 matched-AMP v9/v10 비교로 커널·캐시·청크 purge 제거 효과를 분리해 기록한다. 여기서 v9_fp32 arm은 기본 FP32 precision에 기존 v9 hook과 linear1 fix를 명시 설치한 경로다. 완전히 원본 구현인 native_fp32 control도 따로 측정하므로, v9_fp32 arm을 완전 무수정 원본 구현이라고 표현하지 않는다.

### 2.4 원본의 weight norm은 실제로 남아 있다

원본 Synthesizer의 `remove_weight_norm()`는 직접 자식의 legacy hooks만 검사하며, ResBlock의 parametrization 기반 weight norm을 재귀적으로 제거하지 않는다. 원본 VoiceConverter도 recursive materialization을 하지 않는다.

이번 E2E 벤치는 baseline에만 유리하거나 불리한 사전 제거를 하지 않는다. v10의 eval/no-grad 정규화 weight cache는 원래 parametrization을 유지하면서 source parameter 변경 시 무효화하는 방식으로 검증한다. 학습으로 돌아오거나 gradient mode가 활성화되면 기존 계산으로 복귀해야 한다.

## 3. 구현 후보

### 3.1 비선형 ResBlock C++ autograd와 수학적 경계

주요 구현은 [v10_resblock.hip](src/v10_resblock.hip), [v10_resblock_cpp.h](src/v10_resblock_cpp.h), [v10_resblock_hook.py](src/v10_resblock_hook.py)다. 기존 v9의 Coset F(4,3) 분해를 유지하면서 입력·출력 경계에서 활성화와 residual을 합친다.

한 residual pair를 다음과 같이 쓴다. \(\phi(z)=z\;(z>0),\;0.1z\;(z\leq0)\)이며 \(*_D\)는 dilation \(D\)의 same-padded cross-correlation이다.

\[
a=\phi(x),\qquad h=W_1 *_D a+b_1,\qquad
z=\phi(h),\qquad y=W_2 *_1 z+b_2+x.
\]

**Coset 분해.** 출력 위치를 \(t=Dq+r,\;0\leq r<D\)로 나누면 dilation convolution은 각 residue \(r\)의 보통 1차원 convolution이 된다. \(K=7,11\)은 \(G=\lceil K/3\rceil\)개의 길이 3 조각으로 나누고 마지막 조각의 남는 weight만 0으로 채운다. 각 조각은 네 출력에 필요한 여섯 입력을 F(4,3)으로 변환한다. 조각 번호를 GEMM reduction 축에 넣어, 조각별 출력 tensor를 따로 만들고 합산하는 작업을 피한다.

\[
U_{\alpha,o,(g,c)}=(G_{\mathrm W}w_{o,c,g})_\alpha,\qquad
V_{\alpha,(g,c),n}=(B_{\mathrm W}^{T}d_{g,c,n})_\alpha,
\]
\[
M_{\alpha,o,n}=\sum_{g,c}U_{\alpha,o,(g,c)}V_{\alpha,(g,c),n},
\qquad y_{o,n}=A_{\mathrm W}^{T}M_{:,o,n}.
\]

여기서 \(G_{\mathrm W},B_{\mathrm W},A_{\mathrm W}\)는 기존 소스의 \(0,\pm1,\pm2,\infty\) Cook–Toom 변환이고, 위 \(G=\lceil K/3\rceil\)와는 다른 행렬 기호다. 네 출력·한 입력/출력 채널 쌍 기준의 곱셈 수는 다음과 같다.

| Kernel | 직접 convolution | Coset F(4,3) | 곱셈 수 감소 |
| --- | ---: | ---: | ---: |
| K3 | 12 | 6 | 50.0% |
| K7 | 28 | 18 | 약 35.7% |
| K11 | 44 | 24 | 약 45.5% |

이 표에는 gather, transform, FP16 저장·읽기, GEMM launch 비용이 없다. 따라서 연산 수 감소를 latency 향상률로 환산하지 않는다. 짧은 T와 낮은 채널 수에서는 implicit fdot2 또는 기존 경로가 더 유리할 수 있으며, 최종 정책은 실제 crossover 결과로 결정해야 한다. 변환 정의와 인덱싱의 직접 근거는 [v9_coset_winograd.hip](src/v9_coset_winograd.hip)와 [C++ wrapper](src/v9_coset_winograd_cpp.h)다.

**비선형의 올바른 위치.** \(\phi\)는 선형 변환과 교환하지 않으므로 \(B_{\mathrm W}^{T}\phi(x)\)를 \(\phi(B_{\mathrm W}^{T}x)\)로 바꾸지 않는다. v10은 원본 x를 gather할 때 먼저 LeakyReLU를 계산하고 Half로 반올림한 값을 기존 입력 변환에 넘긴다. C32/C64 implicit 경로도 fdot2 입력 load 시 같은 연산을 수행한다. fdot2는 Half 입력 두 곱의 합을 FP32 accumulator에 더한다.

conv2의 output transform 또는 implicit epilogue에서 bias 다음 residual을 더하되 **bias 반올림 경계는 경로별로 다르다.** \(H\)는 Half 반올림, \(c\)는 FP32 accumulator 또는 Coset output-transform 값, \(b\)와 \(r\)은 Half로 준비된 bias와 residual이다.

| Fused 경로 | bias까지의 출력 \(z\) | residual을 포함한 최종 출력 |
| --- | --- | --- |
| Coset output transform | \(z=H(H(c)+b)\) | \(y=H(z+r)\) |
| C32 implicit | \(z=H(H(c)+b)\) | \(y=H(z+r)\) |
| C64 implicit | \(z=H(c+b)\) | \(y=H(z+r)\) |

C32는 기존 `v8_exact::add_bias_two_round`를 호출하고 Coset은 같은 두 Half 반올림 경계를 직접 구현한다. C64는 기존 v7 implicit과 맞춰 FP32 accumulator에 bias를 더한 뒤 한 번 Half로 반올림하며, residual은 그 이후 별도로 더하고 Half로 반올림한다. bias가 없는 경우 \(z=H(c)\)다. 따라서 모든 경로가 \(H(H(c)+b)\)를 따른다는 설명은 잘못이다. 실제 구현은 [v10_resblock.hip](src/v10_resblock.hip)의 `output_fused_kernel`, `c32_fused_implicit`, `c64_fused_implicit`와 [two-round helper](src/v8_exact_kernels.hip)에 있다. 중간 tensor 제거가 각 경로의 반올림 경계를 임의로 합치는 것을 뜻하지 않으며, 서로 다른 kernel의 누산 경로에 대한 bitwise equality를 승인 기준으로 요구하지 않는다.

**학습 backward.** 주어진 \(\delta=\partial L/\partial y\)에 대해

\[
\delta_h=(W_2^{*}\delta)\odot\phi'(h),\qquad
\delta_x=\delta+(W_1^{*}\delta_h)\odot\phi'(x),
\]
\[
\nabla W_2=\operatorname{corr}(\phi(h),\delta),\quad
\nabla W_1=\operatorname{corr}(\phi(x),\delta_h),\quad
\nabla b_2=\sum_{b,t}\delta,\quad
\nabla b_1=\sum_{b,t}\delta_h.
\]

별표는 해당 convolution의 input-gradient 연산이다. C++ node는 최대 세 residual pair를 역순으로 처리한다. dW 계산에 이미 필요한 pre-activation x/h에서 부호를 다시 얻으므로 별도의 floating sign tensor를 저장하지 않는다. 현재 구현은 packed 1-bit mask를 별도로 저장하는 구현이 아니다. \(+0.0\)과 \(-0.0\) 모두 strict \(z>0\) 검사에서 음수 쪽 slope 0.1을 쓰며, screening에서 이 경계를 따로 검사했다.

FP32 weight-norm parameter로 돌아가는 gradient는 각 weight/bias edge별로 Half에서 FP32로 widen한다. 원래 FP32 parameter의 version도 backward context에서 검사한다. 이는 Half gradient를 서로 먼저 합산한 뒤 widen하여 FP32 accumulation 경계를 깨뜨리는 것을 피하기 위한 조치다.

이 구현의 “통짜 ResBlock”은 **한 C++ autograd node가 전체 block을 담당한다**는 뜻이다. 내부에는 입력 변환, GEMM, 출력 변환 및 backward kernel이 있으므로 단일 GPU launch라고 표현하지 않는다. actual 40k 모델의 72개 활성화와 36개 residual add는 모두 제거할 수 있을 때의 상한이며, shape별 native fallback이 남으면 실제 제거 수는 그보다 작다.

지원 대상은 contiguous Half activation, B1..16, C32/64/128/256, K3/7/11, dilation1/3/5, stride1·groups1·symmetric zero padding이다. mask, 사용자 convolution hooks, 바뀐 module 계약은 원래 forward로 fallback한다. 현재 first-order autograd를 검증하며 고차 gradient를 지원한다고 주장하지 않는다.

### 3.2 가변 길이 정책·두 계층 캐시·runtime 기어

주요 구현은 [v10_policy.h](src/v10_policy.h), [v10_runtime.h](src/v10_runtime.h), [v10_runtime_cpp.h](src/v10_runtime_cpp.h), [v10_weight_cache.h](src/v10_weight_cache.h)다. v10에서만 고정 4초와 특정 학습 길이의 selector를 일반화하고, 기존 v9 selector와 preset을 보존한다.

#### 길이·메모리 계약

Coset tile 수와 주요 transform 임시 메모리는

\[
N_t=B\,D\left\lceil\frac{T}{4D}\right\rceil,\qquad
S_{\rm transform}=12\,(G C_{\rm in}+C_{\rm out})N_t\ {\rm bytes}.
\]

계수 12는 여섯 transform plane × Half 2 bytes다. 실제 길이 T를 인덱싱하고 tail만 bounds-check하여 잘라내므로 4초 단위로 output을 억지로 늘리거나 줄이지 않는다. \(T+32D\) 및 tile 수의 int32 범위, launch grid, same padding, 메모리 예산을 검사한다. 예산 초과·지원 밖 shape는 기존 convolution으로 돌아간다.

32k/40k/48k는 kernel에 별도 sample-rate 분기로 들어가지 않는다. 모델 설정이 정한 각 stage의 T를 처리하므로 sample rate나 파일 길이가 바뀌어도 동일 인덱싱을 사용한다. 모든 가능한 T의 성능 최적값을 증명한 것은 아니며, 정책의 work-size cutoff와 family mask는 실제 crossover 확인 대상이다.

#### 캐시는 두 계층으로 나눈다

| 계층 | 저장하는 것 | 재사용 조건과 무효화 |
| --- | --- | --- |
| Python module eval cache | WeightNorm을 적용한 FP32 normalized weight와 Half shadow | eval·no-grad, source Parameter identity/version/storage/offset/dtype/device/shape/stride 및 알려진 WeightNorm 구조 identity·dim이 같을 때 |
| C++ U-cache | F(4,3) 또는 기존 K5 transformed weight | 같은 device·stream 안에서 weak storage identity, offset, version, transform family/K, CI/CO, fwd/dX direction이 같을 때 |

192/384 MiB의 byte 예산과96/128 slots는 이 C++ transformed-U cache에 적용된다. Python normalized-weight/half-shadow module cache와 동일한 예산이라고 해석하지 않는다. `split_t_target`의64/80 등 값은 현재 runtime 진단용이며 실제 kernel dispatch/split 선택에는 사용되지 않는다.

C++ U-cache 입력은 entry guard에서 contiguous Half로 제한하므로 dtype·stride는 허용된 계약에 고정된다. 이를 Python 계층처럼 임의 dtype/stride를 cache key에 담는 구현으로 설명하지 않는다. K5와 Coset family tag, forward와 dX tag를 분리하여 같은 주소의 다른 변환을 잘못 재사용하지 않게 한다. weak storage가 만료되면 entry를 지우며, 수정된 version은 자기 기존 entry를 갱신한다. 슬롯 수와 byte 예산을 함께 지키는 LRU 정책이다.

`!w.requires_grad()`는 “영원히 변하지 않음”의 증명이 아니다. versioned frozen weight는 in-place mutation 시 refresh한다. version counter가 없는 inference tensor는 U-cache를 우회한다. Python 계층은 source Parameter를 교체하지 않고 필요할 때 normal tensor를 새로 만들며, 원래 parametrization은 남겨 둔다.

eval normalized weight는 **training 또는 grad-enabled 접근에서 반드시 삭제**한다. 초기 raw HIP optimizer 경로는 parameter version을 자동 증가시키지 않았기 때문이다. 최종 v10은 raw optimizer dispatch 뒤 version도 명시 갱신하며, training을 거치지 않는 eval→step→eval 회귀까지4.6절에서 검증했다. unknown/custom parametrization은 buffer나 외부 상태에 의존할 수 있어 캐시하지 않는다. 현재 특별히 인식하는 transform은 torch의 단일 WeightNorm이다. 두 실제 cache 수명 결함과 수정 후 검사는 4.3절에 기록했다.

실제 40k의 72개 forward weight를 모두 Coset으로 저장한다고 가정하면 U 메모리는

\[
12\cdot6\cdot(1+3+4)\cdot(256^2+128^2+64^2+32^2)
=50{,}135{,}040\ {\rm bytes}=47.8125\ {\rm MiB}.
\]

이는 shape에서 계산한 용량 추정이며 측정된 모델 cache residency가 아니다. 96/128 슬롯은 한 모델의 72개 forward weight를 수용하지만 모든 72개에 forward와 dX를 동시에 저장하면 144 entries가 될 수 있다. 여러 모델·stream·다른 transform까지 포함해 eviction이 항상 0이라고 주장하지 않는다. 실제 pipeline의 hits/misses/evictions는 worker 통계로 별도 확인한다.

#### Universal과 flagship gear

| 항목 | Universal RDNA2 | 검증된 80-CU/16-GiB gfx1030 |
| --- | --- | --- |
| U-cache slots | 96 | 128 |
| transform scratch 예산 | 총 VRAM/32를 64–256 MiB 범위로 제한 | 512 MiB |
| U-cache byte 예산 | 192 MiB | 384 MiB |
| split-T diagnostic hint | CU 수에 따라8–64, dispatch에는 미사용 | 80, dispatch에는 미사용 |
| topology 확인 실패 시 | 이 경로 사용 | 자동 활성화하지 않음 |

HIP가 이 머신에서 보고하는 multiprocessor 수는 40이다. 이를 곧바로 CU로 간주했던 첫 진단의 오류를 고쳤다. PCI domain/BDF로 같은 HSA GPU agent를 찾아 물리 80-CU임을 교차 확인하고, gfx1030 및 약 16 GiB VRAM까지 일치해야 flagship gear를 켠다. build03 실제 runtime 결과는 reported multiprocessors40, physical CU80, ratio2, verified=true, flagship=true였다. 강제 universal 설정도 제공한다.

gfx1030/gfx1031/gfx1032 fat binary의 resource screening은 4.4절에 기록했다. gfx1031/gfx1032 코드를 컴파일한 것을 RX6600/6700 실기기 성능 검증으로 표현하지 않는다. 번들 rocBLAS CSV는 hardware/framework validators가 모두 일치할 때만 replay한다. build03에서는 75개 해를 읽었고 runtime tuning은 비활성화했으며 CSV SHA는 전후 동일했다.

### 3.3 실제 파일 변환 훅

`src/v10_pipeline_hook.py`는 Pipeline.voice_conversion에 private globals를 제공해 그 함수 안의 per-chunk `torch.cuda.empty_cache()`만 생략한다.

- global torch.cuda를 교체하지 않는다.
- 다른 스레드·모듈의 purge 동작을 보존한다.
- Pipeline.pipeline 마지막의 purge를 보존한다.
- 원래 chunk 함수 bytecode를 그대로 재사용한다.
- scoped Synthesizer AMP는 `APPLIO_HIP_V10_PIPELINE_AMP=0`으로 비활성화할 수 있다.
- training import와 별개로 실제 inference pipeline import 경계에서 v10 hook을 설치한다.

CPU 계약 검증은 `results/v10/pipeline_hook_contract.json`에 있다. 이 결과는 GPU 수치·음질·E2E 성능 통과를 뜻하지 않는다.

### 3.4 build03 crossover와 다음 정책 후보

Coset crossover (`results/v10/screen03/crossover_coset.json`)는 105개 shape의 forward 및 해당 training shape의 dX를 합쳐 **147개 direction**을 측정했다. 대조군은 기존 non-Coset Conv1d plan, 후보는 raw F(4,3)이며 allocation·transform을 포함한 whole-call 측정이다. A-B-B-A block 비교의 모든 수치 검사는 통과했고 최대 FP32-reference NRMSE는 **0.0011525422247358071**이었다. 속도는 **117개 개선, 30개 회귀**였으므로 숫자 정확도 PASS를 모든 shape의 속도 PASS로 읽어서는 안 된다.

대표값은 다음과 같다. 표의 ms와 speedup은 읽기 좋게 표시한 값이며 판단·원자료는 JSON의 반올림 전 값이다.

| B/C/T/K/D | 방향 | 기존 ms | Coset ms | speedup | 관찰 |
| --- | --- | ---: | ---: | ---: | --- |
| 1/256/1371/3/1 | fwd | 0.062288 | 0.044768 | 1.3914x | 작은 batch의 C256도 이득 |
| 4/256/323/3/1 | fwd | 0.065320 | 0.045778 | 1.4269x | B4의 짧은 T 후보 |
| 4/256/323/3/1 | dX | 0.042046 | 0.043355 | 0.9698x | 같은 shape의 다른 방향은 작은 회귀 |
| 1/64/27401/11/3 | fwd | 0.202904 | 0.106980 | 1.8967x | 낮은 batch의 C64 확장 근거 |
| 8/64/6400/7/5 | dX | 0.132333 | 0.227594 | 0.5814x | 해당 training 방향은 유지·제외 판단 필요 |
| 1/256/9631/11/1 | fwd | 0.978808 | 0.329015 | 2.9750x | 긴 T에서 transform overhead 상쇄 |

resblock 이름의 crossover 파일 (`results/v10/screen03/crossover_resblock.json`)은 실제로 **convolution 두 개와 residual 한 번으로 된 단일 residual pair**를 측정한다. 세 pair 전체 ResBlock 시간도, 전체 generator 시간도 아니다. 60개 shape에서 forward와 training의 forward+backward를 합쳐 84개 timing direction을 fresh-process v9-v10-v10-v9로 비교했고 source 전후 동일을 확인했다. 이 파일의 PASS는 실행·source identity 완료를 뜻하며 모든 timing의 가속 또는 별도의 전체 block 정확도 게이트를 뜻하지 않는다.

| 단일 pair B/C/T/K/D | 측정 | v9 ms | v10 ms | speedup |
| --- | --- | ---: | ---: | ---: |
| 1/128/96301/11/3 | forward | 5.614395 | 1.953220 | 2.8744x |
| 1/256/9631/11/3 | forward | 2.129586 | 0.704470 | 3.0230x |
| 1/32/385201/11/3 | forward | 1.259033 | 1.508793 | 0.8345x |
| 8/32/12800/3/3 | forward+backward | 0.482966 | 0.559533 | 0.8632x |
| 8/32/12800/11/3 | forward+backward | 0.918502 | 1.008174 | 0.9111x |

이 관측에 따라 build04는 C64에 별도 transform working-set 성능 상한(flagship96 MiB/universal64 MiB)을 두고, C256 B≤4의 work-size eligibility를 조정하며, C32의 비정렬 T(T%8≠0)에서는 implicit fusion을 기존 convolution 경로로 fallback하도록 변경했다. C64의 이 성능 상한은 allocator 안전 예산512/64–256 MiB와 다른 제한이다. **정책 변경이 최종 전체 성능을 개선하는지는 formal ABBA로 판정한다.** 특히 C32 B8/T12800의 aligned training 회귀는 비정렬 fallback과 별개로 남는다. 최종 6-epoch ABBA에서 실제 generator/discriminator 전체의 이득을 확인해야 한다.


### 3.5 build04: 조각 사이의 입력 중복을 제거한 추가 개선

새 [input_shared_kernel](src/v10_resblock.hip)은 K7/K11을 세 tap 조각으로 나눌 때 겹치는 입력을 한 번만 gather하고 LeakyReLU도 한 번만 적용한다. 조각 \(g\)의 입력 index 집합은 \(\{3g,\ldots,3g+5\}\)이므로, \(G=\lceil K/3\rceil\)개 조각이 각각 여섯 값을 읽는 대신 합집합의 \(3G+3\)개 값을 읽으면 된다.

\[
N_{\rm old}=6G,\qquad N_{\rm unique}=3G+3.
\]

| Kernel | 조각 수 G | 기존 논리적 입력 load/phi 계산 | 재사용 후 | 감소 |
| --- | ---: | ---: | ---: | ---: |
| K7 | 3 | 18 | 12 | 33.3% |
| K11 | 4 | 24 | 15 | 37.5% |

이는 내부 tile·채널당 logical gather 수다. 경계 padding이나 hardware cache의 실제 DRAM transaction 수를 이 비율과 동일시하지 않는다. 각 thread가 고유 입력12/15개를 register에 잡고 세 칸 간격의 여섯 값씩 기존 F(4,3) 입력 변환에 넘긴다. grid의 channel 축도 G×C에서 C로 줄지만, transform plane 수와 V layout, GEMM, weight transform, 출력 epilogue는 그대로다. K3는 중복 이득이 없어 기존 kernel을 사용한다.

기존 Half LeakyReLU 반올림과 개별 transform의 arithmetic을 유지하므로 새로운 대수적 근사식을 도입하지 않았다. 추가 register 사용이 spill을 만들지 않는지는 별도로 확인했다. build04는 gfx1030/gfx1031/gfx1032 각각 **209 kernels**, VGPR spill0, SGPR spill0, scratch0, HIP/C++ warning0으로 빌드됐다. build03의207개에 K7/K11 shared-input 두 instantiation이 더해진 것이다. build04 원시 빌드·resource 로그 (`results/v10/jobs/build-screen-04/stdout.log`)

#### 같은 바이너리의 shared-input off/on/on/off 실측

shared_input/summary.json (`results/v10/screen04/shared_input/summary.json`)은 APPLIO_HIP_V10_SHARED_INPUT만 0/1/1/0으로 바꿨다. fresh process마다 resident FP16 Synthesizer,40k·400 frames(4초),3 blocks×10 inference를 측정했고 source/binary artifact는 모든 arm에서 같았다.

| 항목 | 원시 결과 |
| --- | ---: |
| off 중앙값 | 20.456790161132812 ms |
| on 중앙값 | 19.80683059692383 ms |
| speedup | 1.0328149201371937x |
| 시간 감소 | 3.177231418465065% |
| 18 ms 미만 | MISS |
| source/binary artifact 전후 동일 | true |

3.177%는 같은 build04에서 이 입력 재사용 플래그를 바꾼 효과다. 서로 다른 build의 policy 변화나 compiler 차이를 섞은 비교가 아니다. 이 측정은 feature extraction 없는 전체 unmodified Synthesizer.infer latency이므로 input-transform 단일 kernel의 가속률과도 구별한다.

off/on의 첫 pair·두 번째 pair, off끼리·on끼리의 fresh-process 비교에서 **matched-noise 및 unmodified waveform 모두 160,000 samples, finite=true, NRMSE0, max-abs0**이었다. 이 관측을 전 shape의 raw-bit equality 증명으로 확대하지 않으며, 일반 Conv/ResBlock의 허용 오차 게이트도 그대로 유지한다.

실측 개선과 수치 차이0을 근거로 shared-input은 v10 기본 후보에 채택했다. 일반 Parameter의 eval Half-shadow 수명 수정까지 포함한 final05는 동결 후 Op·optimizer·cache 재검증을 통과했다(4.6절). 이 build04 ABBA는 shared-input 채택 근거로 유지하며, 최종 전체 완료는 후속 학습·추론·pipeline 결과까지 확인한다.


## 4. 정확도 계약과 개발 중 진단

### 4.1 최종 판정 표

| 게이트 | 계약 | 최종 frozen build 상태 |
| --- | --- | --- |
| ExactAdamW | FP64 exact, 기존 엄격 reference 유지 | PASS — 최종4-step raw-bit 범위는4.6절 |
| Conv/autograd | FP32-reference NRMSE ≤ 0.002 | PASS — Conv45 + active-HIP ragged9개 |
| MPD D-step | 반올림 전 gradient NRMSE ≤ 0.0007 | PASS — 0.0005739097323776684 |
| ResBlock 실행 비교 | v9 composed FP16과의 NRMSE ≤ 0.002 | PASS — 15/15, 최대0.001748296833569940 |
| ResBlock native/FP32 비교 | 참고 reference에 대한 gradient 차이도 공개 | MISS — native FP16 7/15, FP32 15/15 cases에서 일부 gradient 초과 |
| 캐시·optimizer 연동 | 72-weight reuse, eval→HIP step→eval·found_inf skip | PASS — 최종 GPU 회귀4.6절 |
| WAV | FP32·native FP16/AMP 대비 waveform SNR와 Multi-STFT NRMSE | final05 FAIL — 9-case 중 relative-SNR3개 초과; 후속 bundle은 본문 |
| 학습 | 6-epoch 대칭 ABBA의 nonfinite loss 0 | 당시 미측정; 후속 실측은 본문 |
| 길이 | 1.37초,4.0초,9.63초 및 비정렬 T | primitive·autograd PASS, Synthesizer9-case 측정 완료·일부 audio FAIL |
| batch | B=1..16 범위, 실제 B4/B8 포함 | primitive B1..16 및 B4/B8 autograd PASS; 실제 B8 학습은 본문 |
| sample rate | 32k,40k,48k | primitive PASS, Synthesizer9-case 중3개 audio FAIL |
| fat binary | gfx1030/gfx1031/gfx1032 각각 VGPR/SGPR spill0,scratch0,warnings0 | PASS — 최종 각209 kernels |
| frozen identity | 최종 모든 비교에서 같은 source/binary/preset SHA | final05 Op·Synth·universal101개 일치; 다음 후보 재동결 예정 |
| 보호 대상 | 원본 hash/status 전후 보존 | 현황과 감사 증거는 본문 |

### 4.2 첫 nonlinear block FP32-gradient 진단

초기 ResBlock 검증에서 FP32 reference 대비 일부 weight/bias gradient가 0.002를 넘었다. 이를 숨기거나 exact gate가 통과했다고 처리하지 않는다.

동일 입력·동일 upstream gradient의 `B8,C256,T320,K3` diagnostic에서 확인한 최대 원시 NRMSE:

| 비교 | 최대 NRMSE | 0.002 기준 |
| --- | ---: | --- |
| Native FP16 대 FP32 | 0.010712991351023634 | 초과 |
| v9 대 FP32 | 0.010858092487944117 | 초과 |
| v10 대 FP32 | 0.010851795018503470 | 초과 |
| v10 대 Native FP16 | 0.001468336455974376 | 이 진단에서는 이내 |
| v10 대 v9 | 0.000830228564524863 | 이 진단에서는 이내 |

이 결과는 v10만의 새 오차와 FP16 비선형 경로 자체의 차이를 구별하기 위한 개발 중 진단이다. Native FP16도 같은 FP32 비교에서 기준을 넘으므로 nonlinear block의 동일 정밀도 실행 비교를 함께 보되, **FP32 기준 초과 사실은 그대로 남긴다.** isolated Conv/autograd의 FP32 0.002 게이트와 MPD 기준은 낮추지 않는다.

근거: block_diagnostic01/summary.json (`results/v10/block_diagnostic01/summary.json`). 이 빌드는 이후 수정될 수 있으며 최종 frozen build의 승인 자료로 재사용하지 않는다.

### 4.3 eval weight cache의 CPU 수명 진단

`results/v10/cache_lifecycle_cpu_initial.json`의 첫 진단은 10개 중 8개가 통과했고, 두 경계에서 오래된 normalized weight가 재사용되는 문제를 재현했다.

- eval → training 계산 우회 → version counter를 갱신하지 않는 raw optimizer 방식의 parameter 갱신 → eval: max absolute 차이 0.03796711564064026.
- parameter 목록은 그대로인 추가 parametrization/buffer 변경: max absolute 차이 0.20344334840774536.

training/grad-mode 접근에서 기존 eval cache를 삭제하고, 알려진 torch WeightNorm 외의 custom parametrization은 캐시하지 않도록 수정했다. 알려진 WeightNorm의 구조 identity와 dim도 cache key에 포함했다. 수정 후 CPU 10/10 검사 (`results/v10/cache_lifecycle_cpu.json`)는 모두 통과했고 HIP context를 초기화하지 않았다. 일반 in-place mutation, load_state_dict, Parameter 교체, dtype 변경, inference-mode 진입, 정상 training autograd, versionless tensor의 Parameter identity 보존도 이 검사에 포함된다. 이 CPU 검사는 HIP 커널이나 실제 학습의 최종 검증을 대신하지 않는다.

후속 검토에서는 parametrization이 없는 일반 Parameter에 eval Half-shadow attribute가 붙으면 module eval cache를 삭제해도 그 shadow가 원래 Parameter에 남는 경계를 확인했다. 최종 후보는 일반 Parameter를 교체하지 않고 detached view에 eval 전용 shadow를 붙여, training 전환 시 cache와 함께 수명이 끝나도록 수정했다. optimizer dispatch의 version 갱신과 실제 GPU 회귀 결과는4.6절에 기록했다.

### 4.4 build03 screening — 최종 승인과 구별한 실제 결과

아래는 screen03/ops/summary.json (`results/v10/screen03/ops/summary.json`)과 screen03/blocks/summary.json (`results/v10/screen03/blocks/summary.json`)을 직접 읽어 집계한 값이다. 두 실행의 source/binary/preset artifact dict는 같았고 각 실행 내부의 전후 SHA도 같았다. 모든 worker의 시작·종료 VRAM은 17,182,720 bytes로 각각 100 MiB/50 MiB 미만이었다. 이후 하네스가 보강되었으므로 **이 결과는 build03 개발 중 screening이며 최종 frozen-build 전체 승인표를 대체하지 않는다.**

#### 선형 연산·MPD·optimizer

NRMSE는 값을 double로 변환해
\[
\frac{\sqrt{\operatorname{mean}((a-b)^2)}}
{\sqrt{\operatorname{mean}(b^2)}+10^{-12}}
\]
로 계산하며 threshold 판단 전에 소수점 자릿수를 반올림하지 않는다. Conv45의 입력·weight·bias는 양쪽 reference에서 같은 Half 표현값을 사용하며, reference 계산 자체는 FP32다.

| 검사 | 실제 범위 | 최대/원시 결과 | screening 판정 |
| --- | --- | ---: | --- |
| Conv45 forward | B8의 C256/128/64/32 stage와 B2/C64/T257, K3/7/11 × D1/3/5 | 0.0011211109688725278 | ≤0.002 |
| Conv45 dX | 같은 45 cases | 0.0011316059869116797 | ≤0.002 |
| Conv45 dW | 같은 45 cases | 0.0002559741683233481 | ≤0.002 |
| Conv45 dB | 같은 45 cases | 0.00027602580799599607 | ≤0.002 |
| MPD D-step gradient | FP32 reference, 반올림 전 | 0.0005739097323776684 | ≤0.0007 |
| 가변 길이 Coset forward | B1..16 tail16개 + 3 sample rates ×3 durations ×B4/B8의 18개 | 0.0011436688502715925 | 34/34 ≤0.002 |
| ExactAdamW | 1,048,589 elements, 4 steps | v7 FP64 p/m/v max abs 각각 0 | 아래 raw-bit 범위 통과 |
| fused unscale/grad norm | mutation·inf backoff·8-step ring 포함 | norm relative error 7.9e-8 | 해당 검사 통과 |

근거: `results/v10/screen03/ops/conv45.json`, `results/v10/screen03/ops/mpd.json`, `results/v10/screen03/ops/shapes.json`, `results/v10/screen03/ops/adamw.json`.

가변 길이 수치 검사는 C32 Coset primitive를 직접 호출한 forward 검사다. T254..269의 batch tail과 T43,840..462,240의 실길이 범위를 포함한다. 1.37/4.0/9.63초,32k/40k/48k,B4/B8의 Cartesian product를 실제로 계산했지만 모든 항목이 end-to-end Synthesizer 실행이거나 full autograd였다는 뜻은 아니다. 별도 selector 관찰에는 임의 길이에서 Coset fwd/dX 선택이 기록되어 있으며, 추가한 active-HIP ragged autograd의 최종 통과 결과는4.6절에 있다.

ExactAdamW의 raw-byte 비교 범위는 **기존 v7 FP64 kernel과 4 steps의 p/m/v 전체**, 기존 PyTorch FP64 reference와 **모든 step의 p/v 및 step1의 m**이다. 그 범위를 넘어 모든 optimizer 내부 임시값까지 PyTorch와 bitwise 같다고 주장하지 않는다. unscale gradient와 GradScaler skip parameter는 raw-bit 검사이고, async 8-step ring은 parameter max-abs ≤1e-9의 tolerance 검사다. ring을 0-bit 검사로 표기하지 않는다.

#### ResBlock의 세 reference를 분리한다

| 비교 | 15개 block case 중 0.002 이내 | 최대 원시 NRMSE | 의미 |
| --- | ---: | ---: | --- |
| v10 대 fresh-process v9 composed FP16 | 15/15 | 0.001748296833569940 | 기존 v9 실행에 대한 추가 차이 게이트 통과 |
| v10 대 native FP16 | 8/15 | 0.024666257201940524 | 7 cases에서 0.002 초과 |
| v10 대 FP32 | 0/15 | 0.024648392781194538 | 모든 case의 일부 gradient가 0.002 초과 |
| native FP16 대 FP32 | 0/15 | 0.016253085008026635 | 기본 FP16 경로도 일부 gradient 초과 |

case는 B8/C256/T320, B8/C128/T3200, B8/C64/T6400, B8/C32/T12800 각각 K3/7/11과 세 비정렬 shape다. 최악의 v10/v9 비교는 B8/C32/T12800/K11의 dw4다. 반면 v10/native-FP16과 v10/FP32의 최대 차이는 B8/C128/T3200/K3의 db4에 있었다. 따라서 “동일 정밀도이면 어떤 구현과도 0.002 이내”라고 일반화해서는 안 된다. 이 screening의 통과 대상은 **v9 composed execution**이다. 전체 case 원자료 (`results/v10/screen03/blocks/resblock.json`)

추가로 signed-zero backward NRMSE 0, mask fallback NRMSE 0을 관측했고, 실제 module hook에서 WeightNorm parameter gradient와 frozen-weight/input-gradient 경로를 검사했다. module hook의 통계는 calls0→1, pairs0→3으로 바뀌어 해당 module 검사가 C++ block 경로를 실행했음을 확인했다.

작은 convolution 출력 차이도 h가 0 근처에 있으면 \(\phi'(h)\)를 0.1에서 1로 바꿀 수 있다. 이 경우 local derivative 차이는 0.9이므로 isolated Conv의 forward NRMSE만으로 nonlinear dW/dB NRMSE를 직접 제한할 수 없다. 이는 관측을 이해하는 수학적 기전이며, 이 로그만으로 모든 차이의 원인을 정량 분해한 결과는 아니다. **native FP16/FP32에 대한 gradient 초과는 해결됐다고 표기하지 않는다.** 최종 판단에는 기존 v9 대비 차이, unchanged FP32-reference Conv/MPD gate, 실제 6-epoch loss와 오디오 결과가 함께 필요하다.

#### GPU U-cache와 하드웨어 확인

72개의 서로 다른 frozen C32/K3 weight를 두 번 순회했다. 첫 순회는 misses72, hits0, entries72, evictions0, bytes884,736이었다. 두 번째 순회에서는 misses72를 유지하면서 hits72가 되었고 entries72·evictions0을 유지했다. 같은 storage의 다른 offset, 일반 weight mutation, versionless inference tensor mutation 검사도 통과했다. 이는 **72개 소형 weight의 캐시 기능 검사**이며 실제 모델의 72개 mixed-channel weight가 모두 상주했다는 측정이 아니다. `results/v10/screen03/ops/cache.json`

같은 결과의 runtime profile은 gfx1030, total VRAM17,163,091,968 bytes(15.984375 GiB), physical CU80, HIP multiprocessors40, verified topology, flagship gear, cache128, transform512 MiB, C++ transformed-U cache384 MiB를 기록했다. profile의 `split_t_target=80`은 diagnostic hint이며 실제 dispatch/split에 적용되지 않는다.

#### 세 타깃 빌드 자원

| Architecture | metadata가 확인된 kernel 수 | VGPR spill | SGPR spill | scratch bytes >0 | 최대 scratch |
| --- | ---: | ---: | ---: | ---: | ---: |
| gfx1030 | 207 | 0 | 0 | 0 | 0 |
| gfx1031 | 207 | 0 | 0 | 0 | 0 |
| gfx1032 | 207 | 0 | 0 | 0 | 0 |

HIP/C++ warning은 각각 0이었다. 빌드마다 갱신되는 manifest 대신 build03 원시 로그 (`results/v10/jobs/build-screen-03/stdout.log`)에 보존된 resource summary를 근거로 삼는다. build03 바이너리 SHA는 다음과 같다.

- HIP shared library: cd42b1175a3cf22e71b3695bbb2b5a65cae866a6299787e354b67efa26041f0f
- C++ Python extension: 54f2626a7fbc5abe982ab8b8b247d124c03df0912846e5b910ebf3e15f2b4609

이 표는 compile/resource 검증이다. gfx1031/gfx1032 실기기 실행과 최종 소스의 전체 benchmark 통과를 뜻하지 않는다.

### 4.5 아직 남은 불확실성

- nonlinear block의 native FP16 및 FP32 gradient 비교 초과는 4.4절 원자료대로 남아 있다. v9 비교 통과를 그 실패의 해결로 바꾸어 쓰지 않는다.
- transform 연산 수 감소, cache hit, launch 절감이 최종 학습·추론 latency 개선으로 얼마나 이어지는지는 ABBA가 결정한다. 현재 policy cutoff가 모든 임의 T/B의 최적 crossover라는 근거는 없다.
- 34개 가변 shape의 primitive forward 통과와 실제 sample-rate별 Synthesizer·full autograd 통과는 별개의 범위다.
- 실제 프로덕션 pipeline에서 fused ResBlock calls와 U-cache의 전곡 상주 상태는 최종 worker 통계로 확인해야 한다. AMP 호출 수만으로 fused kernel 사용을 주장하지 않는다.
- 원본 FP32에서 Synthesizer AMP로 바뀐 출력의 SNR/Multi-STFT, seed·dtype에 따른 RNG 차이, unmodified 반복 간 차이는 아직 최종 판정 전이다.
- 당시 실제6-epoch 학습과273.9초 전체 녹음 E2E ABBA는 미측정 상태였다. 후속 bundle의 결과와 남은 범위는 본문에 기록한다.
- universal 기어는 설계·컴파일 범위에서 제공하지만, 이 작업에서 실제로 사용할 수 있는 GPU는 RX6900XT 한 대다.


### 4.6 final05 공식 Op·optimizer·cache 검증

최종 source/binary/preset 묶음을 2026-11-28 10:26:39 UTC에 동결했다. `results/v10/final/frozen_manifest.json`은 **101개 artifact**와 aggregate digest **e544471c0722703cd5499366ab5af88c5243a21507cf11f2cc3e2bb54f84dd6a**를 기록한다. base commit은 e6932c05c3d1406c922c6e66205ecafef89462bc, branch는 main으로1절의 작업장 기준과 같다. 최종 `results/v10/final/build_manifest.json`의 SHA는 **e515086fcf92da8dfe11e216c82dcdd0979fdce537ad09702624fe950398aaab**다.

final/ops/summary.json (`results/v10/final/ops/summary.json`)의 여덟 fresh-process worker(conv45,ragged_autograd,resblock_reference,resblock,shapes,cache,adamw,mpd)는 모두 rc0·해당 검증 PASS·artifact 전후 동일이었다. summary artifact dict도 frozen manifest의101개 dict와 동일했다. 각 worker의 전후 VRAM은17,182,720 bytes로 시작100 MiB/종료50 MiB gate를 지켰다. **이 완료 범위는 Op·optimizer·cache이며, Synthesizer·6-epoch 학습·전곡 pipeline의 최종 결과는 아직 별도다.**

#### 최종 수치 범위

| 검사 | 최종 원시 결과 | 판정 |
| --- | ---: | --- |
| Conv45 fwd / dX | 0.0011211109688725278 / 0.0011316059869116797 | 각 ≤0.002 |
| Conv45 dW / dB | 0.0002559741683233481 / 0.00027602580799599607 | 각 ≤0.002 |
| active-HIP ragged autograd9개 | 최대0.0011372350985557455 | 9/9, fwd/dX/dW/dB 모두 ≤0.002 |
| MPD D-step gradient | 0.0005739097323776684 | ≤0.0007 |
| 가변 길이 primitive34개 | 최대0.0011436688502715925 | 34/34 ≤0.002 |
| 3-pair ResBlock 대 v9 composed FP16 | 최대0.001748296833569940 | 15/15 ≤0.002 |
| 3-pair ResBlock 대 native FP16 | 최대0.024666257201940524 | 7/15 cases에서 초과 |
| 3-pair ResBlock 대 FP32 | 최대0.024648392781194538 | 15/15 cases에서 일부 gradient 초과 |

근거: Conv45 (`results/v10/final/ops/conv45.json`), ragged autograd (`results/v10/final/ops/ragged_autograd.json`), MPD (`results/v10/final/ops/mpd.json`), shapes (`results/v10/final/ops/shapes.json`), ResBlock (`results/v10/final/ops/resblock.json`).

새 ragged 검사는 B4/C128/T3203,B8/C128/T3211,B8/C64/T6403을 K3/7/11×D1/3/5의 Latin-square로 배치한다. 여섯 case는 Coset fwd/dX, 세 case는 implicit HIP를 실행했고 **아홉 case 모두 실제 HIP hit를 assert**하여 native fallback만 실행한 채 통과하는 일을 막았다. 모든 길이·batch·sample rate의 전체 Cartesian product autograd를 검사했다는 뜻은 아니다.

최종 full ResBlock의 signed-zero backward와 mask fallback NRMSE는 각각0이며, 실제 WeightNorm module과 frozen-weight/input-gradient 검사는 통과했다. native FP16/FP32 gradient 한계는 screening 때와 동일하게 남았다. JSON group PASS는 **명시된 v9 reference에 대한 실행 호환성**의 PASS이고 FP32/native 비교의 초과를 덮어쓰지 않는다.

#### ExactAdamW와 eval→step→eval GPU 회귀

최종 adamw.json (`results/v10/final/ops/adamw.json`)의 FP64 exact 검사는1,048,589 elements·4 steps에서 기존 v7 FP64 kernel의 p/m/v와 raw-bit 일치를 확인했다. 기존 PyTorch FP64 reference에 대한 범위는 모든 step의 p/v, step1의 m이며 최대 절대 차이는0이다. fused unscale의 raw-bit 검사와 norm relative error7.9e-8, inf backoff, mutation invalidation, 8-step ring tolerance 검사도 통과했다. FP64 arithmetic의 exact 계약은 유지한다.

추가 GPU 회귀는 **training forward를 거치지 않고 eval→실제 HIP optimizer step→eval**을 수행했다.

| 관측 | 최종 결과 |
| --- | --- |
| 실제 HIP step 수 | 2 |
| 갱신 step의 Parameter version | 1→2 |
| Parameter identity | 유지 |
| eval Half shadow | 갱신 확인 |
| cached Coset 대 fresh weight 출력 NRMSE | 0 |
| 갱신 후 출력 대 갱신 전 출력 NRMSE | 0.27429671500208364 |
| found_inf skip 시 parameter/moments/step | bitwise 그대로 |
| found_inf skip 시 version | 2→3, eval cache 보수적 무효화 |

마지막 두 행은 서로 다른 계약이다. found_inf가 실제 optimizer 수치 갱신을 건너뛸 때 p/m/v/step 값은 그대로이고, cache metadata인 version만 증가시킨다. raw-pointer kernel dispatch 뒤 **v10에서만** Parameter version을 명시 증가시키므로 CPU-side cache/autograd guard가 갱신을 볼 수 있으며 추가 GPU synchronization은 요구하지 않는다. 일반 Parameter에 eval shadow가 영구 부착되는 문제는 detached view로 수명을 묶어 처리했다. [optimizer dispatch 구현](src/applio_hip_hook.py), [eval cache 구현](src/v10_resblock_hook.py)

#### 최종 U-cache·build identity

최종 cache 검사 (`results/v10/final/ops/cache.json`)는 frozen72 weights의 첫 순회 misses72/hits0에서 다음 순회 misses72/hits72로 바뀌었고, entries72·evictions0·bytes884,736을 유지했다. mutation·storage offset·versionless inference tensor 갱신 검사도 모두 통과했다. runtime은 verified80-CU gfx1030 flagship/cache128/shared-input=true를 보고했다.

세 architecture는 각각209 kernels의 metadata를 확인했고 VGPR/SGPR spills0,scratch0,HIP/C++ warnings0이었다. 최종 manifest가 고정한 HIP binary SHA는 **dfb477d454c27a0e934c7d495b9fc8d89c1099479cc0f7751144e23dc8c1b65a**, C++ extension SHA는 **4b22a68abff56e30324ed67dbddf0c279e9250adae07d532ca98b2dd5ba56c55**다. 모든 후속 final arm도 이 묶음과 같은 artifact identity를 유지해야 한다.


### 4.7 final05 universal 기어 검증

final/universal/summary.json (`results/v10/final/universal/summary.json`)은 같은 RX6900XT에서 universal gear를 강제하여 cache worker를 실행한 결과이며 PASS다. artifact dict는 final05의101개 묶음과 같고 전후 SHA도 유지됐다.

| Runtime 관측 | 실제 값 |
| --- | --- |
| 물리 장치 | gfx1030,80 CU,15.984375 GiB |
| 선택된 gear / flagship | universal / false |
| U-cache slots | **96** |
| transform scratch 예산 | 256 MiB |
| U-cache byte 예산 | 192 MiB |
| split-T diagnostic hint | 64; 현재 dispatch/split 선택에는 미사용 |
| 72 weights 두 번째 순회 | hits72,misses72,entries72,evictions0 |
| 번들 CSV replay | **skipped,loaded rows0** |
| TunableOp / tuning / record-untuned | 모두 false |
| CSV source SHA | 전후 동일 |

번들 CSV skip reason은 gfx1030/80CU/16GiB의 **flagship gear를 요구한다**는 것이다. 실제 카드의 사양이 같아도 universal 강제 모드에서는 해를 재생하지 않고 안전한 기본 경로를 사용했다. mutation·offset·versionless tensor 검사도 통과했다. 이는 같은6900XT의 universal branch 실행 검증이며 gfx1031/gfx1032 실기기 결과로 확대하지 않는다.


## 5. 학습 검증의 개발 기록

당시의 빈 ABBA 계획표는 생략한다. v9-v10 및 v1-v10의 실제6-epoch 결과는 final07 보존 snapshot에 있으며, 아래에는 개발 단계의 cold pilot만 독립된 증거로 보존한다.

### 5.1 실제 feature 학습 1-epoch pilot

`results/v10/train/pilot_1ep/arm_result.json`의 pilot은 실제 학습 **31 steps/1 epoch**를 완료하고 모델 export까지 성공했다. export된 checkpoint를 CPU에서 다시 열어 **457개 weight tensor가 모두 finite**임을 확인했다. v10 ResBlock 통계는 calls372, pairs1116, fallback0이므로 학습 중 실제 C++ fused block을 사용했다.

| 관측 | 값 | 해석 |
| --- | ---: | --- |
| 완료 epoch / steps | 1 / 31 | 실행·export smoke 범위 |
| epoch wall | 18.7317316532135 s | cold 첫 epoch, steady 아님 |
| 전체 process wall | 34.27591281599962 s | setup·export 포함 |
| nonfinite loss | 0 | 31 steps의 loss gate 통과 |
| D / G nonfinite-gradient counters | 5 / 9 | loss finite와 별도로 기록된 GradScaler 관련 관측 |
| 최종 GradScaler scale | 128 | 모든 gradient가 finite였다고 표현하지 않음 |
| peak VRAM | 로그 기준 4.68 GB | 해당 pilot의 관측 |
| steady_median_s | null | steady 속도 추정 없음 |

첫 step에 setup/compile 비용이 몰렸으며, 이 18.73초를 v9의 5.91초 steady epoch와 비교하지 않는다. 6-epoch nonfinite loss0과 장기 안정성은 아직 별도의 최종 게이트다. 로그에는 feature 학습이 완료되어도 index 생성용 extracted 경로가 없다는 후속 메시지가 있지만, 요청한 pilot training과 model export는 성공했고 index 생성 성과로 보고하지 않는다. 원시 학습 로그 (`results/v10/train/pilot_1ep/run.log`)


## 6. Synthesizer 추론·오디오 평가

**final05 측정 완료·미채택 — 세 relative-SNR gate 실패. 4초40k는20.092999267578126 ms로18 ms 목표 MISS. 후속 bundle의 판정은 본문을 따른다.**

4초와 비정렬 길이, 다중 sample rate에서 같은 입력·noise 조건과 별도 실제 unmodified inference를 기록한다. 타이밍 구간에서 seed reset을 제외하고, source/binary가 바뀌면 최종 측정을 다시 수행한다.

FP32/FP16의 RNG 생성 dtype이 바뀌면 seeded waveform이 단순 반올림 오차 이상의 차이를 보일 수 있다. matched-noise 진단을 사용한다면 실제 unmodified 출력과 구별해 표기하며, 그 결과를 실제 프로덕션 경로의 출력으로 대체하지 않는다.

### 6.1 final05 9-case 측정 완료 — 품질 기준 미충족으로 미채택

final/inference/summary.json (`results/v10/final/inference/summary.json`)은32k/40k/48k×1.37/4.0/9.63초의9개 case와 모든 ABBA timing을 완료했고 artifact identity도 final05와 같았다. **결과의 pass는 false다.** Native FP16의 FP32-reference SNR 대비0.5 dB 이내라는 기존 guard가 아래 세 case에서 실패했다.

| Sample rate / 길이 | native FP16→FP32 SNR dB | v9→FP32 SNR dB | v10→FP32 SNR dB | native 대비 v10 하락 dB |
| --- | ---: | ---: | ---: | ---: |
| 32k / 1.37초 | 52.11206730658465 | 52.204410751246115 | 51.49225203927823 | **0.6198152673064214** |
| 32k / 9.63초 | 59.299142153537396 | 59.28771571777129 | 58.561344862780054 | **0.7377972907573422** |
| 48k / 1.37초 | 58.63928007993159 | 59.03137673601166 | 57.86958017842789 | **0.7696999015036994** |

이 세 case의 v9는 같은 relative guard를 통과한다. v10의 절대 FP32 SNR≥40 dB,native-pair SNR≥55 dB,unmodified native-pair SNR≥55 dB,finite,cross-process NRMSE 조건은9개 모두 통과했으며 cross-process NRMSE는 모두0이었다. 그래도 **기존0.5 dB 기준을 완화해 final05를 승인하지 않는다.** 이 실패들은 latent noise를 맞춘 diagnostic에서 발생했으므로 실제 pipeline FP32/AMP의 RNG 차이와 분리해서 kernel·dispatch 원인을 조사한다.

모든 latency 측정값은 남겨 두되 현재 후보의 승인된 성능으로 표현하지 않는다. 전체 resident-model unmodified Synthesizer.infer,feature extraction 제외,FP16 비교다.

| Sample rate | 길이 s | v9 중앙값 ms | v10 중앙값 ms | 측정된 시간 감소 | 해당 audio gate |
| --- | ---: | ---: | ---: | ---: | --- |
| 32k | 1.37 | 13.190677 | 10.693604 | 18.930596% | FAIL |
| 32k | 4.00 | 22.327886 | 18.700101 | 16.247778% | PASS |
| 32k | 9.63 | 55.631101 | 39.947074 | 28.192911% | FAIL |
| 40k | 1.37 | 15.439988 | 13.458725 | 12.832022% | PASS |
| 40k | 4.00 | 22.734412 | 20.092999 | 11.618565% | PASS |
| 40k | 9.63 | 73.700594 | 46.762339 | 36.550933% | PASS |
| 48k | 1.37 | 15.334794 | 13.530653 | 11.765018% | FAIL |
| 48k | 4.00 | 30.948034 | 25.822761 | 16.560899% | PASS |
| 48k | 9.63 | 72.911190 | 55.036715 | 24.515407% | PASS |

4초40k의20.092999267578126 ms는18 ms 목표에도 도달하지 못했다. 짧은1.37초 case의18 ms 이내 결과를4초 목표 달성으로 간주하지 않는다. Mask별 원인 분리 뒤 새로운 source/preset 묶음을 재동결하면 그 묶음의 formal 결과로 다시 판정한다. 현재 final05 Op·FP64·cache PASS는4.6절의 역사적 검증 결과로 유지한다.


### 6.2 build03의 4초 resident FP16 Synthesizer screening

아래 timing은 feature extraction 없는 **unmodified Synthesizer.infer**다. 모델은 resident FP16이며, 실제 파일 변환의 원본 FP32→scoped AMP 비교와 다르다. 각 sample-rate 설정과 해당 pretrained generator를 따로 로드했다. 40k는 G_KLM_HFG_40k,32k/48k는 해당 hifi-gan f0 generator를 사용했으며, E2E의 학습 완료 voice_model_A checkpoint와도 구별한다.

| Sample rate / 출력 길이 | v9 중앙값 ms | v10 중앙값 ms | 시간 감소 | 18 ms 미만 |
| --- | ---: | ---: | ---: | --- |
| 32k / 4초 | 22.488611 | 18.661333 | 17.018737% | MISS |
| 40k / 4초 | 22.537832 | 20.591219 | 8.637089% | MISS |
| 48k / 4초 | 30.970472 | 26.560701 | 14.238630% | MISS |

이는 build03 초기 screening이며 최종 build05 결과는 별도로 판정한다. 특히 **40k 18 ms 목표는 이 시점에 달성하지 못했다.** 40k 원자료 (`results/v10/screen03/inference/summary.json`), 32k/48k 원자료 (`results/v10/screen03/multisr/summary.json`)

오디오 검사는 두 경로로 나눴다. FP32와의 직접 비교는 동일한 latent epsilon을 주입하는 matched-noise diagnostic이며 enc_p→flow→decoder를 명시 실행한다. 실제 unmodified inference는 별도로 호출해 native FP16 대비 및 재실행 차이를 확인했다. exported comparison WAV는 matched-noise 결과이므로 이를 pipeline의 unmodified 출력이라고 부르지 않는다.

| Sample rate | matched v10/FP32 SNR dB | matched Multi-STFT 평균 NRMSE | unmodified v10/native FP16 SNR dB | unmodified v10 cross-process NRMSE |
| --- | ---: | ---: | ---: | ---: |
| 32k | 56.296205 | 0.0010920192257292606 | 61.209114 | 0 |
| 40k | 43.056897 | 0.004786636025288355 | 59.776616 | 0 |
| 48k | 54.874020 | 0.0013760889058468860 | 62.508389 | 0 |

세 case 모두 이 하네스의 audio gate를 통과했다: matched FP32 SNR≥40 dB, native FP16의 FP32 SNR 대비 하락≤0.5 dB, matched 및 unmodified native-FP16 비교 SNR≥55 dB, cross-process waveform NRMSE≤0.002, finite 출력. 이는 해당 입력·모델·precision에서의 screening이며 최종 실제 전곡 음질 평가를 대신하지 않는다.

### 6.3 GPU profiler에서 확인한 실행과 비용

profile/summary.json (`results/v10/screen03/profile/summary.json`)은 40k·4초·resident FP16·v10 unmodified inference에 annotation을 추가한 **진단 전용** 기록이다. warmup5회 후 5회를 profile했다.

- 총 kernel event4180개, inference당836개.
- kernel duration 합계/5는 **17.2306662 ms**다. profiler overhead와 event 합계를 포함하므로 end-to-end elapsed latency나 18 ms 달성 근거로 쓰지 않는다.
- peak allocated VRAM은 약453.7993 MiB였다.
- module annotation의 Synthesizer/enc_p/flow/dec/ResBlock 값은 inclusive이며 서로 중첩된다. 같은 이름의 CPU-correlated row와 GPU annotation row까지 있어 **module rows를 합산하지 않는다.**

실제 kernel event를 분류하면 K11 fused input transform이 inference당1.2449034 ms, C32 fused implicit의 residual epilogue 버전이1.1229762 ms, residual 없는 버전이0.9915278 ms였다. 이 개별 관측은 transform·implicit 구간의 추가 정책 개선을 검토할 근거이고, 중첩된 module 합계를 통해 전체 시간의 몇 퍼센트라고 계산하지 않는다.

실제 모델 cache의 관측은 다음과 같다.

| 통계 | warmup5회 후 | 추가 profile5회 후 |
| --- | ---: | ---: |
| fused ResBlock calls / pairs | 60 / 180 | 120 / 360 |
| normalized-weight cache hits / misses | 288 / 72 | 648 / 72 |
| U-cache hits / misses | 168 / 42 | 378 / 42 |
| U-cache entries / evictions | 42 / 0 | 42 / 0 |
| U-cache bytes | 35,094,528 | 35,094,528 |

현재 선택된 transform 경로가 42개 U entries를 썼으므로 “72개 U가 모두 생성되어 상주했다”는 뜻은 아니다. Python normalized-weight cache에서는 실제72개 weight의 miss가 첫 사용 뒤 증가하지 않았고, 추가 inference에서 hits만 늘었다. 이는 4.4절의 소형 synthetic72-weight 검사보다 실제 Synthesizer에 가까운 reuse 증거다. FP32 master+AMP인 실제 E2E의 동일 통계는 final worker에서 다시 확인한다.


## 7. 실제 RMVPE + HuBERT + Synthesizer E2E

### 7.1 입력과 모델

- 실제 로컬 녹음: `full_recording_A.wav`, 원본273.9181875초/48 kHz. 음악/대사 여부는 식별하지 않았으며 콘텐츠 범위는 본문을 따른다.
- 첫 16초·60초 clip과 273.9181875초 전체 recording을 각각 16 kHz로 준비했다. 전곡 입력은 4,382,691 samples이며 반복·합성·가짜 feature 입력을 사용하지 않았다.
- 학습된 voice checkpoint: `voice_model_A_100e_3100s.pth`.
- matching embedder: KLM-SVM HuBERT.
- pitch: 실제 RMVPE.
- index retrieval은 두 arm 모두 0, pitch guidance는 켠다.
- 입력·모델 SHA와 config: pipeline_inputs/manifest.json (`results/v10/pipeline_inputs/manifest.json`).

16초·60초 입력은 excerpt이며 stockfull은 원본273.9181875초 전체에 해당한다. 당시의 **native controls 생략 계획은 폐기했다.** final07 전체 파일 측정은 기본 clip suite와 분리한 primary ABBA, warmup1·timed repeat1에 native FP32/native AMP controls까지 포함한다. 전체 파일의 실제 결과와 품질 판정은 본문에 기록한다.

전곡 추가 준비는 CPU에서 수행했고 HIP context는 열리지 않았다. 기존 clip은 source로 재계산한 waveform과 sample bitwise equality를 검사했다. 한 번의 재저장으로 WAV container SHA가 바뀌었으므로 최종 입력 identity는 현재 manifest를 사용한다. 이후 준비 스크립트는 기존 WAV의 sample equality를 확인하고 파일을 재사용하여 container SHA도 보존한다. CPU 준비 기록 (`results/v10/jobs/pipeline-inputs-full-check/stdout.log`)

### 7.2 시간 측정 범위

기본 E2E wall에는 WAV 입력 읽기, 실제 pipeline, 매 변환의 RMVPE loading/F0 extraction, HuBERT feature extraction, Synthesizer, 청크 결합, pipeline 종료 purge, WAV 출력 쓰기가 포함된다.

미리 적재한 Synthesizer/HuBERT의 setup 시간은 따로 기록한다. seed reset은 타이밍 밖이다. 추가 operator profile은 timed ABBA와 분리된 pass다.

worker는 각 v10 case에서 fused ResBlock call counter가 실제로 증가했는지 assert하고 최종 ResBlock statistics, runtime profile, U-cache statistics를 기록한다. 원래 inference의 first/last timed 출력 및 A1/A2·B1/B2 fresh-process 출력을 별도로 비교한다. timed repeat가 1이면 first/last가 별도 반복이라는 주장을 하지 않고 `distinct_timed_iterations=false`로 표시한다.

### 7.3 결과

**아래는 final05 stock16의 primary·matched ABBA 및 native controls 품질 screening이다. final05 후보의 미채택 결과를 보존하며, 후속 bundle의 실제 전체 파일 결과와 섞지 않는다.**

| 비교 | 케이스 | v9 wall | v10 wall | 시간 감소 | WAV/청크 검증 |
| --- | --- | --- | --- | --- | --- |
| stock FP32 대 v10 AMP | stock16, final05 screening | 1.0794542220010044 s | 0.7981438039987552 s | 26.060430564695825% | 1 chunk, 결과 해석7.6절 |
| matched AMP | stock16, final05 screening | 0.8105837285020243 s | 0.7946578185001272 s | 1.9647458296909726% | 1 chunk, 결과 해석7.6절 |

### 7.4 첫 실제 pipeline smoke

screen03/pipeline_smoke/result.json (`results/v10/screen03/pipeline_smoke/result.json`)은 v10 AMP의 short16을 **warmup 없이 한 번** 실행한 smoke다. RMVPE·matching HuBERT·학습된 Synthesizer를 실제로 통과했으며 다음 네 청크를 관측했다.

| 청크 | 16k 입력 samples | 입력 seconds(패딩 포함) | Synthesizer frames |
| --- | ---: | ---: | ---: |
| 1 | 89,760 | 5.61 | 560 |
| 2 | 96,160 | 6.01 | 600 |
| 3 | 104,960 | 6.56 | 654 |
| 4 | 93,600 | 5.85 | 584 |

wall9.057697297997947초, output639,200 samples/40k, finite=true, chunk purge skip4, scoped Synthesizer AMP call4였다. 출력 길이는 실제 source pipeline의 frame/crop 결과로 기록하며, baseline과 길이·수치가 일치하는지는 ABBA에서 비교해야 한다.

CPU에서 smoke WAV의 RIFF data를 읽어 확인한 결과, short16.wav와 latest 모두 IEEE FLOAT32/40k/639,200 samples, peak0.97900390625,RMS0.2322398556328784,min−0.9521484375,max0.97900390625였고 finite·±1범위를 만족했다. 현재 pipeline source (`runtime/applio/rvc/infer/pipeline.py`)는 float NumPy array를 반환하며 int16 변환을 하지 않으므로 청취용 WAV를32768로 다시 나눌 필요가 없다.

이 값은 cold single-arm smoke이므로 speedup, stock chunk latency, 전곡 완료 또는 최종 음질 통과로 표현하지 않는다. 이 smoke는 fused-call 통계 assert를 하네스에 추가하기 전 결과다. 마지막 frozen run에서는 각 case별 C++ ResBlock 호출 증가와 cache statistics를 함께 기록한다.


### 7.5 실제 pipeline 품질 비교의 해석

pipeline 하네스의 primary는 v9 FP32 대 v10 scoped AMP,matched는 v9 AMP 대 v10 AMP이며 native FP32/native AMP control도 각각 실행한다. 입력 features를 합성하거나 latent noise를 교체하지 않고 source Synthesizer.infer를 호출한다.

원본 Synthesizer.infer (`runtime/applio/rvc/lib/algorithm/synthesizers.py`)는 m_p의 dtype을 따르는 torch.randn_like(m_p)로 latent epsilon을 만든다. 따라서 FP32와 AMP에 같은 seed를 줬다는 사실만으로 동일한 epsilon을 보장할 수 없다. 실제 primary WAV 비교는 precision 전환과 그 RNG 차이까지 포함한 출력 비교다. 같은 AMP의 v10↔v9/native 비교는 추가 kernel·cache 경로의 차이를 더 직접적으로 보여 준다.

이 하네스는 원시 SNR/Multi-STFT·반복 지표를 저장하고 결과 상태를 “measured; audio gate must be evaluated from unrounded metrics”로 둔다. 실행 성공만으로 오디오 PASS를 선언하지 않는다. native AMP↔native FP32 WAV의 CPU 비교를 함께 보면 precision/RNG의 기본 차이를 확인할 수 있다. 그 차이는 실제 출력 지표로 기록하며, synthetic matched-noise의 기존 기준이나 final05의 세 실패를 변경하는 근거로 사용하지 않는다.

stock16 품질 screening은 warmup1,timed repeat1,all suite 및 native controls를 포함한다. 각 suite A1/A2·B1/B2 fresh-process 비교는 가능하지만 한 worker 내 별도 timed 반복은 한 번뿐이므로 within-process first/last 일치를 독립 반복 검증으로 표현하지 않는다. 후보 정책이 확정되기 전 pipeline 결과도 측정 상태로 유지한다.

### 7.6 final05 stock16 실제 품질 screening — 측정 완료, 후보 채택 아님

ABBA 원자료 (`results/v10/pipeline_quality_stock16_01/summary.json`)와 CPU WAV 평가 (`results/v10/pipeline_quality_stock16_01/quality_assessment.json`)는 final05의 같은 101-artifact digest `e544471c0722703cd5499366ab5af88c5243a21507cf11f2cc3e2bb54f84dd6a`를 사용했다. coordinator 전후 및 열 개 worker 전후 artifact, 입력 manifest가 모두 frozen manifest와 일치했다. CPU 평가는 Torch를 import하지 않고 저장된 float WAV를 읽어 수행했으며, waveform이나 모델을 수정하지 않았다.

각 worker는 warmup1·timed repeat1이고, 순서는 native FP32, native AMP, primary A1/B1/B2/A2, matched A1/B1/B2/A2다. stock16은 모든 arm에서 실제 한 청크였으며 16k 입력288,000 samples(패딩 포함), Synthesizer1,798 frames, 출력639,200 samples/40k였다. FP32·AMP의 출력 길이는 같고 모든 sample은 finite이며 peak는0.972480833530426 또는0.97265625였다.

| 원본 WAV 비교 | waveform SNR dB | waveform NRMSE | Multi-STFT magnitude NRMSE 평균 |
| --- | ---: | ---: | ---: |
| native AMP / native FP32 | 49.08133012317328 | 0.0035150660805915368 | 0.002038856613469219 |
| v9 FP32 / native FP32 | 동일 sample | 0 | 0 |
| v9 AMP / native FP32 | 48.34328813315787 | 0.0038267984848706776 | 0.0022702207175072453 |
| v10 AMP / native FP32 | 48.2084788529215 | 0.0038866555842221396 | 0.002321026221559133 |
| v9 AMP / native AMP | 59.44875090749491 | 0.0010655220822793617 | 0.0007386000454853931 |
| v10 AMP / native AMP | 58.22988351753955 | 0.0012260433444695813 | 0.0008465329487018812 |
| v10 AMP / v9 AMP | 61.79087693539893 | 0.0008136847062760562 | 0.0005500549258586544 |

동일 sample의 SNR을 구현의 epsilon에서 나온 유한한 약287 dB로 품질 수치화하지 않고 NRMSE0으로 기록했다. primary의 v9 FP32 출력은 native FP32와 sample별로 같으므로 v10/v9 FP32의 지표는 v10/native FP32와 같다. Multi-STFT 평균은 세 resolution의 arithmetic mean이며 각각의 원시 값도 평가 JSON에 남겼다.

**native AMP의 FP32-reference SNR에서0.5 dB 이내라는 기존 상대 기준을 이 실제 출력에 적용해 관찰하면 통과하지 않는다.** v10의 SNR 감소는0.872851270251779 dB이고, v9 AMP도0.7380419900154109 dB 감소했다. v10은 v9 AMP보다0.13480928023636807 dB 더 낮았다. 이 관찰은 실제 primary에 precision·가능한 dtype별 latent RNG 차이까지 들어 있음을 함께 명시한다. absolute FP32 SNR40 dB, 같은 AMP의 native-pair55 dB 관찰은 만족하지만, 그 사실로 상대 기준 실패를 지우지 않는다. 별도 synthetic matched-noise에서 발생한 final05의 세 실패는 이 RNG 해석으로 면제하지 않는다.

A1/A2와 B1/B2의 fresh-process waveform은 FP32·AMP·v10 모두 NRMSE0, 각 STFT NRMSE0이었다. primary의 v10과 matched의 v10도 sample별로 같았다. 반면 한 worker의 first/last timed WAV는 timed repeat1이므로 같은 측정이며 독립적인 반복 증거가 아니다.

primary wall의 A 값은1.0987243449999369·1.060184099002072초, B 값은0.8048763629994937·0.7914112449980166초였다. 중앙값 기준1.0794542220010044→0.7981438039987552초로26.060430564695825% 감소했다. 같은 AMP 비교의 A는0.8014640560031694·0.8197034010008792초, B는0.7977370319968031·0.7915786050034512초로 중앙값0.8105837285020243→0.7946578185001272초,1.9647458296909726% 감소했다. 이 짧은 screening의 두 A·두 B 표본만으로 성능의 안정성이나 전곡 속도를 확정하지 않는다. primary의 전체26.06%를 fused kernel 단독 이득으로 해석하지 않는다.

각 v10 worker의 warmup+timed 두 실행 합계는 ResBlock24 calls/72 pairs/fallback0, scoped Synthesizer AMP2 calls, chunk purge skip2였다. WN cache는72 misses·72 hits, U-cache는30 entries/30 misses/30 hits/0 evictions,33,030,144 bytes였다. 이는 실제 fused path·동결 weight reuse의 사용 증거다. 모든 worker의 pre/post VRAM은17,182,720 bytes로 exclusivity gate를 통과했다. stock16은 한 청크이므로 다중 청크 간 purge 제거 효과와 전곡 완료를 대표하지 않는다.

다음 후보는 별도 frozen 경로에서 다시 검증해야 한다. final05의 이 자료는 원본 결과로 보존하며 최종 학습·전곡 ABBA 상태를 대신하지 않는다.

### 7.7 candidate06의 source linear1 반올림 진단 — 개선은 작고 상대 기준 미달

candidate06 freeze (`results/v10/candidate06/frozen_manifest.json`)의 digest는 `399657c085dacc1721e4f642d643448d7e1d2f1a67238ecc43dcdfa43c2c3ede`다. linear1 단일 변경 진단 (`results/v10/pipeline_linear_ablation06/summary.json`)은 fresh native FP32/native AMP와 v10 세 조건을 stock16 warmup1·timed repeat1로 측정했다. 세 v10 arm은 모두 runtime profile의 `coset_fp32_m_mode=1`이고 Conv·WN·입력·모델·tuning은 같으며, SourceModuleHnNSF의 linear1 계산만 자식 프로세스에서 바꿨다. 이 자료는 final05와 다른 후보의 원인 분리 측정이며 최종 성능 ABBA가 아니다.

원본은 `nn.Linear(1,1)`을 호출한다. 기존 HIP linear1 fix는 Half 곱셈 tensor를 만든 다음 bias를 별도 연산으로 더한다. 진단의 addcmul 조건은 eval·no-grad·CUDA FP16 autocast·1×1 linear에서만 `torch.addcmul(b, sine_half, weight_half)`을 사용했다. 다른 조건은 기존 함수에 맡겼고 source 파일을 수정하지 않았다.

| source linear 조건 | FP32-reference SNR dB | native AMP pair SNR dB | FP32-reference Multi-STFT NRMSE 평균 | native AMP의 FP32 SNR 대비 감소 dB |
| --- | ---: | ---: | ---: | ---: |
| 기존 linear1 fix | 48.223998726595624 | 58.393429310982945 | 0.0023154871388602677 | 0.8573313965776563 |
| linear1 fix 생략·원본 Linear | 48.290026506760455 | 58.40775536997141 | 0.0022989554347058144 | 0.7913036164128258 |
| eval addcmul | 48.290026506760455 | 58.40775536997141 | 0.0022989554347058144 | 0.7913036164128258 |

세 조건에서 actual source call은 각각2회였고 addcmul 조건은2회 모두 해당 연산을 사용했다. native AMP의 FP32-reference SNR은49.08133012317328 dB로 앞선 실제 입력 평가와 같았다. linear1 fix 생략과 addcmul은 위의 SNR·NRMSE 지표가 같고, 기존 fix보다 FP32-reference SNR을0.06602778016483057 dB 개선했다. 그러나 상대 감소는 여전히0.7913036164128258 dB로 기존0.5 dB 기준을 초과한다. 따라서 이 source rounding 차이는 관측 가능한 개선 지점이지만 실제 pipeline 품질 차이의 주원인이라고 결론내릴 수 없다.

v9 batched-WN 통계는 세 v10 arm 모두 scopes/tensors/hits/fallbacks가0이었다. 이는 `Synthesizer.forward`에 설치된 batch scope가 실제 `.infer()` 경로에서 사용되지 않았음을 보여준다. 개별 custom WN/half-shadow는 별도 경로이므로 이0을 WN 전체가 native였다는 뜻으로 해석하지 않는다. 최종 후보 채택에는 기존 품질 계약과 실제 학습·다중 청크·전곡 검증이 그대로 필요하다.

### 7.8 candidate06의 eval WeightNorm 단일 변경 — 실제 pipeline 차이의 큰 원인을 확인

WN 진단 원자료 (`results/v10/pipeline_wn_ablation06/summary.json`)는7.7절과 같은 candidate06 digest `399657c085dacc1721e4f642d643448d7e1d2f1a67238ecc43dcdfa43c2c3ede`에서 수행했다. 기존 native FP32/native AMP/v10 original의 artifact와 WAV SHA를 확인해 기준 자료를 재사용하고, stock16 warmup1·timed repeat1의 v10 worker 하나를 새로 실행했다. 원래 linear1 fix, FP32M mode1, 기본 Conv mask, GEMM tuning, cache·Half shadow flags를 유지한 채 **eval/no-grad WeightNorm 함수만 원본 PyTorch 계산으로 되돌렸다.**

| 비교·지표 | 기존 custom WN | native eval WN |
| --- | ---: | ---: |
| native FP32-reference waveform SNR dB | 48.223998726595624 | 48.91059887346705 |
| native AMP pair waveform SNR dB | 58.393429310982945 | 61.255053940051596 |
| FP32-reference waveform NRMSE | 0.0038797171417270537 | 0.003584842307053752 |
| FP32-reference Multi-STFT NRMSE 평균 | 0.0023154871388602677 | 0.0021133684485014257 |
| native AMP pair Multi-STFT NRMSE 평균 | 0.0008322425901875071 | 0.0005947467444665356 |
| native AMP의 FP32 SNR 대비 감소 dB | 0.8573313965776563 | 0.170731249706229 |

이 단일 변경으로 FP32-reference SNR이0.6866001468714273 dB 개선되었고, 상대 감소가0.5 dB 안으로 들어왔다. absolute FP32 SNR40 dB와 native-pair55 dB 관찰도 만족했다. 따라서 이 실제 입력에서의 미달은 새 Coset만의 문제가 아니며, 기존 개별 custom WN의 eval 수치 경로가 큰 기여를 했음을 확인했다. source linear1의0.066 dB 개선보다 영향이 컸다.

실수 연산에서 두 normalization은 같은 \(w=g\,v/\|v\|_2\)를 계산한다. 실제 부동소수점 구현과 이후 FP16 cast·비선형 합성기의 전체 결과를 평가하면 위와 같은 차이가 생겼다. 이 진단은 WN 함수를 통째로 교체했으므로 특정 reduction 명령이나 단일 weight의 rounding bit까지 원인으로 확정하지 않는다. precision 단계별 작은 오차가 서로 독립이라고 가정하지 않고 최종 waveform과 Multi-STFT로 판정한다.

actual native eval WN calls138회 중 CUDA AMP calls136회를 기록했다. runtime profile은 mode1, U-cache는30 entries/30 misses/30 hits/eviction0,33,030,144 bytes였으므로 native WN 평가와 동결 weight/U reuse는 함께 동작했다. `APPLIO_HIP_WN_FUSED=1`, `APPLIO_HIP_WN_ALL=1`도 유지했다.

이 결과를 바탕으로 [applio_cast_fusion.py](src/applio_cast_fusion.py)의 installer에서 v10 opt-in을 capture하고, `v10 && !training && !grad_enabled`일 때만 원본 WN을 반환하도록 좁게 변경했다. 학습·grad-enabled 및 v6.2/v7/v8/v9 경로는 기존 custom WN을 유지한다. source AST·compile의 CPU 검사는 완료했다. 다른 source 수정과 결합한 최종 후보의 전체 품질·학습·전곡 ABBA는 별도 frozen run에서 검증해야 하며, 이 stock16 단일 조건 통과를 전체 완료로 표현하지 않는다.

## 8. 격리·재현·최종 자료

현재 준비 결과:

- private runtime: `runtime/applio`
- 복사: 1,196 files / 2,627,070,534 bytes
- 원본 tracked SHA: 238 files 전후 동일
- `results/v10/runtime_isolation.json`
- `results/v10/protected_source_audit.json`

모든 GPU 실행은 `bench/v10_guarded_job.py`의 단일 lease로 직렬화하고, 시작 전 VRAM 100 MiB 미만 및 종료 후 50 MiB 미만을 확인한다. 두 MIOpen solver 안전 플래그와 `PYTHONDONTWRITEBYTECODE=1`을 유지한다. TMPDIR, MIOpen, HIP, Torch, Triton, Hugging Face, Numba 및 앱 결과 경로는 작업장 안에 둔다.

이 부록은 개발 당시의 격리 준비·수학적 개선·실패 후보와 원인 분리 기록을 보존한다. 현재 bundle의 품질·성능·호환성 판정과 산출물 상태는 문서 앞부분의 실제 결과를 따른다.
