# Applio RDNA2 Direct HIP (`v6.2` + `v7` 수학 커널 스위트)

[English README](README.md) · [**순정 Applio 설치 가이드 (`INSTALL.md`)**](INSTALL.md) · [`v7` 수학·Winograd 상세 보고서](V7_MATH_REPORT.md) · [최적화 핸드오프](HANDOFF_FOR_GPT6PRO.md)

**AMD Radeon RX 6900 XT (`gfx1030`, Linux ROCm 10)** 환경에서 **Applio RVC v2 (40 kHz HiFi-GAN, FP16 AMP)** 학습을 가속하는 **Direct HIP 커널 121종 (Wave32, `0 spills / 0 scratch / 0 warnings`) + PyTorch C++ 확장 Shim + Zero-sync FP64-accumulator AdamW + 커스텀 `F(4,5)` 1D Winograd & 오프라인 고정 rocBLAS TunableOp 표** 패키지입니다.

순정 [IAHispano/Applio](https://github.com/IAHispano/Applio) (`v3.6.5` / `1fd0250`, MIT) 위에 바로 올릴 수 있는 2개 파일 최소 훅 패치(`patches/applio-3.6.5-hooks.patch`, `+16/-1`줄) + 자작 MIT 오버레이(`overlay/`) + 원클릭 설치 스크립트(`scripts/apply-to-vanilla-applio.sh`)를 포함하며, **추론 경로에는 간섭하지 않습니다.**

---

## 버전별 상태 요약 (`v6.2` 청음 완료 기본값 vs `v7` 실험 opt-in)

| 구성 | Steady 중앙값 (`naguKR`, 31 st/ep) | 100ep Steady 환산 | `v1.0 (B+native)` 대비 | 빌드·수치 게이트 | 200ep 실전 학습 & 사람 청음 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 초기 순정 Linux ROCm 10 (`bs=8`) | `22.1 s/ep` | `37.0 분` | `0.52×` | — | 기준선 |
| RDNA2 `v0.8` → `v1.0 (B+native)` | `12.6 → 11.44 s/ep` | `19.1 분` | `1.00×` | — | 통과 |
| **`v6.2` (`run-applio-hip.sh` 기본값)** | **`7.06–7.11 s/ep`** | **`11.85 분`** | **`1.617×`** | **통과** (31/31 Conv, 0-bit AdamW, 외부 교차감사) | **통과** (`harukaJPKLM` 200ep `22.8분`, 청음 합격) |
| **`v7` (`--v7` / `APPLIO_HIP_V7=1` opt-in)** | **`6.285 s/ep`** | **`10.47 분`** | **`1.820×`** (`v6.2` 대비 `-11.0%`) | **통과** (121커널 0-spill, 38항목, MPD `0.000557`) | **미실시** (연구 후보; 장기 청음 검증 예정) |

> **정직한 상태 표기:** `v7` 수학 커널 스위트는 빌드·수치(`max NRMSE 0.001622 ≤ 0.002`, MPD D-step `0.000557 ≤ 0.0007`)·AMP 안정성·저장 무결성·정식 ABBA(`6.285 s/ep`, 동일 세션 `v6.2` `7.063 s/ep` 대비 `-11.02%`) 게이트를 모두 통과했지만, 도전 목표였던 `< 6.0 s/ep`에는 `0.285 s/ep` 미달했고 **100–200ep 장기 학습 및 사람 청음 검증은 아직 미실시**입니다. 따라서 `run-applio-hip.sh`는 청음까지 완료된 `v6.2`를 기본값으로 두고, `v7`은 명시적 opt-in(`--v7` 또는 `APPLIO_HIP_V7=1`)으로 제공합니다.

---

## 실측 성능 (RX 6900 XT `gfx1030`, PyTorch `2.11.0+rocm10.0.0`)

### 1. 정식 ABBA 벤치마크 (`naguKR_svm_v1n`, 8분 30초, 31 steps/ep, batch 8, FP16 AMP)
순서: `base_1 → hip_1 → hip_2 → base_2`, 각 6ep, steady = ep 3..6 (arm당 8개 원시 시간 통합).

| 벤치마크 | 구성 | Steady 중앙값 (`s/ep`) | 100ep Steady 환산 | 6ep CLI 벽시계 (평균) | AMP Grad Backoff (D / G) | Non-finite Loss |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`v6.2` ABBA** ([요약](results/final_v62_abba_summary.json)) | Base `v1.0 (B+native)` | `11.501 s` | `19.17 분` | `91.51 s` | `5 / 10–11` | `0` |
| | **`+ Direct HIP v6.2`** | **`7.112 s`** | **`11.85 분`** | **`62.60 s`** | **`5 / 10`** | **`0`** |
| **`v7` ABBA** ([요약](results/v7_formal_abba_summary.json)) | Base `v1.0 (B+native)` | `11.436 s` | `19.06 분` | `93.65 s` | `5 / 10–11` | `0` |
| | **`+ Direct HIP v7` (6플래그 + 56행 CSV)** | **`6.285 s`** | **`10.47 분`** | **`63.16 s`** | **`5 / 10–11`** | **`0`** |

### 2. 실전 200에폭 완주 & 청음 검증 (`v6.2` · `harukaJPKLM`, 8분 16초, `KLMVOCAL`, `G/D_KLM_HFG_40k`)
근거: [`results/haruka_200ep_summary.json`](results/haruka_200ep_summary.json).

| 실행 환경 | 배치 / 에폭당 스텝 | 에폭 | 총 학습 시간 | Steady `s/ep` | `loss_avg_50/g/mel` (종료 / 최저) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 과거 Windows ZLUDA (동일 6900 XT) | `bs=4` (`57 steps/ep`) | `200` | `210.21 분` (연속 실측, 공백 0) | `63.32 s` | `18.711` / `18.462` |
| **Linux ROCm 10 + Direct HIP `v6.2`** | **`bs=8` (`29 steps/ep`)** | **`200`** | **`22.81 분`** (체크포인트+인덱스 포함 `23.37 분`) | **`6.806 s`** | **`18.518` / `18.305`** |

- **음질 및 가중치 무결성:** 최종 `.pth` non-finite 텐서 `0`개, 동일 `KLMVOCAL` + `RMVPE` 추론 A/B에서 `bakenohana` `logMel_cos = 0.9916`, `tsuki` `0.9778`, 사용자 직접 청음 이상 없음 합격.
- **추론 속도 (순정 ROCm 10 + `MIOPEN_FIND_MODE=FAST`):** `116.3초` 풀곡 변환 웜 `4.88초` (`23.8×` 실시간, 콜드 `~7초`).

---

## 핵심 구성

- **`v6.2` 기본 코어 (`APPLIO_DIRECT_HIP=1`):**
  - 46개 기본 RDNA2 HIP 커널 (`Im2Col`/`Col2Im`/Transpose/`BiasGrad`/Conv1d `dW` `fdot2_f16`/Period Conv2d/Grouped Conv1d/FP64-accumulator zero-sync AdamW), `c10::DeviceGuard` C++ shim, G-step 전용 `_FP16_W_CACHE` 및 `spectral_norm` 가드, `SourceModuleHnNSF` `Linear(1,1)` FP16 수정.
- **`v7` 수학 커널 확장 (opt-in, 상세: [`V7_MATH_REPORT.md`](V7_MATH_REPORT.md)):**
  - **커스텀 `F(4,5)` 1D Winograd (`src/v7_winograd.hip`):** MPD 최종 `1024→1024 K5 S1 P2`의 공간 곱을 `20 → 8` (`60%` 절감)으로 축소하고, dX 가중치 변환은 tap 반전 연속 저장 + `U.transpose(1,2)` 뷰 `bmm`으로 `4.57×` 가속. 단독으로 약 `0.395 s/ep` 단축.
  - **Implicit GEMM (`src/v7_implicit.hip`) & Multi-`r` `dW` (`src/v7_dw_multir.hip`):** 검증된 `C32/C64/C128` 분기에만 선별 적용.
  - **Weight-norm/Cast 퓨전 (`src/rdna2_cast_fusion.hip`) & C++ Autograd (`src/applio_autograd_cpp.h`):** 반복 호출·형 변환 오버헤드 압축.
  - **오프라인 고정 rocBLAS TunableOp 56행 표 (`src/tuning/gfx1030_torch211_rocblas56_winograd.csv`):** 런타임 tuning/recording 비활성화, SHA-256 및 환경 validator 검증 후 read-only 재사용.

---

## 빌드 & 사용법

> **순정 `IAHispano/Applio`에서 처음 설치하시나요?** [`INSTALL.md`](INSTALL.md)를 참고하거나 먼저 `./scripts/apply-to-vanilla-applio.sh /path/to/Applio`를 실행해 주세요.

```bash
# 1. 빌드 (spill / scratch / warning 0 자동 게이트 포함)
APPLIO_DIR=/path/to/applio-lab ./build.sh

# 2. 연산·계약 검증
APPLIO_DIR=/path/to/applio-lab \
  /path/to/applio-lab/.venv-rocm10/bin/python bench/verify_v62_ops.py

# 2-b. v7 전체 게이트 재현 (build -> verify -> 정식 ABBA, GPU 유휴 시)
APPLIO_DIR=/path/to/applio-lab bash bench/run_v7_gates.sh v7_repro

# 3. Applio 실행
APPLIO_DIR=/path/to/applio-lab ./run-applio-hip.sh             # GUI (기본: 청음 완료 v6.2)
APPLIO_DIR=/path/to/applio-lab ./run-applio-hip.sh --v7        # GUI (실험 opt-in v7)
APPLIO_DIR=/path/to/applio-lab ./run-applio-hip.sh --cli train ...
APPLIO_DIRECT_HIP=0 APPLIO_DIR=/path/to/applio-lab ./run-applio-hip.sh  # 훅 끄기
```

## 적용 범위 및 한계
- **RX 6900 XT (`gfx1030`), PyTorch `2.11.0+rocm10.0.0`, HIP `7.15`, rocBLAS `5.6.0`, 40 kHz HiFi-GAN, FP16 AMP, `batch_size=8`** 기준 검증입니다.
- 미지원 샘플레이트(`32k`/`48k`), 배치 크기, `RefineGAN`·`spectral_norm` 설정은 안전하게 네이티브로 폴백됩니다.

## 기여
- 방향 설정, 로컬 실학습 운용 및 블라인드 보컬 청음 판정: 리포 주인.
- Direct HIP 커널 구현(`v6.2` 및 `v7` `F(4,5)` Winograd 수식 스위트): **GPT Pro**.
- 초기 `v0.8`/`v1.0` 기준선 검증 및 핸드북 통합: **Claude**.
- 단계별 벤치마크 오케스트레이션, 바닐라 `Applio v3.6.5` 훅·오버레이 패키징, 검증 및 문서화: **Gemini**.
