# Applio RDNA2 Direct HIP (`v6.2` – `v10` Universal + Flagship 커널 스위트)

[English README](README.md) · [**순정 Applio 설치 가이드 (`INSTALL.md`)**](INSTALL.md) · [`v10` Coset 입력 재사용·전곡 추론 보고서](REPORT_APPLIO_V10.md) · [`v9` 5.91초/ep 학습 보고서](REPORT_APPLIO_V9.md) · [`v7` 수학·Winograd 상세 보고서](V7_MATH_REPORT.md) · [최적화 핸드오프](HANDOFF_FOR_GPT6PRO.md)

**AMD RDNA2 (`gfx1030;gfx1031;gfx1032`, Linux ROCm 10)** 환경에서 **Applio RVC v2 (`32k`/`40k`/`48k` HiFi-GAN, FP16 AMP)** 학습과 가변 길이 전곡 음성 변환을 가속하는 **Direct HIP 커널 213종 (타깃별 fat binary, Wave32, `0 spills / 0 scratch / 0 warnings`) + PyTorch C++ 확장 Shim + Zero-sync FP64-accumulator AdamW + 가변 길이 `F(4,3)` Coset Winograd (`0`-오차 중첩 입력 재사용) + `F(4,5)` MPD Winograd + ResBlock C++ Autograd 융합 + 2-Tier Universal/Flagship 자동 런타임** 패키지입니다.

순정 [IAHispano/Applio](https://github.com/IAHispano/Applio) (`v3.6.5` / `1fd0250`, MIT) 위에 바로 올릴 수 있는 2개 파일 최소 훅 패치(`patches/applio-3.6.5-hooks.patch`, `+16/-1`줄) + 자작 MIT 오버레이(`overlay/`) + 원클릭 설치 스크립트(`scripts/apply-to-vanilla-applio.sh`)를 포함하며, 청음 검증된 `v6.2` 기본값과 `--v7` / `--v9` / `--v10` 명시적 opt-in 프리셋을 함께 제공합니다.

---

## 버전별 상태 요약 (`v6.2` 청음 완료 기본값 vs `v7`–`v10` 실험 opt-in)

| 구성 | Steady 학습 (`voice_model_A`, 31 st/ep) | 100ep Steady 환산 | 대조군 대비 배속 | 273.9초 전체 녹음 실제 변환 (`RMVPE+HuBERT+Synth`) | 빌드·수치·청음 게이트 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| 초기 순정 Linux ROCm 10 (`bs=8`) | `22.1 s/ep` | `37.0 분` | `0.52×` (`v1.0` 대비) | — | 기준선 |
| RDNA2 `v0.8` → `v1.0 (B+native)` | `12.6 → 11.44 s/ep` | `19.1 분` | `1.00×` | — | 통과 |
| **`v6.2` (`run-applio-hip.sh` 기본값)** | **`7.06–7.11 s/ep`** | **`11.85 분`** | **`1.617×`** (`v1.0` 대비) | 순정 FP32 경로 | **통과** (`voice_model_B` 200ep `22.8분`, 사람 청음 합격) |
| **`v7` (`--v7` opt-in)** | **`6.285 s/ep`** | **`10.47 분`** | **`1.820×`** (`v1.0` 대비) | 순정 FP32 경로 | **통과** (38항목 수치, MPD `0.000557`; `<6.0s` 미달·장기 청음 미실시) |
| **`v9` (`--v9` 6초 벽 돌파 학습 프리셋)** | **`5.861 / 5.910 s/ep`** | **`9.77–9.85 분`** | **`1.970×`** (`v1` 대비; `v8` 대비 `1.010×`) | `10.034 s` (FP32 파이프라인) | **통과** (`0-ULP` Wave32 `dW` LDS 스쿌, Coset `F(4,3)`, MPD 폴리페이즈, 75행 CSV) |
| **`v10` (`--v10` 전체 녹음 추론 + 학습 통합)** | **`5.974 / 5.994 s/ep`** | **`9.96–9.99 분`** | **`1.945×`** (`v1` 대비; `v9` 대비 `-0.31%`) | **`5.619 s` (`v9` FP32 대비 `-44.0%`)** | **통과** (`gfx1030/31/32` 213커널 0-spill, SNR `52.37 dB`; `<5.91s`·`<18ms` 도전 목표 미달) |

> **정직한 상태 표기:** `v9`는 `< 6.0 s/ep` 학습 장벽을 돌파(`v1` 대조 `11.546 → 5.861 s/ep` [`1.970×`], `v8` 대조 `5.972 → 5.910 s/ep` [`1.010×`])했고, `v10`은 273.9초 8청크 실제 파일 변환(`RMVPE + HuBERT + Synthesizer + WAV`)을 `10.034 s` (`v9` FP32) → `5.619 s` (`v10` scoped AMP + 128슬롯 캐시 + 청크별 `empty_cache()` 생략, `-44.00%`, FP32 대비 `52.37 dB` SNR)로 단축했으며 `32k/40k/48k × 1.37s/4s/9.63s` `Synthesizer.infer` 9개 조건 모두 가속(`-3.51%~-22.54%`, `40k·4s` 파형 오차 `0` 중첩 입력 재사용 단독 `-2.02%`)했습니다. 단, `v10`은 공격적 도전 목표였던 학습 `< 5.91 s/ep` (`5.994 s/ep` vs `v9` `6.012 s/ep`, 실행 변동 범위 내) 및 `40k·4s` 추론 `< 18 ms` (`21.96 ms`)에는 미달했고, 200에폭 실전 보컬 블라인드 청음은 현재 `v6.2`에서 완료되었으므로 `run-applio-hip.sh`는 `v6.2`를 기본값으로 유지하고 `--v10`, `--v9`, `--v7`을 명시적 opt-in으로 제공합니다.

---

## 실측 성능 (RX 6900 XT `gfx1030`, PyTorch `2.11.0+rocm10.0.0`)

### 1. 정식 학습 ABBA 벤치마크 (`voice_model_A`, 8분 30초, 31 steps/ep, batch 8, FP16 AMP)
순서: `A → B → B → A`, 각 6ep, steady = ep 3..6 (전 구간 non-finite loss `0`, 최종 export 텐서 457개 전원 유한 확인).

| 벤치마크 | 비교 구성 | Steady 중앙값 (`s/ep`) | 100ep Steady 환산 | 배속 / 단축률 | 원자료 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`v6.2` ABBA** | Base `v1.0 (B+native)` → **`Direct HIP v6.2`** | `11.501 → 7.112 s` | `19.17 → 11.85 분` | **`1.617×`** | [`final_v62_abba_summary.json`](results/final_v62_abba_summary.json) |
| **`v7` ABBA** | Base `v1.0 (B+native)` → **`Direct HIP v7`** | `11.436 → 6.285 s` | `19.06 → 10.47 분` | **`1.820×`** (`v6.2` 대비 `-11.02%`) | [`v7_formal_abba_summary.json`](results/v7_formal_abba_summary.json) |
| **`v9` ABBA (vs `v1`)** | `DirectHIP off (v1)` → **`Direct HIP v9`** | `11.546 → 5.861 s` | `19.24 → 9.77 분` | **`1.970×`** | [`REPORT_APPLIO_V9.md`](REPORT_APPLIO_V9.md) |
| **`v9` ABBA (vs `v8`)** | `Direct HIP v8` → **`Direct HIP v9`** | `5.972 → 5.910 s` | `9.95 → 9.85 분` | **`1.010×`** (`-1.02%`) | [`REPORT_APPLIO_V9.md`](REPORT_APPLIO_V9.md) |
| **`v10` ABBA (vs `v1`)** | `DirectHIP off (v1)` → **`Direct HIP v10`** | `11.623 → 5.974 s` | `19.37 → 9.96 분` | **`1.945×`** (`-48.60%`) | [`concise_summary.json`](results/v10/final08/concise_summary.json) |
| **`v10` ABBA (vs `v9`)** | `Direct HIP v9` → **`Direct HIP v10`** | `6.012 → 5.994 s` | `10.02 → 9.99 분` | `-0.31%` (변동 범위 내; `<5.91s` 미달) | [`concise_summary.json`](results/v10/final08/concise_summary.json) |

### 1b. `v10` 가변 길이 추론 & 273.9초 실제 녹음 변환 ([`REPORT_APPLIO_V10.md`](REPORT_APPLIO_V10.md), [`concise_summary.json`](results/v10/final08/concise_summary.json))
- **실제 파일 변환 (`RMVPE + HuBERT + Synthesizer + WAV 입출력`, 무음 분할 가변 청크; 상세 [`REPORT_APPLIO_V10.md`](REPORT_APPLIO_V10.md)):**
  - **273.9초 전체 녹음 (8개 가변 청크, `v9` FP32 대 `v10` scoped AMP):** `10.034 s` → **`5.619 s` (`-44.00%`, 실시간 `48.7×`)**, FP32 대비 **`52.37 dB` SNR**, 정규화 가중치 캐시 `1,080` 적중 / `72` 미스 및 128슬롯 변환 가중치 캐시 **퇴거 `0`회** *(참고: 273.9초는 `v9` FP32 대조이며, 16초/60초 파이프라인 동일 AMP 대조 실험에서는 `v10` 커널 + 청크별 `empty_cache()` 제거만으로 추가 `0.69%~5.79%` 단축 확인).*
  - **60초 짧은 청크 stress (15개 가변 청크):** `2.918 s` (`v9` FP32) → **`1.559 s` (`-46.56%`; 동일 AMP `v9` 대비 `-5.59%`)**.
- **`Synthesizer.infer` 9개 조건 (`32k`/`40k`/`48k` × `1.37s`/`4s`/`9.63s` 전원 가속, 집계 [`concise_summary.json`](results/v10/final08/concise_summary.json)):**
  - `32k·4s`: `22.40 → 19.71 ms` (`-12.04%`) · `40k·4s`: `22.76 → 21.96 ms` (`-3.51%`, `<18 ms` 미달) · `48k·4s`: `31.02 → 27.90 ms` (`-10.04%`, 전체 `-3.51%~-22.54%`).
- **파형 오차 `0` 중첩 Coset 입력 재사용 (`K7: 18→12`, `K11: 24→15`):** `40k·4s` 동일 바이너리 `off/on/on/off` 절제 실험([`shared_input/summary.json`](results/v10/final08/shared_input/summary.json))에서 **`2.018%` (`22.389 → 21.938 ms`)** 독립 단축, 8개 파형 전원 **`NRMSE 0 · max_abs_diff 0`**.

### 2. 실전 200에폭 완주 & 청음 검증 (`v6.2` · `voice_model_B`, 8분 16초, `custom_embedder`, `custom_40k_hfg_pretrain`)
근거: [`results/voice_model_b_200ep_summary.json`](results/voice_model_b_200ep_summary.json).

| 실행 환경 | 배치 / 에폭당 스텝 | 에폭 | 총 학습 시간 | Steady `s/ep` | `loss_avg_50/g/mel` (종료 / 최저) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 과거 Windows ZLUDA (동일 6900 XT) | `bs=4` (`57 steps/ep`) | `200` | `210.21 분` (연속 실측, 공백 0) | `63.32 s` | `18.711` / `18.462` |
| **Linux ROCm 10 + Direct HIP `v6.2`** | **`bs=8` (`29 steps/ep`)** | **`200`** | **`22.81 분`** (체크포인트+인덱스 포함 `23.37 분`) | **`6.806 s`** | **`18.518` / `18.305`** |

- **음질 및 가중치 무결성:** 최종 `.pth` non-finite 텐서 `0`개, 동일 `custom_embedder` + `RMVPE` 추론 A/B 두 곡에서 `logMel_cos = 0.9916`, `0.9778`, 사용자 직접 청음 이상 없음 합격.

---

## 핵심 구성

- **`v6.2` 기본 코어 (`APPLIO_DIRECT_HIP=1`):**
  - 기본 RDNA2 HIP 커널 (`Im2Col`/`Col2Im`/Transpose/`BiasGrad`/Conv1d `dW` `fdot2_f16`/Period Conv2d/Grouped Conv1d/FP64-accumulator zero-sync AdamW), `c10::DeviceGuard` C++ shim, G-step 전용 `_FP16_W_CACHE` 및 `spectral_norm` 가드, `SourceModuleHnNSF` `Linear(1,1)` FP16 수정.
- **`v7`–`v10` 수학·전곡 추론·2-Tier RDNA2 확장 (`--v7` / `--v9` / `--v10`):**
  - **`v7` `F(4,5)` 1D Winograd & C++ Autograd ([`V7_MATH_REPORT.md`](V7_MATH_REPORT.md)):** MPD `1024→1024 K5 S1 P2` 공간 곱 `20 → 8` (`60%` 절감), 검증된 `C32/C64/C128` Implicit GEMM·Multi-`r` `dW`·Weight-norm/Cast 융합.
  - **`v9` 5.86~5.91초/ep 학습 커널 ([`REPORT_APPLIO_V9.md`](REPORT_APPLIO_V9.md)):** `0-ULP` Wave32 `dW` LDS XOR 스쿌(`src/v9_dw_lds.hip`), `F(4,3)` Coset 팽창 Conv1d 분해(`K7`/`K11`, `d∈{1,3,5}`), MPD stride-3 폴리페이즈 GEMM(`src/v9_polyphase.hip`), `ConvTranspose1d` GEMM+col2im, 75행 고정 rocBLAS TunableOp CSV.
  - **`v10` 가변 길이 Coset 입력 재사용, ResBlock Autograd & 2-Tier 런타임 ([`REPORT_APPLIO_V10.md`](REPORT_APPLIO_V10.md)):** 중첩 입력 합집합 $\{0,\dots,3G+2\}$ 1회 gather + 프롤로그 `LeakyReLU(0.1)` + 임의 길이 `T` 꼬리 처리, 비마스크 `ResBlock` 전체 C++ autograd 노드(`conv2` 에필로그 residual add 포함, 학습 arm당 `2,232`회 / `6,696`쌍 무폴백 검증), 80-CU `RX 6900 XT`(128슬롯 캐시 + 75행 CSV) vs 일반 `gfx103x`(96슬롯 Universal + CSV 미적용) 자동 분기 및 다중 청크 변환 중 불필요한 청크별 `empty_cache()` 생략.

---

## 빌드 & 사용법

> **순정 `IAHispano/Applio`에서 처음 설치하시나요?** [`INSTALL.md`](INSTALL.md)를 참고하거나 먼저 `./scripts/apply-to-vanilla-applio.sh /path/to/Applio`를 실행해 주세요.

```bash
# 1. 빌드 (gfx1030;gfx1031;gfx1032 213커널 spill / scratch / warning 0 자동 게이트 포함)
APPLIO_DIR=/path/to/applio-lab ./build.sh

# 2. 연산·계약 검증
APPLIO_DIR=/path/to/applio-lab \
  /path/to/applio-lab/.venv-rocm10/bin/python bench/verify_v62_ops.py

# 3. Applio 실행
APPLIO_DIR=/path/to/applio-lab ./run-applio-hip.sh             # GUI (기본: 청음 완료 v6.2)
APPLIO_DIR=/path/to/applio-lab ./run-applio-hip.sh --v10       # GUI / 전곡 추론 + 학습 통합 (v10)
APPLIO_DIR=/path/to/applio-lab ./run-applio-hip.sh --v9        # GUI (5.911 s/ep 학습 프리셋 v9)
APPLIO_DIR=/path/to/applio-lab ./run-applio-hip.sh --v7        # GUI (6.285 s/ep v7)
APPLIO_DIR=/path/to/applio-lab ./run-applio-hip.sh --v10 --cli train ...
APPLIO_DIRECT_HIP=0 APPLIO_DIR=/path/to/applio-lab ./run-applio-hip.sh  # 훅 끄기
```

## 적용 범위 및 한계
- Fat binary(`gfx1030;gfx1031;gfx1032`, 타깃당 213커널 0-spill)로 빌드되며, 실측은 **RX 6900 XT (`gfx1030`, 80 CU, 16 GiB), PyTorch `2.11.0+rocm10.0.0`, HIP `7.15`, rocBLAS `5.6.0`** 기준입니다. 비-플래그십 RDNA2 카드는 80-CU TunableOp CSV를 강제 재생하지 않고 96슬롯 Universal 모드로 자동 동작합니다.
- 미지원 `RefineGAN`, `spectral_norm`, 마스크가 있는 `ResBlock` 입력은 안전하게 네이티브 경로로 폴백됩니다.

## 기여
- 방향 설정, 로컬 실학습 운용 및 블라인드 보컬 청음 판정: 리포 주인.
- Direct HIP 커널 구현(`v6.2`, `v7` `F(4,5)` Winograd, `v9` Coset `F(4,3)`·`0-ULP` `dW` LDS 스쿌·MPD 폴리페이즈, `v10` 중첩 입력 재사용·ResBlock autograd·2-Tier 런타임): **GPT Pro**.
- 초기 `v0.8`/`v1.0` 기준선 검증, 외부 교차감사 및 핸드북 통합: **Claude**.
- 다단계 스웜·릴레이 오케스트레이션(`v8` 6초 벽 돌파 통합, 전곡 변환 병목 진단), 바닐라 `Applio v3.6.5` 훅·오버레이 패키징, 독립 검증 및 문서화: **Gemini**.
