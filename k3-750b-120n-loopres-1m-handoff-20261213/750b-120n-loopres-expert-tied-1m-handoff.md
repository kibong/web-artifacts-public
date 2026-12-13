# K-EXAONE3 750B LoopRes (`k=2`, Expert-Tied) 1M 컨텍스트 — `kexaone` 120노드 최속 학습 실전 인계서

- **작성일**: 2026-12-13 (KST)
- **대상 클러스터**: `kexaone[001-127]` (물리 127노드 × 8× NVIDIA B200 179.06 GiB HBM3e, 노드당 4× 400G NDR InfiniBand, 베어메탈 Host RAM 2,263.3 GiB)
- **목표 워크로드**: K-EXAONE3 750B LoopRes v1 (`k=2`, Option C 98 가상층, Expert-Tied `loop_weight_sharing="experts_and_ced_kv"`), 시퀀스 길이 **1M (`1,048,576`)**, `CP=8`, `EP=8`, `TP=1`, `MBS=1`, MXFP8 + Muon
- **최종 감사 기준**: Codex 6.3 Astra Ultra 9-Turn 연속 감사(`cowork/turn_01_deep_audit.md` ~ `turn_09_layer2_signoff.md`) + 독립 CPU 검증기(`@r3-verifier`) + 24× B200 실제 1M 35개 Round-3 런 및 Layer-2 24-GPU 검증(`results/stacked_pr/layer2_verification_summary.md`)

> **핵심 요약 (실행 전 반드시 확인)**
> 1. **코드·PR 준비 완료**: Layer 1(1M 연산/통신 최적화) + Layer 2(LoopRes `k=2` Option C 98층 + `#4` Direct Async Skip-P2P + Expert-Tied)가 최신 `hj/sprint4-512k-perf` 위에 저장소당 **단일 통합 Stacked PR** 3건(`exaone-kernels#15`, `Megatron-LM#40`, `Megatron-Bridge#36`, 모두 `author: kibong`)으로 오픈되어 있습니다.
> 2. **무인 120노드 장기 학습은 아직 NO-GO**: 3노드 12-Step에서 확인된 후반부 물리 HBM 증가(`+7.18..+10.78 GiB`), 1M Strict FSEL 불일치(`MEGATRON_MSA_FSEL_REUSE=0` 강제 필요), 그리고 78층→98층 실모델 warmstart 등 **6대 오픈 적격성 게이트(§5.3)**를 오픈데이 첫 35분(+20-Step HBM 플래토 검증)에 통과한 뒤 본 학습을 개시해야 합니다.
> 3. **오픈데이 1순위 검증 대상은 `120n Hard-c4` (`PP=20, DP=6`)**: 이론상 장기 처리량은 `112n` (`PP=16, DP=7`, 보수 `3.161–3.213 EF/s`, 중앙 `3.281–3.336 EF/s`)이 `120n` (보수 `3.117–3.167 EF/s`, 중앙 `3.233–3.287 EF/s`)보다 높지만, 스테이지당 층수가 적어 HBM 수요가 가장 낮은 **`120n Hard-c4`부터 먼저 20-Step 물리 HBM `<175 GiB` 플래토를 검증**한 뒤 `112n Hard-c4` / `RatioGate`로 승격하십시오.

---

## §1. 최종 Stacked PR 및 컨테이너·빌드 스택

### 1.1 통합 Stacked PR 3건 (모두 `--base hj/sprint4-512k-perf`, `author: kibong`)

| 저장소 | PR 번호 / URL | 브랜치 (`head`) | 최종 커밋 SHA | 베이스 (`hj/sprint4-512k-perf`) | 포함 내용 |
|---|---|---|---|---|---|
| `LG-AI-EXAONE-Lab/exaone-kernels` | **PR `#15`** ([링크](https://github.com/LG-AI-EXAONE-Lab/exaone-kernels/pull/15)) | `bong/loopres-1m-opt-on-pr13` | `c969123cb6` | `4d161f8beb` (PR `#13`) | 단일 파일 `flash_msa/flash_msa.py` (`+14/-7`): per-call `select_lse` 게이팅, `ForwardMemo` 시그니처/리플레이 정합성, 23-인자 autograd 가드. *(Layer 2 변경 0줄: NHN `f3f99f3`은 `flash-msa`와 동일 트리)* |
| `LG-AI-EXAONE-Lab/Megatron-LM` | **PR `#40`** ([링크](https://github.com/LG-AI-EXAONE-Lab/Megatron-LM/pull/40)) | `bong/loopres-1m-opt-on-pr38` | `bfcf768c72` | `3717a32e3d` (PR `#38`) | **Layer 1 (`596d29efd`)**: `MSA_SELECT_LSE_KL_ONLY=1` + 첫-iter 기준선/`atexit` 큐 드레인 검사, `#220` opt-in 지연 wgrad(`expect_delay` 2-store fail-fast), opt-in `tools/nccl_tuner/` + `policy_3n_nch6.tsv`.<br>**Layer 2 (`dcccb1f9d`, `1c196eb41`, `06bcada44`, `bfcf768c7`)**: Option C 98L Unrolled PP + `#4` Direct Async Skip-P2P + Gems A/B + 78L DCP + 통합 Expert-Tied(`experts_and_ced_kv`) + Turn-8/9 P0/P1 수정 일체. |
| `LG-AI-EXAONE-Lab/Megatron-Bridge` | **PR `#36`** ([링크](https://github.com/LG-AI-EXAONE-Lab/Megatron-Bridge/pull/36)) | `bong/loopres-1m-opt-on-pr35` | `5db1f8f7d9` | `7fad0994ba` (PR `#35`) | **Layer 2 전용 (`dc286791`, `1c5b6914`, `9b589326`, `233da734`, `5db1f8f7`)**: Option C 98L + 78L 휴대용 체크포인트 warmstart/resume + Expert-Tied + `nccl_warmup` `force_all_reduce`/`dp` 수정 + Turn-8/9 `checkpointing.py` P0 수정 일체. |

### 1.2 컨테이너 · NCCL · 체크아웃 및 빌드 절차

- **검증 컨테이너 (1순위 권장)**: `/data1/exaone/bong/2027_new_arch_exp/_stage/image/exaone_megatron_bridge_26.08.1.sqsh` (PyTorch + Transformer Engine `2.17.1`).
  - *(참고: `26.08.2` TE `2.19.0`도 Track 2에서 `-0.08%`, `|ΔLoss|=0.00004` 드롭인 호환이 확인되었으나, Round 3 및 Layer 2 최종 24-GPU 검증은 모두 `26.08.1` 기준입니다.)*
- **NCCL 번들**: `Megatron-LM` PR `#38`에 포함된 **CTS64 NCCL `2.32.7`** (`tools/nccl_cts64/bundle/with_nccl.sh`, `tools/nccl_cts64/bundle/libnccl.so.2` Git LFS 실바이너리 검증 필수 — 133바이트 LFS 포인터 상태 금지!).
- **Lustre 하드링크 절대 금지**: `/data1`, `/data2`에서는 반드시 `git clone --no-hardlinks`와 일반 복사(`cp -a`, `rsync -a`)만 사용하십시오.

```bash
# 1) 깔끔한 체크아웃 (Lustre 하드링크 금지: --no-hardlinks 필수)
mkdir -p /data1/exaone/bong/run_120n_stack && cd /data1/exaone/bong/run_120n_stack
git clone --no-hardlinks -b bong/loopres-1m-opt-on-pr13 https://github.com/LG-AI-EXAONE-Lab/exaone-kernels.git
git clone --no-hardlinks -b bong/loopres-1m-opt-on-pr38 https://github.com/LG-AI-EXAONE-Lab/Megatron-LM.git
git clone --no-hardlinks -b bong/loopres-1m-opt-on-pr35 https://github.com/LG-AI-EXAONE-Lab/Megatron-Bridge.git

# 2) 커밋 SHA 및 NCCL 2.32.7 CTS64 LFS 바이너리 실물 확인
git -C exaone-kernels rev-parse --short HEAD   # c969123
git -C Megatron-LM rev-parse --short HEAD      # bfcf768c7
git -C Megatron-Bridge rev-parse --short HEAD  # 5db1f8f7
(cd Megatron-LM/tools/nccl_cts64/bundle && git lfs pull && sha256sum --check SHA256SUMS)

# 3) opt-in NCCL v6 외부 튜너 플러그인 빌드 & 단위 테스트 (CPU 전용, ~5초)
make -C Megatron-LM/tools/nccl_tuner clean all check
# 산출물: Megatron-LM/tools/nccl_tuner/build/libnccl-tuner-exaone-train.so (v5/v6 ABI, GLIBC<=2.14)
```

---

## §2. 750B LoopRes (`k=2`, Expert-Tied) 아키텍처 & Step-0 No-Loop 동일 출발

### 2.1 물리 78층 → 가상 98층 Option C Unrolled PP 구조

K-EXAONE3 750B 기본 모델의 **물리 78개 레이어**를 세 구간으로 나눈 뒤, 중앙 Core 20층을 `k=2`회 반복 전개하여 **가상 98개 파이프라인 레이어**로 실행합니다.

| 구간 | 물리 레이어 인덱스 | 가상 레이어 인덱스 (Option C) | 구성 | 역할 |
|---|---|---|---|---|
| **Prelude (전반부)** | `L0 .. L37` (38층) | `V0 .. V37` (38층) | SWA + MSA/CED | `ced_split_layer=38` 기준 입력 특징 추출 |
| **Core Pass 1** | `L38 .. L57` (20층) | `V38 .. V57` (20층) | SWA 15층 + ESA/CED 5층 (4층 × 5블록) | 1차 순회; 5개 블록 잔차(`Δ0..4`) 및 `h_in` 생성 |
| **Core Pass 2** | `L38 .. L57` (동일 물리 20층) | `V58 .. V77` (20층) | Pass 1과 가중치 공유(Option B) | `#4` Direct Async Skip-P2P로 `Δ0..4`, `h_in` 수신 후 경량 `LoopController` 게이트로 주입 |
| **Coda (후반부)** | `L58 .. L77` (20층) | `V78 .. V97` (20층) | SWA + MSA/CED | 최종 표현 및 LM Head |

### 2.2 Option B Expert-Tied (`loop_weight_sharing="experts_and_ced_kv"`) 파라미터·통신 수학

Core 20층 전체를 묶는 `full_tied` 대신, **무거운 가중치(Core의 98.43%)만 공유**하고 **가벼운 제어·어텐션 가중치(전체 750B의 +0.398%)만 Pass별로 분리**합니다.

- **Pass 1 ↔ Pass 2 공유 (Tied, 0% 복제)**:
  - Routed MoE Experts (`193.274B`, Core 파라미터의 **98.43%**)
  - ESA CED KV 프로젝션, K-Norm, MSA Indexer (`0.0986B`) → **1M 추론 KV 캐시 증가 0%**
- **Pass별 분리 (Untied, `decoder.loop_pass_layers.0.{0..19}.*`)**:
  - Router + FP32 `expert_bias`, Shared Expert, LayerNorm, SWA QKVO, ESA Q/O → 추가 파라미터 **`+2.989B` (`+0.398%` of 750B)**
- **시스템 이득**:
  - Pass 1 ↔ Pass 2 Tied-P2P 동기화 볼륨: `2.5375 → 2.2592 GiB/층/GPU` (**`-10.97%`**)
  - Pass 간 FP64 `expert_bias` 동기화 제거(동일 Pass의 DP/EP 복제본끼리만 `0.0` 드리프트 유지)
  - Pass-2 비-Expert 가중치는 `ddp.force_all_reduce` 없이 표준 `overlap_grad_reduce=true` ReduceScatter로 중첩 가능
  - 추가 메모리 비용: Pass-2 Core 스테이지 VRAM `+1.8~2.1 GiB`, Host RAM `+9.0~10.5 GiB/node`

### 2.3 Step-0 No-Loop 동일 출발 (78층 트렁크 체크포인트 Warmstart 규칙)

기존 78층 사전학습 체크포인트(`mid2-1103_361_step` 등)에서 LoopRes `k=2` Expert-Tied 학습을 매끄럽게 시작하려면 다음 4가지가 동시에 성립해야 합니다(PR `#40` + PR `#36`에 내장됨):

1. **Zero-Init Controller**: `LoopController`의 모든 블록 게이트 `gamma=0`, `loopres_gain[0..4]=0`으로 초기화되어 Step-0에서 잔차 주입량이 0입니다.
2. **Untied Pass-2 자동 복제 (`init_untied_loop_passes_from_pass1`)**: 78층 체크포인트에는 `loop_pass_layers`와 `loop_controller` 키가 없으므로, Bridge `_prepare_loop_sharded_load`가 메타데이터를 `pp_group` 전체에서 합의(`all_reduce MIN/MAX`)해 부재 패밀리를 허용 목록에 등록하고(부분 누락은 fail-closed 거부!), 트렁크 로드 직후 Pass-1의 비공유 파라미터와 버퍼를 Pass-2로 1회 정확히 복제합니다.
3. **필수 Warmstart 플래그 (`checkpoint.load_main_params_from_ckpt=false` + `checkpoint.finetune=true`)**:
   - **Turn-9 P0 가드**: 78층 트렁크 warmstart 시 `load_optim=true` 또는 `load_main_params_from_ckpt=true`를 주면 즉시 fail-closed 에러를 발생시킵니다. 반드시 `checkpoint.finetune=true checkpoint.load_main_params_from_ckpt=false`로 시작하십시오.
   - 반대로 LoopRes 체크포인트에서 **재개(resume)**할 때는 `checkpoint.finetune=false`로 전체 옵티마이저/RNG 상태를 복원하며, Turn-8 `P0-3` 수정으로 복원된 FP32 Adam master 가중치가 BF16으로 덮어쓰이지 않도록 보호됩니다.
4. **78층 휴대용 DCP 저장**: 저장 시 가상층(`V58..V77`)을 중복 저장하지 않고 물리 `[0..77]` + `decoder.loop_pass_layers.0.{0..19}.*` (비공유 키만, `mlp.experts`/CED-KV 중복 0건) + `decoder.loop_controller.*`만 저장하므로 체크포인트 크기 증가가 1% 미만입니다.

---

## §3. `kexaone` 127노드 물리 토폴로지 & 112노드 vs 120노드 선택 가이드

### 3.1 처음 보는 독자를 위한 Leaf / Spine 네트워크 구조 설명

실측 `ibnetdiscover` 결과 `kexaone[001-127]`은 **2-Tier 1:1 Non-Blocking NDR Fat-Tree**입니다.
- **Leaf Group (`LG0..LG3`, 32노드 묶음)**: 같은 4개 리프 스위치에 직접 연결된 32노드 블록입니다. 같은 LG 안의 노드끼리는 **1-Hop(리프 스위치 1번)**으로 가장 빠르고 외부 작업의 간섭을 받지 않습니다.
  - `LG0`: `kexaone001..032` (32n) / `LG1`: `kexaone033..064` (32n) / `LG2`: `kexaone065..096` (32n) / `LG3`: `kexaone097..127` (**31n** — 32번 포트는 비-kexaone `gpu128` → 물리 상한 127n이므로 `128n` 불가)
- **Shared Spine (`spine01..16`, 16개 공유 스파인)**: 서로 다른 LG 사이의 통신은 반드시 **3-Hop(Leaf → Spine → Leaf)**을 거치며, 이 16개 스파인은 외부 파티션 130노드(`gpu128..255`)와 공유되어 혼잡(noisy neighbor)에 노출됩니다.
- **클러스터 고유 함정 2건**:
  1. **물리 랙 경계 분할**: 랙 `c25f-b06`(`031-032` LG0 / `033-036` LG1)과 `c25f-d03`(`061-064` LG1 / `065-066` LG2)이 리프 경계에서 쪼개지므로 **절대 랙 이름으로 묶지 말고 `LG = floor((node_idx - 1) / 32)`** 공식을 사용하십시오.
  2. **`kexaone079` OpenSM 설명 예외**: 4×400G 링크는 정상이지만 HCA 이름이 `mlx5_1/2/4/9` 대신 `HCA-2/3/5/10`으로 표기됩니다. `01_preflight_120n_ib_health.sh`와 `auto_rail_pin_2222.sh`는 Linux sysfs를 직접 조회해 오탐 없이 처리합니다.

### 3.2 코드 0줄 수정으로 PP 1-Hop 국소화 (`SLURM_HOSTFILE` 치환)

Megatron 기본 순서(`tp-cp-ep-dp-pp`)는 인접 노드들이 서로 다른 DP 레플리카에 배치되어 PP 1F1B(3.26 GiB/MB)가 매번 3-Hop 스파인을 넘습니다(`112n` Naive: PP 스파인 21회, Skip-P2P 32회, Tied-P2P 47회!).
대신 **`node_rank = pp * DP + dp` 공식으로 `SLURM_HOSTFILE`만 치환**하고 `srun --distribution=arbitrary`로 실행하면 **코드·체크포인트 변경 0줄**로 다음 배치를 달성합니다:

- **`112n` (`PP=16, DP=7`, `SkipStrad_6666`)**: 32노드 LG당 PP=16 파이프라인 2벌씩(`2+2+2+1`) 완벽 적재 → **PP 1F1B 0회, Core PP 0회, Skip-P2P 0회, Tied-P2P 0회 (100% 1-Hop 격리)**, 여유 스페어 15노드(`LG3`).
- **`120n` (`PP=20, DP=6`, `PP20_SkipStrad_6`)**: 20이 32의 약수가 아니므로 **Prefix-Clean `2+4 (k=5, pp04|pp05 절단)`** 배치 적용 → 레플리카 0·1은 LG0/LG1 100% 1-Hop, 레플리카 2–5는 Prelude 5노드만 LG0/LG1에 두고 Core+Coda 15노드를 LG2/LG3에 묶어 **Core PP 0회, Skip-P2P 0회, Tied-P2P 0회**, 전 4개 LG 핫스페어(`[2,2,2,1] = 7n`) 확보.

### 3.3 Turn-7 98L 재보정 성능표 & 물리 HBM 불확실성 기반 선택 기준

Codex 6.3 Astra Ultra Turn-7(`cowork/turn_07_final_signoff.md` §3)에서 98층 생산 공유 맵(26 MSA / 14 FSEL / 12 독립 셀렉터, 1% KL 듀티 기준 셀렉터당 상한 `d = 176.68 ms`)과 **`DP=6/7` 미검증 튜너 가산 0%**(`17.84 GiB/s`)를 적용해 재보정한 결과(`plan_120n/results/sim_120n_1m_final.json`)입니다.

| 구성 (`M=80, 1M`, Expert-Tied) | 보수 계획치 (`k=0`, `0.868/0.853`) | 중앙 민감도 (`k=12/PP`, `0.834/0.819`) | 모델 Reserved VRAM | 물리 HBM 불확실성 범위* | 오픈데이 권장 순서 |
|---|---:|---:|---:|---:|---|
| **`120n` PP=20 Hard-c4** (`PP20_SkipStrad_6`) | `253.40 s` · `3,247 TF/G` · **`3.117 EF/s`** | `244.32 s` · `3,368 TF/G` · **`3.233 EF/s`** | **151.3 GiB** | `158.5–162.1` (최대 `182.5`) | **★ 1순위 적격성 검증** (최저 HBM) |
| `120n` PP=20 RatioGate | `249.40 s` · `3,299 TF/G` · `3.167 EF/s` | `240.31 s` · `3,424 TF/G` · `3.287 EF/s` | 157.3 GiB | `164.5–168.1` (최대 `188.5`) | `120n Hard-c4` 통과 후 검토 |
| **`112n` PP=16 Hard-c4** (`SkipStrad_6666`) | `291.49 s` · `3,528 TF/G` · **`3.161 EF/s`** | `280.90 s` · `3,661 TF/G` · **`3.281 EF/s`** | 159.5 GiB | `166.7–170.3` (최대 `190.7`) | **★ 2순위 승격 (장기 본학습 1순위 후보)** |
| `112n` PP=16 RatioGate | `286.82 s` · `3,586 TF/G` · `3.213 EF/s` | `276.23 s` · `3,723 TF/G` · `3.336 EF/s` | 165.5 GiB | `172.7–176.3` (최대 `196.7`) | 물리 HBM `<175 GiB` 실측 확인 후에만 승격 |

*\*전제 조건 및 물리 HBM 불확실성 경고:*
1. ***FSEL 재사용 전제 주의 (Turn-10)***: *위 보수(`k=0`) 및 중앙(`k=12/PP`) 처리량 수치는 98층 중 **FSEL 재사용이 활성화된 12개 독립 셀렉터**를 전제로 합니다. 현재 오픈 적격성 검증 중에는 1M Strict FSEL 불일치 해결 전까지 **`MEGATRON_MSA_FSEL_REUSE=0`**을 강제하므로 최대 **26개 셀렉터**가 실행될 수 있으며, FSEL 비활성 상태의 실측 처리량은 오픈데이에서 재보정이 필요합니다.*
2. ***물리 HBM 불확실성***: *Phase-2 12-Step에서 allocator reserved 대비 물리 NVSMI 오프셋(`~20.34–20.46 GiB`) 및 iter 6→12 후반부 증가(`+7.18..+10.78 GiB`, live allocation은 고정)가 관측되어 기존 "보장 여유량" 주장은 공식 철회했습니다. 따라서 20-Step 이상(예상 ~84.5분)에서 물리 HBM `<175 GiB` 및 최종 구간 증가 `<=2 GiB` 플래토를 실측 확인해야 합니다.*

---

## §4. 최속 프로덕션 런칭 레시피 (복사-붙여넣기용) & 금지 설정

### 4.1 검증된 환경변수 스택 (Layer 1 PR `#15`/`#40` + Layer 2 PR `#40`/`#36`)

```bash
# ===== (A) 1M 연산 · LoopRes · 메모리 안전 핀 (전 노드 공통) =====
export LOOP_DIRECT_SKIP_P2P=1                # #4 Direct Async Skip-P2P (Core wire 10.12H -> 2.12H; 1M PP=3 OOM 해소)
export LOOP_SKIP_CED_P2P=0
export LOOP_SKIP_P2P_WINDOW=1                # Gem A: d=1 pre-P2P enqueue
export MEGATRON_CKPT_OFFLOAD_SHARED_PREFETCH=1  # Gem B: _SharedOffloaded prefetch
export LOOP_P2P_CHUNK_MIB=512
export LOOP_CONTROLLER_LR=6e-3
export LOOP_PP_STAGE_PROFILE=1
export PERF_OPT_BUCKET_MB=0                  # state_buckets <-> NHN slab 소유권 통합 전 0 고정!

# Round 3 확정 승자 & 안전 가드레일
export MSA_SELECT_LSE_KL_ONLY=1              # 비-KL 스텝(127/128) 평문 셀렉터 전환 (-10~13%, 셀렉터 -54.3%, 0 GiB VRAM)
export MSA_SELECT_THREADS=128
export MSA_FLASH_TASKS_PER_CHUNK=256         # FA4 764 -> 514 ms (-32.8%)
export MSA_MERGE_DESTINATION_MAJOR=1
export MSA_MERGE_DIRECT=1
export MSA_SELECT_QSPLIT=1
export HJ_OWN_PLAN=1
export MSA_VARLEN_BATCH_META=1
export HJ_QKNORM_FUSED=1 HJ_QKNORM_ROPE_FUSED=1 HJ_RMSNORM_FAST=1
export MEGATRON_MSA_CP_ROWCOPY=1
export MSA_FWD_MEMO=meta                     # 절대 full 금지 (+81~97 GiB OOM!)
export MSA_FWD_MEMO_MAX_GIB=0
export MSA_BWD_TASK_INTERLEAVE=0             # KL 정합성 보호
export MEGATRON_MSA_FSEL_REUSE=0             # ★ Turn-9 필수: 1M Strict FSEL Call-2 rank 9 불일치 해결 전까지 0 고정!
export EXAONE_L1_220_ENABLE=1                # opt-in Hard-c4 메모리/호환성 기능 (GPU backward parity 통과 후 본학습 활성)
export CUDA_DEVICE_MAX_CONNECTIONS=8         # =1 금지 (+5.27% 퇴행!)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# ===== (B) 통신 · InfiniBand (랭크별 실행: LOCAL_RANK 설정 후 source auto_rail_pin_2222.sh) =====
# NCCL 2.32.7 CTS64 로더: Megatron-LM/tools/nccl_cts64/bundle/with_nccl.sh 경유 실행
unset NCCL_NET NCCL_ALGO NCCL_PROTO || true
export MELLANOX_VISIBLE_DEVICES=all
export NCCL_SOCKET_IFNAME=bond0 GLOO_SOCKET_IFNAME=bond0
export NCCL_NET_PLUGIN=none NCCL_ENV_PLUGIN=none NCCL_PROFILER_PLUGIN=none
export NCCL_NVLS_ENABLE=0                    # 1M CP=8 NVLink5 보호 (=1 금지!)
export NCCL_NET_GDR_LEVEL=SYS                # 반드시 strict_2222 핀닝과 쌍으로 사용 (극심 PCIe 시 PIX 폴백)
export NCCL_IB_AR_THRESHOLD=1048576          # 1 MiB: 3-Hop 이중 스파인 PP 패널티 제거 (+13.5% PP3)
export NCCL_BUFFSIZE=2097152                 # 2 MiB: GPU당 -124 MiB VRAM 절감 + CP8 RS +3.6%
export NCCL_P2P_NET_CHUNKSIZE=1048576
export NCCL_IB_QPS_PER_CONNECTION=2 NCCL_IB_SPLIT_DATA_ON_QPS=1
export EXAONE_RAIL_PIN_MODE=strict_2222 EXAONE_RAIL_PIN=strict_2222
source /data1/exaone/bong/scratch/k3_750b_120n_1m_3n_opt/ib_3n/tuner/auto_rail_pin_2222.sh
# Opt-in NCCL v6 튜너: 오픈데이 Phase-2 (02_phase3_dp6_dp7_ib_sweep.sh)에서 DP=6/7 우승 시에만 활성화!
# (비튜닝 대조군 우승 시 NCCL_TUNER_PLUGIN=none 유지)
```

### 4.2 핵심 Hydra / YAML 오버라이드 (`120n Hard-c4` 1순위 적격성 기준 — Bash Argv 배열)

```bash
# 120n (PP=20, DP=6, GBS=480, M=80) 기준;
# 112n 승격 시 PP=16, DP=7, GBS=560 및
# LAYOUT='Et*6|t*7|t*7|t*7|t*7|t*7|t*5|t*7|t*5|t*6|t*6|t*6|t*6|t*7|t*5|t*4L' 로 교체
LAYOUT='Et*5|t*6|t*6|t*6|t*6|t*6|t*6|t*5|t*4|t*4|t*4|t*4|t*5|t*5|t*4|t*4|t*5|t*5|t*5|t*3L'
HYDRA_ARGS=(
  "logger.log_interval=1"
  "model.pipeline_model_parallel_size=20"
  "model.pipeline_model_parallel_layout=${LAYOUT}"
  "ddp.num_distributed_optimizer_instances=6"
  "train.global_batch_size=480"
  "dataset.global_batch_size=480"
  "model.loop_weight_sharing=experts_and_ced_kv"
  "ddp.overlap_grad_reduce=true"
  "ddp.check_for_nan_in_grad=true"
  "ddp.bucket_size=536870912"
  "model.moe_shared_expert_overlap=true"
  "model.moe_expert_chunks=4"
  "model.moe_expert_chunk_tokens=262144"
  "model.moe_expert_chunk_threshold=null"
  "model.moe_expert_chunk_avg_tokens=null"
  "model.moe_expert_chunk_recompute=true"
  "model.overlap_dispatch_backward_with_experts_wgrad=true"
  "ddp.delay_wgrad_compute=true"
  # DP>=6 전용 (-134 GiB Host RAM); DP=1 테스트에서는 반드시 true 유지!
  "optimizer.optimizer_state_cpu_offload=false"
  "optimizer.muon_use_syrk=true"
  "optimizer.muon_ns_batch_bytes=0"
  # 78L 트렁크 warmstart 첫 실행 전용 (LoopRes 체크포인트 재개 시에는 finetune=false, load_optim=true)
  "checkpoint.load=null"
  "checkpoint.finetune=true"
  "checkpoint.load_optim=false"
  "checkpoint.load_main_params_from_ckpt=false"
)
# 실행 시 "${HYDRA_ARGS[@]}" 형태로 그대로 전달 (레이아웃 파이프 '|' 쉘 해석 방지)
```

### 4.3 절대 금지 설정 (Anti-Patterns)

| 금지 설정 | 발생 장애 / 손실 | 올바른 대안 |
|---|---|---|
| `MSA_FWD_MEMO=full` (또는 양수 `MSA_FWD_MEMO_MAX_GIB`) | 1M에서 GPU당 `+81~97 GiB` 즉각 OOM | **`MSA_FWD_MEMO=meta`**, `MSA_FWD_MEMO_MAX_GIB=0` |
| `MEGATRON_MSA_FSEL_REUSE=1` (현 시점) | 1M Strict FSEL Call 2 `rank 9` (`L7<-L4`) 64-tok 블록 불일치 미해결 | 해결 전까지 **`MEGATRON_MSA_FSEL_REUSE=0`** 고정 |
| `CUDA_DEVICE_MAX_CONNECTIONS=1` | `+5.27%` 스텝 퇴행 | **`CUDA_DEVICE_MAX_CONNECTIONS=8`** |
| `NCCL_NVLS_ENABLE=1` | 1M `CP=8` NVLink5 대역폭 붕괴 | **`NCCL_NVLS_ENABLE=0`** |
| `MSA_FLASH_TASKS_PER_CHUNK=0` 또는 `1024` | FA4 커널 764 ms 유지 (최적 `256` 대비 +250 ms 손실) | **`MSA_FLASH_TASKS_PER_CHUNK=256`** |
| `NCCL_NET_GDR_LEVEL=SYS` 단독 (2222 핀닝 누락) | 기본 3-1-3-1 HCA 편중으로 1개 레일 병목 | 반드시 **`auto_rail_pin_2222.sh` (`strict_2222`)**와 함께 적용 |
| `nccl_communicator_config_path`로 `dp/ep_dp max_ctas=4` 고정 | Track 2 Round 2 실측 `+1.09%` 퇴행 | `max_ctas` 강제 제한 금지 |
| `policy_3n_nch6.tsv`를 `DP=6/7`에 그대로 맹신 | `(3,3)` 규칙만 있어 `(6,6)`/`(7,7)`은 미매칭(0% 효과) | 오픈데이 `02_phase3_dp6_dp7_ib_sweep.sh` 실측 후 적용 |
| 78L warmstart에 `load_main_params_from_ckpt=true` / `finetune=false` | Turn-9 P0 가드 에러 또는 불완전 옵티마이저 상태 | **`checkpoint.finetune=true checkpoint.load_main_params_from_ckpt=false`** |
| `optimizer_state_cpu_offload=false`를 `DP=1`에서 사용 | 1노드/3노드 `PP=3 DP=1`에서 옵티마이저 HBM OOM | `DP>=6`에서만 `false`, **`DP=1`은 `true` 유지** |
| Lustre(`/data1`, `/data2`) 하드링크 생성 (`cp -al`, 일반 `git clone`) | 스토리지 메타데이터 손상 위험 (전역 금지 규칙) | **`git clone --no-hardlinks`**, `cp -a`, `rsync -a` |

---

## §5. 오픈데이 35분 예비 스크리닝 스위트 (`01..04`) 및 6대 오픈 적격성 게이트

> **시간 예산 구분**: 아래 4단계(~35분)는 **3-Step 예비 스크리닝** 기준입니다. 본 학습 승인 전 필수인 **20-Step `120n Hard-c4` 물리 HBM 플래토 검증**은 모델 기준 약 **84.5분**(`253.4 s × 20`)이 추가로 소요됩니다.

### 5.1 4단계 오픈데이 실행 순서 (`plan_120n/tests_120n/`, Turn-7/10 모든 fail-open 결함 수정 완료)

```bash
set -euo pipefail
TDIR=/data1/exaone/bong/scratch/k3_750b_120n_1m_3n_opt/plan_120n/tests_120n
STACK=/data1/exaone/bong/run_120n_stack
ODIR="/data1/exaone/bong/scratch/k3_750b_120n_1m_3n_opt/plan_120n/results/open_day_j${SLURM_JOB_ID:-local}_$(date '+%Y%m%d_%H%M%S')"

# 1단계 (2분): 전 노드 IB/GPU 헬스체크 + 불량 노드 격리 + 최적 112n/120n SLURM_HOSTFILE 생성
bash "${TDIR}/01_preflight_120n_ib_health.sh" --out-dir "${ODIR}/01_preflight"

# 2단계 (10분, 6~8노드 4개 LG 균등 할당): DP=6 & DP=7 Phase-3 Multi-Leaf IB 스윕 (CTS64 2.32.7 + 비튜닝 대조군 2종 포함!)
#   * 실패 시 stale JSON 폐기, AG+AR+RS 모두 검증, 비튜닝 우승 시 NCCL_TUNER_PLUGIN=none 자동 출력
bash "${TDIR}/02_phase3_dp6_dp7_ib_sweep.sh" --dp 6 --mlm-tree "${STACK}/Megatron-LM" --out-dir "${ODIR}/02_phase3_dp6"
bash "${TDIR}/02_phase3_dp6_dp7_ib_sweep.sh" --dp 7 --mlm-tree "${STACK}/Megatron-LM" --out-dir "${ODIR}/02_phase3_dp7"

# 3단계 (6.5분): 전 노드 병렬 HybridEP JIT 프리웜 (핀닝된 PR #40/#15 트리 마운트, 26.08.1 API, fallback 거부)
bash "${TDIR}/03_hybrid_ep_prewarm_120n.sh" \
  --mlm-tree "${STACK}/Megatron-LM" \
  --fmsa-tree "${STACK}/exaone-kernels" \
  --out-dir "${ODIR}/03_prewarm"

# 4단계 (15분): 120n Hard-c4 선행 3-Step 라이브 텔레메트리 게이트 (CTS64 2.32.7, run_smoke_120n_with_hooks.py, 노드별 GPUs 0-7 HBM CSV)
bash "${TDIR}/04_smoke_3step_bakeoff_112n_vs_120n.sh" \
  --arm 120n --smoke-m 80 --weight-sharing experts_and_ced_kv \
  --moe-mode hard_c4_patch220 --opt-offload false --ddp-bucket-size 536870912 \
  --nccl-env "${ODIR}/02_phase3_dp6/nccl_env_120n.sh" \
  --hostfile "${ODIR}/01_preflight/auto_120n_pp20_dp6_tp_cp_ep_dp_pp.hostfile" \
  --mlm-tree "${STACK}/Megatron-LM" \
  --bridge-tree "${STACK}/Megatron-Bridge" \
  --fmsa-tree "${STACK}/exaone-kernels" \
  --config-file /path/to/k3_750b_loopres_k2_1m_20n_pp20_skipstrad_6.yaml \
  --hf-path /path/to/hf_meta_750b_vlm \
  --pretrained-checkpoint /path/to/mid2-1103_361_step \
  --data-path /path/to/k3_sprint3_sft_1m \
  --out-dir "${ODIR}/04_smoke_120n_hardc4"
```

### 5.2 자동 Step 1–3 Fail-Closed 게이트 (`check_step1_3_telemetry.py`)

| 항목 | 자동 통과 기준 (누락·0값·NaN 모두 즉시 FAIL) |
|---|---|
| 노드 로그 & 물리 HBM CSV 완전성 | 로그 파일 `>= NNODES`개, 노드별 `gpumem_node*.csv` `>= NNODES`개, **물리 HBM `< 175.0 GiB`** |
| 스텝 1, 2, 3 완주 & 수치 건전성 | 3개 스텝 모두 존재, `elapsed_ms > 0` 유한, `0 < lm_loss < 20` 유한, **`grad_norm > 0` 유한**, 0 NaN / 0 skipped |
| 가중치 드리프트 & 게인 학습 | `init_tied_weight_drift == 0.0`, `final_tied_weight_drift == 0.0`, **`same_pass_expert_bias_drift == 0.0` (필수 로깅)**, **`loopres_gain[0..4]_grad` 정확히 `{0,1,2,3,4}` 5개 블록 모두 `> 0`** |
| 통신 & 오프로드 & 메모리 | `sum(skip_p2p_wait_ms) < 10 ms`, `ckpt_offload_hit_rate >= 99.9%`, Reserved VRAM `< 170 GiB` (dec GB→GiB 보정 포함), Host RAM `< 2,050 GiB` |

### 5.3 본 학습 전 반드시 통과해야 할 6대 오픈 적격성 게이트 (+ 20-Step HBM 플래토 & L6 재검증)

1. **실제 `78L → 98L` Warmstart + Step-0 No-Loop 동등성 + `>=4`-Step 재개 FP32 Master Parity**: 78층 체크포인트에서 Step-0 출력/손실이 No-Loop 기준선과 일치함을 확인하고, Iter 2 저장 → Iter 3 & **Iter 4(재개 후 첫 옵티마이저 스텝 이후)** 연속 실행 동등성으로 FP32 Adam master 정밀도를 검증합니다.
2. **전체 랭크 Gathered-State Tied-Weight Drift 검증**: `pp3_ckpt_save`에서 1회 관측된 Step-1 AG 전 `init_tied_weight_drift=0.037109375` 현상의 원인(초기 FP8/grad 버퍼 상태 여부)을 확정하고, 파라미터 all-gather 이후 모든 랭크에서 `0.0`임을 확인합니다.
3. **1M Strict FSEL (`rank 9`, `L7<-L4`, Call 2 `idx_neq=8190`) 원인 규명**: 해결 전까지 **`MEGATRON_MSA_FSEL_REUSE=0`**을 유지합니다.
4. **실제 `PP >= 4`에서 `pp_input_offload` (`pp_offload_hits > 0`) + `#4` Direct Skip-P2P 동시 검증**: Turn-9 `schedules.py` 1F1B 순서 수정(`on_after_forward()` 후 `after_forward_1f1b()`)의 GPU 라이브 동작을 확인합니다.
5. **Hard-c4 `#220` GPU Backward Parity 검증**: `EXAONE_L1_220_ENABLE=1` + `overlap_dispatch_backward_with_experts_wgrad=true` 환경에서 `K-1` 즉시 + 1 지연 wgrad, FC2→FC1 드레인, 빈 expert `main_grad` 동등성을 GPU에서 확정합니다.
6. **`120n Hard-c4` `>=20`-Step 물리 HBM 플래토 검증 (가장 중요, 예상 ~84.5분!)**: 물리 HBM `<175 GiB`, 최종 측정 구간 증가 `<=2 GiB`, **`expandable_segments` allocator OOM 재시도 0회**, Host RAM 여유 `>=15%`, 모든 오프로드 큐 `leftover=0`, KL 경계(예: iter 101 또는 단축 `model.msa_kl_interval=...` 검증 런) 1회 이상 통과를 확인한 뒤 `112n Hard-c4` / `RatioGate` 승격을 결정합니다.
- *(선택 보너스 실험)*: 여유 시간이 확보되면 보존된 `stacked_pr_bench/repos/kern_layer1@5985b16`의 **`L6` (`R3_SEL_PIPE+MAX`)**을 `L2 → L6 → L6 → L2`로 재검증(조건: 블록 인덱스 차이 0, 평균/중앙값 `>=1%` 및 forward 중앙값 `>=120 ms` 단축).

---

## §6. Layer 1 + Layer 2 24-GPU 실측 근거표 & 정직한 한계 (Caveats)

### 6.1 Layer 1 — 12-Step (10 Timed Iters) Phase-2 Finals (`kexaone001/003/091`, 1M, `NCCL 2.32.7 CTS64`)

*(커밋 출처 공시: Phase-2 Layer-1 12-Step Finals는 `cc93cdaac/5985b16`에서 제외 플래그 0으로 측정되었고, 아래 §6.2 Layer-2 24-GPU 검증은 `MLM@06bcada44` + `Bridge@9b589326`(4-Step) 또는 `Bridge@233da734`(save/reload/DP3/FSEL)에서 측정되었습니다. 최종 재베이스·Turn-9 수정 커밋 `c969123`/`bfcf768c7`/`5db1f8f7`은 CPU 오라클·pytest·코드 리뷰로 검증 완료되었으며, 최종 HEAD 기반 GPU 스모크는 머지 전 추적합니다.)*

| 게이트 | 구성 (`1M, 001-091-003`) | Mean / Med (ms) | CV% | Fwd / Bwd (ms) | Alloc (dec GB / true GiB) | 물리 NVSMI Peak (i6→i12 Δ) | 판정 및 유의사항 |
|---|---|---:|---:|---:|---|---:|---|
| `D-A` | DP=3 7L Base (`#38/#35/#13`) | 10,710.0 / 10,739.3 | 2.31 | 4,973 / 5,532 | `138.99 / 129.44` | `170.12 GiB` (`+7.36`) | CONDITIONAL PASS (12/12 유한) |
| **`D-B`** | **DP=3 7L Layer-1 Champ** | **9,639.2 / 9,644.0** | 4.67 | **3,883 / 5,764** | `138.99 / 129.44` | `170.00 GiB` (`+7.18`) | **-10.00% mean / -10.20% med**, 10/10 빠름, CV>3% |
| `P-A` | PP=3 18L 3-Hop Base | 31,349.0 / 31,289.4 | 3.17 | 12,089 / 12,373 | `123.17 / 114.71` | `157.60 GiB` (`+8.17`) | CONDITIONAL PASS (FSEL `72/72/72`) |
| **`P-B`** | **PP=3 18L 3-Hop Layer-1** | **27,719.7 / 27,214.9** | 3.88 | **8,120 / 12,332** | `123.13 / 114.67` | `160.46 GiB` (`+10.78`) | **-11.58% mean / -13.02% med** (`-3,970 ms` fwd), iter-12 GN `+3.57%` |
| `D-PROF` | DP=3 Trace (`ProfilerStep#3`) | 10,071.6 (iter 3) | — | Sel **1,133.5** / FA4 **513.6** | `139.72 / 130.12` | `162.06 GiB` | **PASS**: `MSASelectBlocks` **2,482→1,133 ms (-54.34%)** |
| `S2a` | VPP=3 `M=6/G=3` 스트레스 | 2/2 완료 (`GN 21.61`) | — | — | `137.20 / 127.78` | `165.11 GiB` / Host `1,292G` | **PASS** (`ckpt_offload` 94.4% hit) |
| `S2b` | VPP=3 `M=20/G=10` 극한 | **0/3 완료** (감시 중지) | — | — | — | `178.34 GiB` / Host **`2,072.9G`** | **FAIL** (OOM 재시도 22+120회, S2 여유 8.41%; 부분 복구 `18/18,27/27,19/19`, `mismatch=0,leftover=0`) |

- **정직한 귀인**:
  - `MSA_SELECT_LSE_KL_ONLY=1`: 유일한 단독 확정 `>=1%` 속도 승자(bit-exact `torch.equal`, 0 GiB VRAM).
  - `#220` (`EXAONE_L1_220_ENABLE=1`): Hard-c4 메모리/호환성 기능(`-9.85` dec GB = **`-9.17 GiB`** true binary alloc vs RatioGate; 단독 속도 이득 미주장).
  - `tools/nccl_tuner/`: 3노드 opt-in 도구(`algo_skipped=1`, `chunk_old==chunk_new==1M`, **`DP=6/7` 미검증 가산 0%**).
  - `sal64` INT32 오버플로: 1M `grad norm: nan` 원인 규명 및 PR `#38`/`#13`에 이미 INT64 수정 포함 확인.

### 6.2 Layer 2 — 24-GPU 1M LoopRes (`k=2`, Option C + `#4` Skip-P2P + Expert-Tied) 실측표

| 테스트 | 구성 (`24× B200`, `1M`, `NCCL 2.32.7`) | 상태 | Iter 2/3/4 (s) | Iter 4 TF/G | Peak HBM (True GiB) | 핵심 지표 & 정직한 유의사항 |
|---|---|---|---:|---:|---:|---|
| `pp3_opt_v2` | `PP=3`, `10L→15L`, `gbs=6`, **Skip-P2P=1, L1=1** | **0 fatal OOM, 0 NaN** | `61.55 / 43.79 / 37.45` | `5,695.2` | `178.34 GiB` | `11` recoverable retries on node1; `tied_drift 0.0/0.0`; `skip_p2p_wait 0.38–0.56 ms`; `ddp_force_ar/rs=50/24`; `ckpt_offload 100%` |
| `pp3_opt_g4` | `PP=3`, `10L→15L`, `gbs=4`, **Skip-P2P=1, L1=1** | **0 fatal OOM, 0 NaN** | `52.26 / 31.77 / 26.72` | `5,321.5` | `178.31 GiB` | `4` recoverable retries on node1; 5-블록 Step-1 grads `[0.0230..0.0075]`; `skip_p2p_wait 0.25–0.32 ms` |
| `pp3_noskip_g4` / `pp3_base_*` | `Skip-P2P=0` (`L1=1` / `L1=0`) | **Fatal Stage-1 OOM** | — | — | `178.20 / 178.35 / 178.32 GiB` | `#4` Direct Skip-P2P + L1이 1M `10L→15L` fatal OOM을 해소함을 실증 |
| `pp3_ckpt_save` → `reload` | Iter-2 623GB DCP 저장 → Iter-3 재개 (`gbs=4`) | **CONDITIONAL PASS** | — | — | — | 물리 `[0..9]`만 저장, `mlp.experts`/CED-KV 중복 `0`; Iter-3 **`|Δloss|=4.5e-4`** (`11.95972 vs 11.95927`), `GN 16.559 vs 16.580`, reload drift `0.0/0.0`. *(공시: `save` 실행 시 Step-1 AG 전 1회성 `init_tied_drift=0.037109375` → Step 2 `0.0`; Iter-3은 첫 재개 옵티마이저 스텝 이전)* |
| `dp3_et_opt` | `DP=3`, `PP=1`, `7L`, `offload=false`, `512M` bucket | **PASS (0 NaN, 0 OOM)** | `22.72 / 17.16 / 14.74` | **`10,639.4`** | `177.25 GiB` | `shared_identity_ok=True` (260 params), `ddp_force_ar/rs=0/15`, `final_untied_diff=6.25e-4` *(주의: `#220` 지연 wgrad `false`, 미실행)* |
| `pp3_fsel_verify` | Cross-Stage FSEL (`L7<-L4`, `L12<-L9`) | 128K **PASS** / 1M **FAIL** | — | — | — | 128K `128/128` 0-mismatch; **1M Strict Call 2 `rank 9` 64-tok 불일치 → `MEGATRON_MSA_FSEL_REUSE=0` 유지** |

- **CPU 회귀 게이트 (100% PASS)**: MLM pytest **476/476** (+ Turn-9 재실행 136 passed/0 failed), Bridge pytest **85 passed / 0 failed** (+ Turn-9 재실행 61 passed/0 failed), Turn-8 + Turn-9 회귀 오라클 **9/9 PASS**, `tools/nccl_tuner` `make check` PASS, `tests_120n/` 전 스크립트 `bash -n` + `--self-test` + `--dry-run` PASS, Lustre 하드링크 `0`건.

---

## §7. 장애 대응 (Troubleshooting) & 용어 · Run-ID 부록

### 7.1 빠른 장애 대응표

| 증상 | 주요 원인 | 즉시 조치 |
|---|---|---|
| `ncclCuMemAlloc` OOM (Step 1 이후 `track_moe_metrics` 등) | 지연 생성된 `dp` 또는 `force_all_reduce` 버킷의 미예열 NCCL 통신자 | `Megatron-Bridge` PR `#36` (`233da734`+) 포함 확인(`nccl_warmup.py`에 `dp` + `ar_bulk` 예열 내장). |
| Step-1 초반 `KeyError: distrib_optim_sharding_type` 또는 누락 키 무시 | 구버전 `checkpointing.py` (Turn-9 P0 수정 이전) | `Megatron-Bridge` PR `#36` HEAD (`5db1f8f7`+) 사용 확인. |
| 78L warmstart에서 `load_main_params_from_ckpt` 거부 에러 | `finetune=false` 또는 `load_main_params_from_ckpt=true` 지정 | 78L 트렁크 시작 시 `checkpoint.finetune=true checkpoint.load_main_params_from_ckpt=false` 명시. |
| `libnccl.so.2: file too short` / `ELF header` 오류 | `tools/nccl_cts64/bundle/libnccl.so.2`가 133B Git LFS 포인터 상태 | `(cd Megatron-LM/tools/nccl_cts64/bundle && git lfs pull && sha256sum --check SHA256SUMS)` 실행. |
| `ForwardMemo` pending/misses 에러 (`MSA_SELECT_LSE_KL_ONLY=1`) | 비정상 중단 또는 KL/비-KL 경계 큐 누수 | `MSA_FWD_MEMO=meta` 확인, `MEGATRON_MSA_FSEL_REUSE=0` 확인, 큐 리셋 없이 해당 스텝 로그 분석. |
| 3-Hop PP 대역폭 급락 또는 특정 노드(`kexaone079`) 핀닝 오류 | `NCCL_IB_AR_THRESHOLD=8192` 기본값 또는 `node_desc` 파싱 오류 | `NCCL_IB_AR_THRESHOLD=1048576` + sysfs 기반 `auto_rail_pin_2222.sh` 적용. |
| 1개 노드 실패 시 나머지 노드가 NCCL에서 무한 행(hang) | 분산 런처 fail-fast watchdog 미적용 | `launch_layer2_3n.sh`의 3초 fail-fast watchdog 패턴 및 `srun --kill-on-bad-exit=1` 사용. |

### 7.2 처음 보는 독자를 위한 용어 · Run-ID 매핑 부록

| 용어 / Run-ID | 설명 |
|---|---|
| **Option C (Unrolled 98L PP)** | 물리 78층(Prelude 38 + Core 20 + Coda 20) 중 Core 20층을 `k=2`회 펼쳐 98개 가상층으로 표준 1F1B 파이프라인 병렬(PP)에서 실행하는 방식. |
| **Option B (`experts_and_ced_kv`)** | Core의 98.43%인 Routed MoE Experts와 1M 추론 KV 불변을 보장하는 ESA CED KV/Indexer만 공유하고, Router/SharedMLP/Norm/SWA QKVO/ESA Q·O는 Pass별 분리하는 Expert-Tied 구조. |
| **`#4` Direct Async Skip-P2P** | LoopRes 잔차(`Δ0..4`, `h_in`)를 1F1B 메인 파이프 대신 전용 비동기 P2P 통신자(`src < dst` DAG, 256B Flat Coalescing)로 직송해 Core 와이어를 `10.12H → 2.12H`로 줄이고 CUDA 13 데드락을 제거. |
| **FSEL (`msa_fsel`)** | 인접 MSA 레이어 간 블록 선택 인덱스를 재사용하는 최적화. 128K 검증은 통과했으나 1M Strict 검증에서 Call 2 `rank 9` 불일치가 남아 현재 `MEGATRON_MSA_FSEL_REUSE=0`으로 비활성화. |
| **Decimal GB vs Binary GiB** | Megatron-Bridge 로그는 allocator 메모리를 십진 GB(`bytes / 1e9`, iter 2까지만 출력)로 표기하고 `nvidia-smi` CSV는 이진 GiB(`MiB / 1024`)입니다(예: `138.99 dec GB = 129.44 GiB`, `9.85 dec GB = 9.17 GiB`). |
| **`D-A` / `D-B` / `D-PROF`** | Round 3 24-GPU 1M DP=3 7L 12-Step 베이스라인(`D-A`), Layer-1 챔피언(`D-B`), 및 `ProfilerStep#3` CUDA 커널 트레이스(`D-PROF`). |
| **`P-A` / `P-B`** | Round 3 24-GPU 1M PP=3 18L 3-Hop 스파인 12-Step 베이스라인(`P-A`) 및 Layer-1 챔피언(`P-B`). |
| **`S2a` / `S2b`** | Round 3 VPP=3 깊은 파이프라인 메모리 스트레스 테스트(`S2a`: `M=6/G=3` PASS, `S2b`: `M=20/G=10` FAIL). |
| **`pp3_opt_v2` / `pp3_opt_g4` / `dp3_et_opt`** | Layer 2 24-GPU 1M 실측 런: Option C `10L→15L` `PP=3` (`gbs=6`, `gbs=4`) 및 `PP=1 DP=3` Expert-Tied(`7L`) 검증 런. |
| **`sal64`** | 1M 컨텍스트에서 `sal_w`의 부호 있는 INT32(`2^31`) 오버플로로 `grad norm: nan`이 발생하던 버그의 INT64 수정(라이브 PR `#38`/`#13`에 기반영 확인). |
