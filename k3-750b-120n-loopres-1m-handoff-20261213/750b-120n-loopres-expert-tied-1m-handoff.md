# K-EXAONE3 750B LoopRes (`k=2`, Expert-Tied) 1M 컨텍스트 — `120n B200 클러스터` 120노드 최속 학습 실전 인계서

- **작성일**: 2026-12-14 (KST) *(야간 12시간 하드닝 마라톤 최종 반영)*
- **대상 클러스터**: `127-Node B200 Cluster` (물리 127노드 × 8× NVIDIA B200 179.06 GiB HBM3e, 노드당 4× 400G NDR InfiniBand, 베어메탈 Host RAM 2,263.3 GiB)
- **목표 워크로드**: K-EXAONE3 750B LoopRes v1 (`k=2`, Option C 98 가상층, Expert-Tied `loop_weight_sharing="experts_and_ced_kv"`), 시퀀스 길이 **1M (`1,048,576`)**, `CP=8`, `EP=8`, `TP=1`, `MBS=1`, MXFP8 + Muon
- **최종 감사 기준**: Codex 6.3 Astra Ultra 26-Turn 연속 감사(`cowork/turn_01_deep_audit.md` ~ `turn_26_final_handoff_web_signoff.md`) + 독립 CPU/PR 검증기(`@overnight-verifier`) + 24× B200 실제 1M Round-3 + 야간 12시간 하드닝 마라톤 실측

> **핵심 요약 (실행 전 반드시 확인)**
> 1. **코드·PR 최종 푸시 완료 (`author: kibong`)**: Layer 1(1M 연산/통신 최적화 + `L6` `R3_SEL_PIPE+MAX` opt-in 커널 승격) + Layer 2(LoopRes `k=2` Option C 98층 + `#4` Direct Async Skip-P2P TCP 논스 하드닝 + Expert-Tied + Bridge 종료 시 MXFP8 실체화)가 최신 `hj/sprint4-512k-perf` 위에 단일 통합 Stacked PR 3건(`exaone-kernels#15@ca7a1fb7ff`, `Megatron-LM#40@1401957e3e`, `Megatron-Bridge#36@bdbf4f709b`)으로 검증·반영되었습니다.
> 2. **클러스터 필수 안전 핀 — 컨테이너 `/etc/environment`의 `NCCL_NET_PLUGIN=spcx` 및 미설정/상속 `NCCL_IB_HCA` 차단**: 검증 컨테이너(`26.08.1.sqsh`)는 기본적으로 Spectrum-X Ethernet 플러그인(`libnccl-net-spcx.so` v1.4-0)을 강제 로드해, 3노드 InfiniBand에서 `NCCL_NET_SHARED_BUFFERS=1` 조합 시 **14/14 런(`78/84` 라운드)** 조용한 128 KiB 데이터 오염을 유발했습니다(96B CTS 디스크립터 `cts64.patch` 우회 가설). 모든 런처는 **5-Pin Fail-Closed NCCL 가드(`NCCL_NET_PLUGIN=none`, `NCCL_NET=IB`, `NCCL_IB_DISABLE=0`, `NCCL_NET_SHARED_BUFFERS=0`, 상속 마스크 초기화 후 400G NDR 컴퓨트 전용 `NCCL_IB_HCA` 검증)**를 무조건 적용해야 합니다(`R18` `SHARED=1` `6/6` 클린 `14.47s`, `R19` `SHARED=0` `18/18` 클린 `0 /Shared` `14.34–14.63s`).
> 3. **6대 적격성 게이트 현황 & 무인 120노드 본학습 전 필수 조건**: 야간 하드닝으로 **Gate 2(Tied/MXFP8/688-tensor DCP)**, **Gate 3(1M Strict FSEL `192/192` 0-mismatch)**, **Gate 4(`PP=6` `pp_input_offload` 24/24 + Skip-P2P 0.82ms)**를 실증 **PASS**했고 **Gate 1(축소폭 `78L→98L` warmstart+resume)** 및 **Gate 5(`#220` 6-step parity + 20-step `T5b_final`)**를 **Conditional PASS**했습니다. 최종 클린 HEAD 20-Step 스윕(`T5a_final` PP3, `T5b_final` DP3, `T8a` 20-step PP3)은 모두 **`skip_optimizer_step_grad_norm_threshold=1,000` (원래 250에서 상향, 원래 250 기준 미검증 공시!)** 조건에서 `20/20` 유한 스텝(`0` skip/NaN/OOM, `0.0` drift, `0 SPCX`, `0 /Shared`) 및 3노드 Q3→Q4 HBM 안정화(`T5a_final` `~+0.00 GiB`, `T5b_final` n1 `+0.082 GiB`, `T8a` n2 `+0.88 GiB`)를 실증했고, `T3.4 vs T3.2`로 `L6`의 HBM 증가 없음(`0.000/-0.020/-0.559 GiB`, 반면 `T3.3 vs T3.4` `FSEL_REUSE=1` `+5.742/+0.059/+6.875 GiB`)을 확인했습니다. 단, 3노드 고밀도 피크(`178.35 GiB`, 비치명 재시도 `97/6/130`) 및 원래 `250` 그라드 가드 미검증으로 **Gate 6 (`120n Hard-c4` 실물리 HBM `<175 GiB` & 0 retries)** 확인 전까지 무인 본학습은 **NO-GO**이며, **`R3_SEL_PIPE=1 R3_SEL_MAX=1` ON + `MEGATRON_MSA_FSEL_REUSE=0`** 고정으로 `120n Hard-c4`부터 선행 검증하십시오.

---

## §1. 최종 Stacked PR 및 컨테이너·빌드 스택

### 1.1 통합 Stacked PR 3건 (모두 `--base hj/sprint4-512k-perf`, `author: kibong`)

| 저장소 | PR 번호 / URL | 브랜치 (`head`) | 최종 커밋 SHA | 베이스 (`hj/sprint4-512k-perf`) | 포함 내용 |
|---|---|---|---|---|---|
| `LG-AI-EXAONE-Lab/exaone-kernels` | **PR `#15`** ([링크](https://github.com/LG-AI-EXAONE-Lab/exaone-kernels/pull/15)) | `bong/loopres-1m-opt-on-pr13` | `ca7a1fb7ff` | `4d161f8beb` (PR `#13`) | `flash_msa/flash_msa.py` (`c969123cb6`: per-call `select_lse` 게이팅, `ForwardMemo` 리플레이, 23-인자 autograd 가드) + **`ca7a1fb7ff` (`flash_msa/msa_select_cutedsl.py`, `+93/-26`, 기본 `0/0`)**: opt-in `L6` (`R3_SEL_PIPE=1 R3_SEL_MAX=1`) CuTeDSL 파이프라인·최대값 최적화 + `softmax_scale > 0` 유한 가드 및 `seq_len_k % BLOCK_SIZE == 0` 가드 (**최종 `ca7a1fb7ff` B200 66/66 bit-exact**; 24-GPU ABBA는 `A=c969123cb6` vs `B=5985b163da`에서 **-5.85% mean / -4.70% med**). |
| `LG-AI-EXAONE-Lab/Megatron-LM` | **PR `#40`** ([링크](https://github.com/LG-AI-EXAONE-Lab/Megatron-LM/pull/40)) | `bong/loopres-1m-opt-on-pr38` | `1401957e3e` | `3717a32e3d` (PR `#38`) | **Layer 1 + Layer 2 통합** (`bfcf768c72`까지 Option C 98L + `#4` Direct Skip-P2P + Gems A/B + 78L DCP + Expert-Tied + Turn-8/9 수정) + **`1401957e3e` (야간 하드닝)**: `loop_skip_p2p.py` TCP 제어 소켓 32B 랜덤 논스·단일 데드라인·4B 리스너 백로그 강화, `loop.py` `check_loop_tied_weight_drift(..., reduce_world=True, details=)` WORLD 축소 + 2-rank PG 데드락 제거 + 전역 MXFP8 비영/유한 커버리지 집계 (`34/34` CPU/Gloo 테스트 PASS). |
| `LG-AI-EXAONE-Lab/Megatron-Bridge` | **PR `#36`** ([링크](https://github.com/LG-AI-EXAONE-Lab/Megatron-Bridge/pull/36)) | `bong/loopres-1m-opt-on-pr35` | `bdbf4f709b` | `7fad0994ba` (PR `#35`) | **Layer 2 전용** (`5db1f8f7d9`까지 Option C 98L + 78L 휴대용 DCP warmstart/resume + Expert-Tied + `nccl_warmup` + Turn-8/9 `checkpointing.py` P0 수정) + **`bdbf4f709b` (야간 하드닝)**: `train.py` 학습 종료 시 정지(quiescent) MXFP8 가중치 실체화(`start_param_sync(force_sync=True)` + `finish_param_sync()`)로 `reuse_grad_buf_for_mxfp8_param_ag=true` 종료 후 빈 버퍼 오탐 제거 (`14/14` pytest PASS). |

### 1.2 컨테이너 · NCCL · 체크아웃 및 빌드 절차

- **검증 컨테이너 (1순위 권장)**: `${CONTAINER_IMAGE_DIR:?}/exaone_megatron_bridge_26.08.1.sqsh` (PyTorch + Transformer Engine `2.17.1`).
  - *(참고: `26.08.2` TE `2.19.0`도 Track 2에서 `-0.08%`, `abs(ΔLoss)=0.00004` 드롭인 호환이 확인되었으나, Round 3 및 Layer 2 최종 24-GPU 검증은 모두 `26.08.1` 기준입니다.)*
- **NCCL 번들**: `Megatron-LM` PR `#38`에 포함된 **CTS64 NCCL `2.32.7`** (`tools/nccl_cts64/bundle/with_nccl.sh`, `tools/nccl_cts64/bundle/libnccl.so.2` Git LFS 실바이너리 검증 필수 — 133바이트 LFS 포인터 상태 금지!).
- **Lustre 하드링크 절대 금지**: 공유 Lustre 스토리지에서는 반드시 `git clone --no-hardlinks`와 일반 복사(`cp -a`, `rsync -a`)만 사용하십시오.

```bash
# 1) 깔끔한 체크아웃 (Lustre 하드링크 금지: --no-hardlinks 필수)
mkdir -p "${STACK_ROOT:?}/run_120n_stack" && cd "${STACK_ROOT:?}/run_120n_stack"
git clone --no-hardlinks -b bong/loopres-1m-opt-on-pr13 https://github.com/LG-AI-EXAONE-Lab/exaone-kernels.git
git clone --no-hardlinks -b bong/loopres-1m-opt-on-pr38 https://github.com/LG-AI-EXAONE-Lab/Megatron-LM.git
git clone --no-hardlinks -b bong/loopres-1m-opt-on-pr35 https://github.com/LG-AI-EXAONE-Lab/Megatron-Bridge.git

# 2) 커밋 SHA 및 NCCL 2.32.7 CTS64 LFS 바이너리 실물 확인
git -C exaone-kernels rev-parse --short HEAD   # ca7a1fb7ff
git -C Megatron-LM rev-parse --short HEAD      # 1401957e3e
git -C Megatron-Bridge rev-parse --short HEAD  # bdbf4f709b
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

## §3. `120n B200 클러스터` 127노드 물리 토폴로지 & 112노드 vs 120노드 선택 가이드

### 3.1 처음 보는 독자를 위한 Leaf / Spine 네트워크 구조 설명

실측 `ibnetdiscover` 결과 `127-Node B200 Cluster`은 **2-Tier 1:1 Non-Blocking NDR Fat-Tree**입니다.
- **Leaf Group (`LG0..LG3`, 32노드 묶음)**: 같은 4개 리프 스위치에 직접 연결된 32노드 블록입니다. 같은 LG 안의 노드끼리는 **1-Hop(리프 스위치 1번)**으로 가장 빠르고 외부 작업의 간섭을 받지 않습니다.
  - `LG0`: `node001..032` (32n) / `LG1`: `node033..064` (32n) / `LG2`: `node065..096` (32n) / `LG3`: `node097..127` (**31n** — 32번 포트는 외부 파티션 노드 → 물리 상한 127n이므로 `128n` 불가)
- **Shared Spine (16개 공유 스파인)**: 서로 다른 LG 사이의 통신은 반드시 **3-Hop(Leaf → Spine → Leaf)**을 거치며, 이 16개 스파인은 외부 파티션 130노드(외부 파티션 노드 풀)와 공유되어 혼잡(noisy neighbor)에 노출됩니다.
- **클러스터 고유 함정 2건**:
  1. **물리 랙 경계 분할**: 일부 물리 랙(랙 경계 분할 노드)이 리프 경계에서 쪼개지므로 **절대 랙 이름으로 묶지 말고 `LG = floor((node_idx - 1) / 32)`** 공식을 사용하십시오.
  2. **`특정 노드(OpenSM 명명 예외)` OpenSM 설명 예외**: 4×400G 링크는 정상이지만 HCA 이름이 `mlx5_1/2/4/9` 대신 `HCA-2/3/5/10`으로 표기됩니다. `01_preflight_120n_ib_health.sh`와 `auto_rail_pin_2222.sh`는 Linux sysfs를 직접 조회해 오탐 없이 처리합니다.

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
1. ***FSEL 재사용 전제 주의 (Turn-10/26 + `T3.4` 분리 실측)***: *위 보수(`k=0`) 및 중앙(`k=12/PP`) 처리량 수치는 98층 중 **FSEL 재사용이 활성화된 12개 독립 셀렉터**를 전제로 합니다. 야간 하드닝(`T3.1`)에서 1M Strict FSEL은 `192/192` 0-mismatch로 **정합성 PASS**했고, `T3.4 vs T3.2` 실측 HBM 차이는 **`0.000 / -0.020 / -0.559 GiB`**(관측 증가 없음), 반면 `T3.3 vs T3.4` (`FSEL_REUSE=1` 추가) 차이는 **`+5.742 / +0.059 / +6.875 GiB`**로 측정되었습니다. 따라서 오픈데이 초기 적격성 검증에서는 **`R3_SEL_PIPE=1 R3_SEL_MAX=1`을 상시 ON**하고 **`MEGATRON_MSA_FSEL_REUSE=0`**을 유지한 뒤, 실측 HBM 여유 `>=8 GiB` 확인 시에만 `FSEL_REUSE=1`을 opt-in 활성화하십시오.*
2. ***물리 HBM 불확실성 & `NCCL_NET_SHARED_BUFFERS=0` 비용***: *Phase-2 12-Step에서 allocator reserved 대비 물리 NVSMI 오프셋(`~20.34–20.46 GiB`) 및 iter 6→12 후반부 증가(`+7.18..+10.78 GiB`)가 관측되어 기존 "보장 여유량" 주장은 철회했습니다. 또한 아래 §4.1의 `NCCL_NET_SHARED_BUFFERS=0` 방어 핀은 `NCCL_BUFFSIZE=2 MiB` 기준 GPU당 `+245.5–373.5 MiB` (`112n PP=16`) / `+269–413 MiB` (`120n PP=20`)의 추가 HBM을 사용하므로, 20-Step 이상(예상 ~84.5분)에서 물리 HBM `<175 GiB` 및 최종 구간 증가 `<=2 GiB` 플래토를 실측 확인해야 합니다.*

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

# Round 3 확정 승자 + 야간 L6 승격 & 안전 가드레일
export MSA_SELECT_LSE_KL_ONLY=1              # 비-KL 스텝(127/128) 평문 셀렉터 전환 (-10~13%, 셀렉터 -54.3%, 0 GiB VRAM)
export MSA_SELECT_THREADS=128
export R3_SEL_PIPE=1 R3_SEL_MAX=1            # ★ 야간 L6 승격(exaone-kernels#15@ca7a1fb7ff): 최종 HEAD 66/66 parity, ABBA -5.85%/-4.70% (c969123 vs 5985b16), T3.4 vs T3.2 0.000/-0.020/-0.559 GiB!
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
export MEGATRON_MSA_FSEL_REUSE=0             # ★ Turn-26 필수: T3.1 192/192 정합 PASS했으나 T3.3 vs T3.4 +5.742/+0.059/+6.875 GiB → 초기 적격성 0 고정(>=8G 여유 시 opt-in)!
export EXAONE_L1_220_ENABLE=1                # opt-in Hard-c4 메모리/호환성 기능 (6-step GPU backward parity Conditional PASS)
export CUDA_DEVICE_MAX_CONNECTIONS=8         # =1 금지 (+5.27% 퇴행!)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCH_NCCL_AVOID_RECORD_STREAMS=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_NCCL_HIGH_PRIORITY=1

# ===== (B) 통신 · InfiniBand — ★ 5-Pin Fail-Closed 네이티브 IB 강제 (컨테이너 /etc/environment spcx 및 상속 HCA 차단!) =====
# NCCL 2.32.7 CTS64 로더: Megatron-LM/tools/nccl_cts64/bundle/with_nccl.sh 경유 실행
# 주의: 26.08.1.sqsh /etc/environment가 NCCL_NET_PLUGIN=spcx를 기본 주입하므로 절대 ${NCCL_NET_PLUGIN:-none} 사용 금지!
unset NCCL_NET NCCL_ALGO NCCL_PROTO NCCL_IB_HCA EXAONE_ORIG_NCCL_IB_HCA || true
export MELLANOX_VISIBLE_DEVICES=all
export NCCL_SOCKET_IFNAME=bond0 GLOO_SOCKET_IFNAME=bond0
export NCCL_NET_PLUGIN=none                  # ★ Pin 1: libnccl-net-spcx.so 강제 차단 (무조건 덮어쓰기!)
export NCCL_NET=IB                           # ★ Pin 2: 네이티브 InfiniBand 강제 (via NET/IB/)
export NCCL_IB_DISABLE=0                     # ★ Pin 3: IB 비활성 폴백 차단
export NCCL_NET_SHARED_BUFFERS=0             # ★ Pin 4: 방어적 비공유 버퍼 (112n/120n 모델 +245.5–413 MiB/GPU; R19 18/18 클린 14.34–14.63s)
export NCCL_ENV_PLUGIN=none NCCL_PROFILER_PLUGIN=none
export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET  # Turn-25/26 P0: 전 노드 8개 GPU 긍정 via NET/IB/ 증명 & /Shared·SPCX·Socket 즉시 차단
export NCCL_NVLS_ENABLE=0                    # 1M CP=8 NVLink5 보호 (=1 금지!)
export NCCL_NET_GDR_LEVEL=SYS                # 반드시 strict_2222 핀닝과 쌍으로 사용 (극심 PCIe 시 PIX 폴백)
export NCCL_IB_AR_THRESHOLD=1048576          # 1 MiB: 3-Hop 이중 스파인 PP 패널티 제거 (+13.5% PP3)
export NCCL_BUFFSIZE=2097152                 # 2 MiB: GPU당 -124 MiB VRAM 절감 + CP8 RS +3.6%
export NCCL_P2P_NET_CHUNKSIZE=1048576
export NCCL_IB_QPS_PER_CONNECTION=2 NCCL_IB_SPLIT_DATA_ON_QPS=1
export EXAONE_COMPUTE_IB_HCAS="mlx5_1,mlx5_2,mlx5_4,mlx5_9"
export EXAONE_RAIL_PIN_MODE=strict_2222 EXAONE_RAIL_PIN=strict_2222
source "${OPT_SUITE_DIR:?}/ib_3n/tuner/auto_rail_pin_2222.sh"
# ★ Pin 5: 상속 마스크 초기화 + 컴퓨트 전용 HCA 검증 (미설정/혼용 시 3개 이종 IB 서브넷으로 무한 행!)
[[ "${NCCL_IB_HCA:-}" =~ ^mlx5_(1|2|4|9)(,mlx5_(1|2|4|9))*$ ]] || { echo "FATAL: unsafe NCCL_IB_HCA=${NCCL_IB_HCA:-unset}" >&2; exit 2; }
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
  "model.pipeline_model_parallel_layout=\"${LAYOUT}\""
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
| `${NCCL_NET_PLUGIN:-none}` 또는 `NCCL_NET_PLUGIN=spcx` 방치 | 컨테이너 `/etc/environment`가 `libnccl-net-spcx.so`(Spectrum-X 96B CTS가 `cts64.patch` 우회 가설)를 강제 로드 → InfiniBand에서 **`14/14` 런 (`78/84` 라운드) 조용한 128 KiB 교차 채널 데이터 오염** (tied drift `0.0371`, 1M FSEL `rank 9` 오염의 유력 원인) | **무조건** `export NCCL_NET_PLUGIN=none NCCL_NET=IB NCCL_IB_DISABLE=0 NCCL_NET_SHARED_BUFFERS=0` + 사후 5-Pin 가드 |
| `NCCL_IB_HCA` 미설정 또는 비컴퓨트 HCA 상속 | NCCL이 서로 다른 3개 IB 서브넷(400G NDR 컴퓨트, 200G 스토리지, 100G HDR 격리 서브넷)의 10개 HCA를 열어 inter-node P2P 무한 행(hang) 발생 | 상속 마스크 `unset` 후 `EXAONE_COMPUTE_IB_HCAS=mlx5_1,mlx5_2,mlx5_4,mlx5_9` + `auto_rail_pin_2222.sh` + 정규식 검증 |
| `MSA_FWD_MEMO=full` (또는 양수 `MSA_FWD_MEMO_MAX_GIB`) | 1M에서 GPU당 `+81~97 GiB` 즉각 OOM | **`MSA_FWD_MEMO=meta`**, `MSA_FWD_MEMO_MAX_GIB=0` |
| `MEGATRON_MSA_FSEL_REUSE=1` (초기 112n/120n 적격성) | 1M 정합성(`T3.1` `192/192`)은 통과했으나 `T3.3 vs T3.4`에서 **`+5.742 / +0.059 / +6.875 GiB`** HBM 증가 (`L6`은 `0.000/-0.020/-0.559 GiB`) | 초기 112n/120n 적격성 중 **`MEGATRON_MSA_FSEL_REUSE=0`** 고정 (`>=8 GiB` HBM 여유 실측 후에만 opt-in `=1`) |
| `CUDA_DEVICE_MAX_CONNECTIONS=1` | `+5.27%` 스텝 퇴행 | **`CUDA_DEVICE_MAX_CONNECTIONS=8`** |
| `NCCL_NVLS_ENABLE=1` | 1M `CP=8` NVLink5 대역폭 붕괴 | **`NCCL_NVLS_ENABLE=0`** |
| `MSA_FLASH_TASKS_PER_CHUNK=0` 또는 `1024` | FA4 커널 764 ms 유지 (최적 `256` 대비 +250 ms 손실) | **`MSA_FLASH_TASKS_PER_CHUNK=256`** |
| `NCCL_NET_GDR_LEVEL=SYS` 단독 (2222 핀닝 누락) | 기본 3-1-3-1 HCA 편중으로 1개 레일 병목 | 반드시 **`auto_rail_pin_2222.sh` (`strict_2222`)**와 함께 적용 |
| `nccl_communicator_config_path`로 `dp/ep_dp max_ctas=4` 고정 | Track 2 Round 2 실측 `+1.09%` 퇴행 | `max_ctas` 강제 제한 금지 |
| `policy_3n_nch6.tsv`를 `DP=6/7`에 그대로 맹신 | `(3,3)` 규칙만 있어 `(6,6)`/`(7,7)`은 미매칭(0% 효과) | 오픈데이 `02_phase3_dp6_dp7_ib_sweep.sh` 실측 후 적용 |
| 78L warmstart에 `load_main_params_from_ckpt=true` / `finetune=false` | Turn-9 P0 가드 에러 또는 불완전 옵티마이저 상태 | **`checkpoint.finetune=true checkpoint.load_main_params_from_ckpt=false`** |
| `optimizer_state_cpu_offload=false`를 `DP=1`에서 사용 | 1노드/3노드 `PP=3 DP=1`에서 옵티마이저 HBM OOM | `DP>=6`에서만 `false`, **`DP=1`은 `true` 유지** |
| 공유 Lustre 스토리지 하드링크 생성 (`cp -al`, 일반 `git clone`) | 스토리지 메타데이터 손상 위험 (전역 금지 규칙) | **`git clone --no-hardlinks`**, `cp -a`, `rsync -a` |

---

## §5. 오픈데이 35분 예비 스크리닝 스위트 (`01..04`) 및 6대 오픈 적격성 게이트

> **시간 예산 구분**: 아래 4단계(~35분)는 **3-Step 예비 스크리닝** 기준입니다. 본 학습 승인 전 필수인 **20-Step `120n Hard-c4` 물리 HBM 플래토 검증**은 모델 기준 약 **84.5분**(`253.4 s × 20`)이 추가로 소요됩니다.

### 5.1 4단계 오픈데이 실행 순서 (`plan_120n/tests_120n/`, Turn-7/10 모든 fail-open 결함 수정 완료)

```bash
set -euo pipefail
TDIR="${OPT_SUITE_DIR:?}/plan_120n/tests_120n"
STACK="${STACK_ROOT:?}/run_120n_stack"
ODIR="${OPT_SUITE_DIR:?}/plan_120n/results/open_day_j${SLURM_JOB_ID:-local}_$(date '+%Y%m%d_%H%M%S')"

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
| 통신 & 오프로드 & 메모리 | **`native_ib_transport_verified` (다중 노드 전 참여 노드의 8개 GPU `{0..7}` 모두 긍정 `via NET/IB/` 존재 + `SPCX`/`/Shared`/`NET/Socket` 0건)**, 전 3개 스텝 skipped/NaN 카운터 `0` + `LOOP_PP_STAGE_PROFILE` 3-스텝 완비(`sum(skip_p2p_wait_ms) < 10 ms`, `ckpt_offload_hit_rate >= 99.9%`), Step 3까지 GPU·Host CSV 샘플링 커버리지, Reserved VRAM `< 170 GiB`, Host RAM `< 2,050 GiB`, `init/final mxfp8 zero=0, nonfinite=0, total>0` |

### 5.3 6대 오픈 적격성 게이트 최종 현황 (야간 12시간 하드닝 + Codex Turn-26 기준)

| 게이트 | 항목 | 야간 검증 판정 | 실측 근거 & 정직한 유보 조건 (Caveats) |
|---|---|---|---|
| **Gate 1** | `78L → 98L` Warmstart + Step-0 Parity + Iter 3/4/5 Resume FP32 Master Parity | **Conditional PASS** | 축소폭(`H=2048, E=16, 128K, PP=6`) 실증: Step-0 `Δ=0.0`, Iter-2 DCP 재개 후 Iter 3/4/5 loss 차 `0 / 4e-5 / 0`, Iter-5 GN `32.752 → 32.790`. *(유보: 풀 750B 1M 78L 체크포인트 warmstart는 오픈데이 `04_smoke`에서 최종 확인)* |
| **Gate 2** | Tied-Weight 무결성 + Bridge 종료 MXFP8 + 688-텐서 DCP 연속성 | **PASS** | `test4_gate2_suite_20261214_050528` **5/5 런 `gate2_pass=true, errors=[]`**: init/final WORLD tied drift `0.0`, MXFP8 `0/0/5216`(tied)·`0/0/7304`(all), 정규화 DCP 연속성 **688/688**(`-0.0→+0.0` MXFP8 정규화), untied 정확 일치 `3.0517578125e-5`. 과거 `0.037109375` 1회성 드리프트는 `libnccl-net-spcx.so` 오염을 네이티브 IB 5-Pin 가드로 차단하여 해소. |
| **Gate 3** | 1M Strict FSEL (`MEGATRON_MSA_FSEL_VERIFY=1 STRICT=1`) | **PASS** *(초기 `FSEL_REUSE=0` 유지)* | `T3.1`: `LOOP_DIRECT_SKIP_P2P=1` + `L6 1/1` + 네이티브 IB에서 **`192/192` strict bit-exact (`0` idx/lse 불일치)**! `T3.4 vs T3.2` HBM 차이는 `0.000 / -0.020 / -0.559 GiB`(증가 없음), `T3.3 vs T3.4` (`FSEL_REUSE=1`) 차이는 `+5.742 / +0.059 / +6.875 GiB` → 초기 적격성 중 `MEGATRON_MSA_FSEL_REUSE=0` 유지(`>=8 GiB` 여유 확인 시 opt-in). |
| **Gate 4** | `PP >= 4` `pp_input_offload` + `#4` Direct Skip-P2P 동시 동작 | **PASS (at tested scale)** | `PP=6` 128K 실증: `pp_offload_hits=24/24 (miss=0)`, `ckpt_offload_hits=456/456`, `skip_p2p_wait max=0.82 ms`. Turn-9 `schedules.py` 1F1B 순서 수정 라이브 검증 완료. |
| **Gate 5** | Hard-c4 `#220` GPU Backward Parity (`EXAONE_L1_220_ENABLE=1`) | **Conditional PASS** | 24-GPU 1M 양쪽 암 각 6 유한 스텝 완료(Iter 1–2 출력 loss/GN 정확 일치, Iter 3–6 최대 차 `0.00155 / 0.075`) + `T5b_final` 20-step 1M DP=3 `L6 1/1 + #220 ON` 완주(`10,046.6 TF/G`, `0` NaN/skip/OOM, `0.0` drift). *(유보: 풀 120n 20-step 검증 포함)* |
| **Gate 6** | **`>=20`-Step 물리 HBM `<175 GiB` & 0 retries 플래토** | **3n Plateau 실증 / 120n `<175 GiB` OPEN** | 최종 클린 HEAD 20-step 스윕 3건(`T5a_final`, `T5b_final`, `T8a_20step`)은 **`skip_optimizer_step_grad_norm_threshold=1,000` (원래 250에서 상향 공시! `T5a` i17–19 GN `259.7/274.7/279.4`, `T8a` i17–19 GN `257.6/288.8/259.0` → 원래 250 기준 미검증)** 하에서 모두 `20/20` 유한(`0` skip/NaN/OOM, `0.0` drift, `0 SPCX`, `0 /Shared`) 및 3노드 Q3→Q4 안정화(`T5a_final` `~+0.00 GiB`, `T5b_final` n1 `+0.082 GiB`, `T8a` n2 `+0.88 GiB`) 실증. 단 3노드 고밀도 피크 `178.35 GiB`(`97/6/130` 비치명 재시도)로 **오픈데이 `120n Hard-c4` `>=20`-Step 물리 HBM `<175 GiB` & 0 retries** 확인 전까지 무인 본학습 **NO-GO**! |
| **보너스 (`L6`)** | `R3_SEL_PIPE=1 R3_SEL_MAX=1` (`exaone-kernels#15@ca7a1fb7ff`) | **PROMOTED (opt-in, HBM 증가 미관측)** | 최종 HEAD `ca7a1fb7ff` B200 커널 **66/66 bit-exact**, 24-GPU 4×10-step ABBA(`A=c969123cb6` vs `B=5985b163da`) **-5.85% mean / -4.70% med (`~-400 ms` fwd)**, `T3.1` 192/192 FSEL PASS, `T3.4 vs T3.2` HBM `0.000/-0.020/-0.559 GiB`. |

---

## §6. Layer 1 + Layer 2 24-GPU 실측 근거표 & 정직한 한계 (Caveats)

### 6.1 Layer 1 — 12-Step (10 Timed Iters) Phase-2 Finals (`3-node multi-leaf testbed`, 1M, `NCCL 2.32.7 CTS64`)

*(커밋 출처 공시: Phase-2 Layer-1 12-Step Finals는 `cc93cdaac/5985b16`에서 측정되었고, 야간 12시간 하드닝 최종 PR HEAD(`exaone-kernels#15@ca7a1fb7ff`, `Megatron-LM#40@1401957e3e`, `Megatron-Bridge#36@bdbf4f709b`)는 B200 66/66 커널 정합성(`l6_parity_pr15_ca7a1fb.log`), 24-GPU 1M Gate-2 Suite 5/5(`test4_gate2_suite_20261214_050528`), 24-GPU 1M Strict FSEL 192/192(`test3_gate3_fsel_20261214_055637`), 네이티브 IB 봉쇄 `R18/R19` 24/24 라운드 및 CPU/Gloo 회귀 테스트로 실증 검증되었습니다.)*

| 게이트 | 구성 (`1M, 3-node multi-leaf`) | Mean / Med (ms) | CV% | Fwd / Bwd (ms) | Alloc (dec GB / true GiB) | 물리 NVSMI Peak (i6→i12 Δ) | 판정 및 유의사항 |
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

| 테스트 | 구성 (`24× B200`, `1M`, `NCCL 2.32.7`) | 상태 | 스텝 시간 (Iter 2/3/4 또는 Steady) | TF/G (Iter 4 또는 Steady) | Peak HBM (True GiB) | 핵심 지표 & 정직한 유의사항 |
|---|---|---|---:|---:|---:|---|
| `pp3_opt_v2` | `PP=3`, `10L→15L`, `gbs=6`, **Skip-P2P=1, L1=1** | **0 fatal OOM, 0 NaN** | `61.55 / 43.79 / 37.45` | `5,695.2` | `178.34 GiB` | `11` recoverable retries on node1; `tied_drift 0.0/0.0`; `skip_p2p_wait 0.38–0.56 ms`; `ddp_force_ar/rs=50/24`; `ckpt_offload 100%` |
| `pp3_opt_g4` | `PP=3`, `10L→15L`, `gbs=4`, **Skip-P2P=1, L1=1** | **0 fatal OOM, 0 NaN** | `52.26 / 31.77 / 26.72` | `5,321.5` | `178.31 GiB` | `4` recoverable retries on node1; 5-블록 Step-1 grads `[0.0230..0.0075]`; `skip_p2p_wait 0.25–0.32 ms` |
| `pp3_noskip_g4` / `pp3_base_*` | `Skip-P2P=0` (`L1=1` / `L1=0`) | **Fatal Stage-1 OOM** | — | — | `178.20 / 178.35 / 178.32 GiB` | `#4` Direct Skip-P2P + L1이 1M `10L→15L` fatal OOM을 해소함을 실증 |
| `pp3_ckpt_save` → `reload` | Iter-2 623GB DCP 저장 → Iter-3 재개 (`gbs=4`) | **CONDITIONAL PASS** | — | — | — | 물리 `[0..9]`만 저장, `mlp.experts`/CED-KV 중복 `0`; Iter-3 **`abs(Δloss)=4.5e-4`** (`11.95972 vs 11.95927`), `GN 16.559 vs 16.580`, reload drift `0.0/0.0`. *(공시: `save` 실행 시 Step-1 AG 전 1회성 `init_tied_drift=0.037109375` → Step 2 `0.0`; Iter-3은 첫 재개 옵티마이저 스텝 이전)* |
| `dp3_et_opt` | `DP=3`, `PP=1`, `7L`, `offload=false`, `512M` bucket | **PASS (0 NaN, 0 OOM)** | `22.72 / 17.16 / 14.74` | **`10,639.4`** | `177.25 GiB` | `shared_identity_ok=True` (260 params), `ddp_force_ar/rs=0/15`, `final_untied_diff=6.25e-4` *(주의: `#220` 지연 wgrad `false`, 미실행)* |
| `pp3_fsel_verify` (초기 `spcx` 상태) → **`T3.1` (`ca7a1fb` + 네이티브 IB)** | Cross-Stage FSEL (`L7<-L4`, `L12<-L9`, 1M Strict) | **PASS (`192/192` 0-mismatch)** | — | — | — | 네이티브 IB + `LOOP_DIRECT_SKIP_P2P=1` + `L6 1/1`에서 **`192/192` strict bit-exact**; `T3.3 vs T3.4` `+5.742/+0.059/+6.875 GiB` HBM 증가로 초기 적격성 중 `MEGATRON_MSA_FSEL_REUSE=0` 유지 |
| **`R18` / `R19` (`spcx` 봉쇄 대조)** | 3노드 1M PP=3 네이티브 IB (`R18`: `SHARED=1`, `R19`: `SHARED=0` 3×연속) | **PASS (`R18` `6/6`, `R19` `18/18` 클린)** | `14.47s` (`R18`) / `14.44·14.63·14.34s` (`R19`) | — | — | `spcx+SHARED=1` **14/14 런(`78/84` 라운드) 조용한 128 KiB 오염** → 네이티브 IB 전환 시 `R18` `6/6` 클린, `R19` `18/18` 클린(`via NET/IB/`, `0 SPCX`, `0 /Shared`, 스텝 시간 동등) |
| **`T4` Gate-2 Suite (5/5 런)** | `1401957e3e` + `bdbf4f709b` + `ca7a1fb7ff` (WORLD drift + 688 DCP) | **PASS (`5/5` `errors=[]`)** | — | — | — | `0.0` init/final WORLD tied drift, `0/0/5216` tied·`0/0/7304` all MXFP8, **688/688** 정규화 DCP 연속성, untied 정확 일치 `3.0517578125e-5` |
| **`T7` `L6` 4×10-Step ABBA + `T3.4`** | ABBA `A=c969123cb6` vs `B=5985b163da` + 최종 `ca7a1fb7ff` `66/66` parity & `T3.4` | **PASS (PROMOTED)** | **-5.85% mean / -4.70% med** (`~-400 ms` fwd) | — | **`0.000 / -0.020 / -0.559 GiB`** (`T3.4 vs T3.2`) | 최종 HEAD `ca7a1fb7ff` 별도 B200 **66/66 bit-exact** (`l6_parity_pr15_ca7a1fb.log`); `T3.4 vs T3.2` HBM 증가 미관측 |
| **`T5c` (`c16 / p2p=256M`)** | `PP=3` `10L→15L`, `chunks=16, chunk_tokens=131072, LOOP_P2P_CHUNK_MIB=256` (6-step) | **PASS (`0` OOM/skip)** | `32.50s` med (`33.98→32.50s`) | — | — | 동등 6-스텝 비교 `exp_seg_retries` **`15 → 7`** (`-53%`), `0.0` drift |
| **`T5a_final` (20-Step PP3)** | 최종 HEAD `PP=3`, `L6 1/1`, `c16`, `kl=5`, **`grad_guard=1,000`**, `NCCL_DEBUG=INFO` | **20/20 PASS (3n Plateau)** | `32.06s` mean / `31.23s` med (i2–20) | `4,517.9` | `159.71 / 178.35 / 166.74 GiB` | **`0` skip/NaN/OOM** *(공시: `grad_guard=1,000`, i17–19 GN `259.7/274.7/279.4`)*, loss `12.0559→2.2373` (4 KL), **`2,136` `via NET/IB/`**, `0 SPCX`, `0 /Shared`, `0.0` drift, Q3→Q4 `~+0.00 GiB`, Host `874.1 GiB`, n1 `97` retries |
| **`T5b_final` (20-Step DP3)** | 최종 HEAD `DP=3`, `L6 1/1`, `#220` ON Hard-c4, `kl=5`, **`grad_guard=1,000`**, `NCCL_DEBUG=INFO` | **20/20 PASS (3n Plateau)** | **`15.77s` mean / `15.17s` med** (i2–20) | **`10,046.6`** | `178.35 / 177.10 / 177.20 GiB` | **`0` skip/NaN/OOM**, loss `12.0508→5.9129`, **`1,048` `via NET/IB/`**, `0 SPCX`, `0 /Shared`, `0.0` drift, `shared_id=260`, Q3→Q4 **`+0.00/+0.082/+0.00 GiB`**, `6` retries, Host `564.3 GiB` |
| **`T6` Live 512K Open-Day Harness** | 실 3노드 **512K** 단발 `prewarm` + `run_smoke_120n_with_hooks.py` + `check_step1_3_telemetry.py` (5-Pin IB, `test6_openday_harness_20261214_083241`) | **PASS (단발 exit 0, `18/18`)** | `step3=17.94s` (`loss=11.9641`, `GN=16.087`) | — | `108.38 GiB` | `prewarm 3/3`, **`native_ib_transport_verified` PASS (8 GPU/노드, `0 SPCX/Shared/Socket`)**, `init/final_drift=0.0`, `0/0/5216` MXFP8, `same_pass_bias=0.0`, `skip_p2p max=3.61ms`, `optim_h2d=0.0ms`, `ckpt=100%`, Host `702.7 GiB` |
| **`T8a` (8-Step PP3 Ablation)** | `PP=3` `FSEL_REUSE=1 + L6 1/1 + chunks=16 + p2p=256`, 네이티브 IB (8-step) | **PASS (`-6.10%` vs `T3.2`)** | `32.49s` mean (i2–8) / `29.66s` (i3–8) | `4,542.3` | `160.12 / 178.31 / 170.43 GiB` | `T3.2` 대비 `-6.10%`; `T3.3` 대비 `n0 -5.605 GiB / n2 -2.59 GiB` HBM 회수, `21` retry warnings, `skip_p2p max=0.18ms`, `0.0` drift |
| **`T8a` (20-Step PP3 Champion)** | `PP=3` `FSEL_REUSE=1 + L6 1/1 + chunks=16 + p2p=256`, `kl=5`, **`grad_guard=1,000`**, 네이티브 IB (`test8a_champion_20step_20261214_084438`) | **20/20 PASS (`-4.45%` mean / `-5.37%` med vs `T5a_final`)** | **`30.63s` mean / `29.55s` med** (최속 단일 비-KL `26.99s`) | **`4,726.4`** (최속 비-KL `5,267.6`) | `160.33 / 178.35 / 171.07 GiB` | **`0` skip/NaN/OOM** *(공시: `grad_guard=1,000`, i17–19 GN `257.6/288.8/259.0`)*, loss `12.0559→2.3196` (4 KL), **`2,136` `via NET/IB/`**, `0 SPCX`, `0 /Shared`, `0.0` drift, `skip_p2p max=0.21ms`, Q3→Q4 `+0.00/+0.01/+0.88G`, Host `874.1 GiB`, **`130` 비치명 retries** *(초기 120n `<175G` 적격성은 `FSEL_REUSE=0` 선행)* |
| **`T8b` (8-Step DP3 `#220` c8)** | `DP=3` `#220` ON + `L6 1/1` + `chunks=8`, 네이티브 IB (8-step) | **PASS (`0` retries/OOM/skip)** | `16.69s` i2–8 (최속 단일 비-KL `14.21s`) | `9,590.2` (최속 비-KL `11,039.5`) | `178.05 / 176.84 / 177.09 GiB` | **8-스텝 `exp_seg_retries=0`** *(참고: `T5b_final` `c4`는 20-스텝·다른 KL 주기에서 `6`회)*, `-0.30G`, `0.0` drift, `shared_id=260`, 첫 2스텝 출력 `T1b`와 일치 |

- **CPU 회귀 게이트 (100% PASS)**: MLM pytest **476/476** (+ 야간 `loop.py` + `loop_skip_p2p.py` **34/34**), Bridge pytest **85/85** (+ 야간 `train.py` MXFP8 종료 **14/14**), Turn-8/9 회귀 오라클 **9/9 PASS**, `tools/nccl_tuner` `make check` PASS, `tests_120n/` 전 스크립트 `bash -n` + `--self-test` (Turn-25/26 `select_policy_120n.py` + `check_step1_3_telemetry.py` **8/8** + live Test 6 **18/18** 리플레이 포함) + `--dry-run` PASS, Lustre 하드링크 `0`건.

---

## §7. 장애 대응 (Troubleshooting) & 용어 · Run-ID 부록

### 7.1 빠른 장애 대응표

| 증상 | 주요 원인 | 즉시 조치 |
|---|---|---|
| 간헐적 `init_tied_weight_drift=0.0371` 또는 1M FSEL `rank 9` 64-tok 오염 | 컨테이너 `/etc/environment`의 `NCCL_NET_PLUGIN=spcx` (`libnccl-net-spcx.so` 96B CTS가 `cts64.patch` 우회 가설)가 `${NCCL_NET_PLUGIN:-none}`을 통해 상속됨 | **무조건** `export NCCL_NET_PLUGIN=none NCCL_NET=IB NCCL_IB_DISABLE=0 NCCL_NET_SHARED_BUFFERS=0` + `NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET`로 `via NET/IB/` 확인 (`0 SPCX`, `0 /Shared`). |
| 다중 노드 Stage-2 backward 등에서 로그 정지 + 일부 GPU만 100% 스핀 무한 행(hang) | `NCCL_IB_HCA` 미설정으로 NCCL이 3개 이종 IB 서브넷(400G NDR 컴퓨트, 200G 스토리지, 100G HDR 격리 서브넷)의 10개 HCA를 동시 오픈 | 랭크별 `auto_rail_pin_2222.sh` 소싱(또는 `NCCL_IB_HCA=mlx5_1,mlx5_2,mlx5_4,mlx5_9`) + 5-Pin 가드 + `TORCH_NCCL_ASYNC_ERROR_HANDLING=1`. |
| `ncclCuMemAlloc` OOM (Step 1 이후 `track_moe_metrics` 등) | 지연 생성된 `dp` 또는 `force_all_reduce` 버킷의 미예열 NCCL 통신자 | `Megatron-Bridge` PR `#36` (`bdbf4f709b`) 포함 확인(`nccl_warmup.py`에 `dp` + `ar_bulk` 예열 및 종료 시 MXFP8 실체화 내장). |
| Step-1 초반 `KeyError: distrib_optim_sharding_type` 또는 누락 키 무시 | 구버전 `checkpointing.py` (Turn-9 P0 수정 이전) | `Megatron-Bridge` PR `#36` HEAD (`bdbf4f709b`) 사용 확인. |
| 78L warmstart에서 `load_main_params_from_ckpt` 거부 에러 | `finetune=false` 또는 `load_main_params_from_ckpt=true` 지정 | 78L 트렁크 시작 시 `checkpoint.finetune=true checkpoint.load_main_params_from_ckpt=false` 명시. |
| `libnccl.so.2: file too short` / `ELF header` 오류 | `tools/nccl_cts64/bundle/libnccl.so.2`가 133B Git LFS 포인터 상태 | `(cd Megatron-LM/tools/nccl_cts64/bundle && git lfs pull && sha256sum --check SHA256SUMS)` 실행. |
| `ForwardMemo` pending/misses 에러 (`MSA_SELECT_LSE_KL_ONLY=1`) | 비정상 중단 또는 KL/비-KL 경계 큐 누수 | `MSA_FWD_MEMO=meta` 확인, `MEGATRON_MSA_FSEL_REUSE=0` 확인, 큐 리셋 없이 해당 스텝 로그 분석. |
| 3-Hop PP 대역폭 급락 또는 특정 노드(`특정 노드(OpenSM 명명 예외)`) 핀닝 오류 | `NCCL_IB_AR_THRESHOLD=8192` 기본값 또는 `node_desc` 파싱 오류 | `NCCL_IB_AR_THRESHOLD=1048576` + sysfs 기반 `auto_rail_pin_2222.sh` 적용. |
| 1개 노드 실패 시 나머지 노드가 NCCL에서 무한 행(hang) | 분산 런처 fail-fast watchdog 미적용 | `launch_layer2_3n.sh`의 3초 fail-fast watchdog 패턴 및 `srun --kill-on-bad-exit=1` 사용. |

### 7.2 처음 보는 독자를 위한 용어 · Run-ID 매핑 부록

| 용어 / Run-ID | 설명 |
|---|---|
| **Option C (Unrolled 98L PP)** | 물리 78층(Prelude 38 + Core 20 + Coda 20) 중 Core 20층을 `k=2`회 펼쳐 98개 가상층으로 표준 1F1B 파이프라인 병렬(PP)에서 실행하는 방식. |
| **Option B (`experts_and_ced_kv`)** | Core의 98.43%인 Routed MoE Experts와 1M 추론 KV 불변을 보장하는 ESA CED KV/Indexer만 공유하고, Router/SharedMLP/Norm/SWA QKVO/ESA Q·O는 Pass별 분리하는 Expert-Tied 구조. |
| **`#4` Direct Async Skip-P2P** | LoopRes 잔차(`Δ0..4`, `h_in`)를 1F1B 메인 파이프 대신 전용 비동기 P2P 통신자(`src < dst` DAG, 256B Flat Coalescing)로 직송해 Core 와이어를 `10.12H → 2.12H`로 줄이고 CUDA 13 데드락을 제거. |
| **FSEL (`msa_fsel`)** | 인접 MSA 레이어 간 블록 선택 인덱스를 재사용하는 최적화. 네이티브 IB 전환 후 1M Strict 검증(`T3.1`) `192/192` 0-mismatch로 정합성을 통과했으나, `T3.3`에서 `+5.7..+6.3 GiB` HBM 증가가 확인되어 초기 112n/120n 적격성 중 `MEGATRON_MSA_FSEL_REUSE=0` 유지. |
| **`libnccl-net-spcx.so` (Spectrum-X 플러그인)** | 컨테이너 `26.08.1.sqsh`의 `/etc/environment`에 기본 설정된 Spectrum-X Ethernet NCCL 플러그인(`v1.4-0`). InfiniBand + `SHARED_BUFFERS=1` 조합 시 `14/14` 런(`78/84` 라운드) 조용한 128 KiB 오염(96B CTS 우회 가설)을 유발하므로 5-Pin 가드로 무조건 차단. |
| **`L6` (`R3_SEL_PIPE + R3_SEL_MAX`)** | `exaone-kernels#15` (`ca7a1fb7ff`, `flash_msa/msa_select_cutedsl.py`, 기본 `0/0`)에 승격된 opt-in MSA 셀렉터 CuTeDSL 최적화. 최종 HEAD B200 66/66 bit-exact, 24-GPU ABBA(`c969123cb6` vs `5985b163da`) `-5.85% mean / -4.70% med`, `T3.4 vs T3.2` HBM 증가 미관측(`0.000/-0.020/-0.559 GiB`). |
| **Decimal GB vs Binary GiB** | Megatron-Bridge 로그는 allocator 메모리를 십진 GB(`bytes / 1e9`, iter 2까지만 출력)로 표기하고 `nvidia-smi` CSV는 이진 GiB(`MiB / 1024`)입니다(예: `138.99 dec GB = 129.44 GiB`, `9.85 dec GB = 9.17 GiB`). |
| **`D-A` / `D-B` / `D-PROF`** | Round 3 24-GPU 1M DP=3 7L 12-Step 베이스라인(`D-A`), Layer-1 챔피언(`D-B`), 및 `ProfilerStep#3` CUDA 커널 트레이스(`D-PROF`). |
| **`P-A` / `P-B`** | Round 3 24-GPU 1M PP=3 18L 3-Hop 스파인 12-Step 베이스라인(`P-A`) 및 Layer-1 챔피언(`P-B`). |
| **`S2a` / `S2b`** | Round 3 VPP=3 깊은 파이프라인 메모리 스트레스 테스트(`S2a`: `M=6/G=3` PASS, `S2b`: `M=20/G=10` FAIL). |
| **`pp3_opt_v2` / `pp3_opt_g4` / `dp3_et_opt`** | Layer 2 24-GPU 1M 실측 런: Option C `10L→15L` `PP=3` (`gbs=6`, `gbs=4`) 및 `PP=1 DP=3` Expert-Tied(`7L`) 검증 런. |
| **`sal64`** | 1M 컨텍스트에서 `sal_w`의 부호 있는 INT32(`2^31`) 오버플로로 `grad norm: nan`이 발생하던 버그의 INT64 수정(라이브 PR `#38`/`#13`에 기반영 확인). |
