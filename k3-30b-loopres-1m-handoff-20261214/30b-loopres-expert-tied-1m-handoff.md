# K-EXAONE3 30B LoopRes v1 (k=2, Expert-Tied) 1M 학습 실전 인계서

> **작성일:** 2026-12-14 KST  
> **목적:** 기존 16노드 30B 검증 실험(All-Tied 9,750스텝 완료 · Expert-Tied 660스텝 실측)과 **Loop 반복 구간 · LoopRes v1 구조 · Expert-Tied 공유 경계 · Controller LR · 옵티마이저/배치 세팅이 단 1개도 달라지지 않도록** 고정하는 실전 인계서.  
> **관련 문서:** 750B 120노드 실전 인계서 (`k3-750b-120n-loopres-1m-handoff-20261213`)

---

## 핵심 요약 — 실행 전 반드시 확인

1. **30B 반복 구간 절대 고정 (`P=26, C=12, Coda=12, k=2`)**: 30B 모델(물리 50층)은 `ced_split_layer=26`과 `LLLG` 4층 주기 · 인덱서 공유 그룹(`29:33f:37k`)에 맞춰 **Core = `L26..L37` (12층 = SWA 9 + ESA/CED 3, 4층×3블록)** 만 `fixed:2`로 반복합니다. 750B 값(`38/20`)이나 임의 분할을 사용하면 안 됩니다.
2. **30B는 `PP=1` In-Place Loop (`loop_unrolled_pp=false`) + `CP=4` 상한**: 750B용 Option C(`PP=16/20`, `loop_unrolled_pp=true`, `CP=8`, `LOOP_DIRECT_SKIP_P2P=1`) 설정을 그대로 가져오면 즉시 실패합니다. 30B는 `num_key_value_heads=4`이므로 `cp_comm_type=a2a` 기준 `CP=4`가 상한입니다.
3. **가장 흔한 사일런트 오설정 3종 차단**:
   - `model.loop_reset_message=true` (기본값 `false` — 누락 시 Pass 2 잔차 리셋이 꺼져 완전히 다른 LoopRes 모델로 학습됨)
   - `export LOOP_CONTROLLER_LR=6e-3` (환경변수 — 누락 시 Controller가 본체 LR `3e-5`로 200배 느리게 학습되어 게이트 미개방)
   - `model.loop_weight_sharing=experts_and_ced_kv` (기본값 `all` — 누락 시 Expert-Tied가 아니라 All-Tied로 학습됨)
4. **통합 Stacked PR 3건(`#15/#40/#36`) 30B 공용 호환 확인**: 최신 750B 통합 PR은 `loop_unrolled_pp=false`로 30B `PP=1`을 그대로 지원합니다. 단, 50층 No-Loop 트렁크에서 warmstart할 때 PR `#36` Turn-9 P0 가드 때문에 **`checkpoint.load_main_params_from_ckpt=false`** 를 반드시 함께 지정하고, PR `#40`에 추가된 신규 실험 플래그 4종(`loopres_key_rmsnorm` 등)은 모두 기본값(`false/1`)을 유지하십시오.

---

## §1. 코드 스택 및 호환성

### 1.1 권장 통합 Stacked PR 3건 (`--base hj/sprint4-512k-perf`, 30B `PP=1` + 750B 공용)

| 저장소 | PR | 브랜치 (`head`) | 커밋 SHA | 30B `PP=1` 적용 시 핵심 확인점 |
|---|---|---|---|---|
| `LG-AI-EXAONE-Lab/exaone-kernels` | PR `#15` | `bong/loopres-1m-opt-on-pr13` | `ca7a1fb7ff` | 1M Flash-MSA + opt-in L6 (`R3_SEL_PIPE/MAX`, 기본 `0/0`) |
| `LG-AI-EXAONE-Lab/Megatron-LM` | PR `#40` | `bong/loopres-1m-opt-on-pr38` | `1401957e3e` | `loop_unrolled_pp=false`(기본)로 30B `PP=1` In-Place Loop + `experts_and_ced_kv` 지원 |
| `LG-AI-EXAONE-Lab/Megatron-Bridge` | PR `#36` | `bong/loopres-1m-opt-on-pr35` | `bdbf4f709b` | 50L Warmstart 시 `checkpoint.load_main_params_from_ckpt=false` 필수 (Turn-9 P0 가드) |
| `LG-AI-EXAONE-Lab/transformers` | — | `k3_arch_update_loop` | `a2a3a1e` | 30B Expert-Tied HF 추론 (`loop_weight_sharing` 지원, 30B CPU 로드 `missing=0/unexpected=0` 검증 완료) |

```bash
# 깔끔한 체크아웃 (공유 Lustre 스토리지에서는 하드링크 금지: --no-hardlinks 필수)
mkdir -p "${STACK_ROOT:?}/run_30b_stack" && cd "${STACK_ROOT:?}/run_30b_stack"
git clone --no-hardlinks -b bong/loopres-1m-opt-on-pr13 https://github.com/LG-AI-EXAONE-Lab/exaone-kernels.git
git clone --no-hardlinks -b bong/loopres-1m-opt-on-pr38 https://github.com/LG-AI-EXAONE-Lab/Megatron-LM.git
git clone --no-hardlinks -b bong/loopres-1m-opt-on-pr35 https://github.com/LG-AI-EXAONE-Lab/Megatron-Bridge.git
```

---

## §2. 30B LoopRes v1 아키텍처 & 750B 대조표

### 2.1 물리 50층 → 가상 62층 구조 (`EXAONE-5 30B-A3B`)

- **모델 기본 스펙:** `num_hidden_layers=50`, `hidden_size=2048`, `num_attention_heads=32`, `num_key_value_heads=4`, `head_dim=128`, `num_experts=128`, `topk=6`, `num_shared_experts=1`, `sliding_window=128` (`LLLG`), `ced_split_layer=26`, `sparse_indexer_share_map="5:9f:13k,17:21f:25k,29:33f:37k,41:45f:49k"`.

| 구간 | 물리 레이어 | 가상 레이어 (추론/HF) | 세부 구성 | 역할 및 정렬 근거 |
|---|---|---|---|---|
| **Prelude** | `L0..L25` (26층) | `V0..V25` (26층) | Dense 2 (`L0..1`) + MoE 24; MSA 8 + SWA 18 | `ced_split_layer=26` Encoder. `H_26` 1회 계산 (CED K/V 소스 고정) |
| **Core Pass 1** | `L26..L37` (12층) | `V26..V37` (12층) | **SWA 9층** + **ESA/CED 3층** (`L29, L33, L37`) | 4층 × **3블록** (`Δ0, Δ1, Δ2`) + `h_in` 생성. 인덱서 공유 그룹 `29:33f:37k` 정확 일치 |
| **Core Pass 2** | `L26..L37` (재실행) | `V38..V49` (12층) | Expert-Tied: Experts + CED KV/K-Norm/Indexer 공유 | `loop_reset_message=true` + zero-init `LoopController` 게이트로 블록 잔차 주입 |
| **Coda** | `L38..L49` (12층) | `V50..V61` (12층) | SWA 9층 + ESA/CED 3층 (`L41, L45, L49`) | 인덱서 공유 그룹 `41:45f:49k`, 최종 출력 + LM Head |

### 2.2 Expert-Tied (`loop_weight_sharing=experts_and_ced_kv`) 공유 vs 분리 경계

| 구분 | Core (`L26..L37`) 대상 모듈 | 상태 | 비용 / 효과 |
|---|---|---|---|
| **공유 (Tied)** | `mlp.experts` (128 experts × 12층) | Pass 1↔2 동일 객체 | Core 파라미터의 **96.07%** 공유 (중복 VRAM 0) |
| **공유 (Tied)** | `L29, L33, L37`: `linear_ced_kv`, `k_layernorm`, `core_attention.indexer` | Pass 1↔2 동일 객체 | `H_26` 고정 + `loop_msa_selection=fixed` → **1M 추론 KV 증가 0%** |
| **분리 (Untied)** | 전 12층: `mlp.router` (`weight`+`expert_bias`), `mlp.shared_experts`, `input/pre_mlp/q_layernorm` + SWA 9층 `linear_qkv/linear_proj/k_layernorm` + ESA 3층 `linear_qkv(Q)/linear_proj` | Pass별 독립 (`loop_pass_layers.0.{0..11}.*`, Megatron 129 / HF 153 tensors) | 추가 파라미터 **`+0.286B (+0.93% of 30.91B)`**, 학습 VRAM `+0.6~1.3 GB`, 스텝 시간 변화 `0%` |

### 2.3 30B vs 750B 핵심 설정 차이 (혼동 방지)

| 항목 | 30B (본 인계서 · 16노드 검증) | 750B (120노드 인계서) | 혼동 시 문제 |
|---|---|---|---|
| 물리 층수 / `P` / `C` / `Coda` | **`50L` / `P=26` / `C=12` / `Coda=12`** | `78L` / `P=38` / `C=20` / `Coda=20` | 레이어 범위 · CED 경계 · 인덱서 공유 붕괴 |
| LoopRes 블록 수 (`block_size=4`) | **3블록** (`12 / 4`) | 5블록 (`20 / 4`) | 게이트 · 잔차 블록 수 불일치 |
| 파이프라인 실행 모드 | **`PP=1`, `loop_unrolled_pp=false` (In-Place)** | `PP=16/20`, `loop_unrolled_pp=true` (Option C) | `PP=1`에서 `unrolled_pp=true` 즉시 에러 |
| 병렬화 (`TP / PP / CP / EP`) | **`1 / 1 / 4 (a2a) / 8`** (`DP = N_GPU / 4`) | `1 / 16~20 / 8 / 8` | 30B는 `KV=4`라 `CP=8` 불가 |
| Skip-P2P 환경변수 | 불필요 (`PP=1`) | `LOOP_DIRECT_SKIP_P2P=1` 필수 | 30B에서는 미사용 |
| 기준 `GBS / MBS / LR` | **`128 / 1 / 3e-5`** (cosine `10,424`, warmup `100`) | `480~560 / 1` | 스텝당 토큰량 · LR 스케줄 불일치 |

---

## §3. 기존 16노드 실험과 100% 동일 세팅 고정표

### 3.1 Loop & LoopRes v1 필수 고정 플래그 (단 1개도 변경 금지)

| 플래그 | 고정값 | 코드 기본값 | 변경/누락 시 영향 |
|---|---|---|---|
| `model.loop_prelude_layers` | **`26`** | `0` | 30B `ced_split_layer=26` 불일치 |
| `model.loop_core_layers` | **`12`** | `0` | Core 범위(`L26..L37`) 및 `29:33f:37k` 정렬 깨짐 |
| `model.loop_max_count` | **`2`** | `1` | 루프 비활성화 또는 패스 수 변경 |
| `model.loop_count_train` | **`fixed:2`** | `fixed:1` | `uniform:1-4` 사용 시 구버전 기존 Loop로 동작 |
| `model.loop_count_eval` | **`2`** | `None` | 평가/추론 시 반복 횟수 명시 고정 |
| `model.loop_sample_seed` | **`0`** | `0` | 샘플링 시드 고정 |
| `model.loop_unrolled_pp` | **`false`** | `false` | `PP=1` In-Place Loop 고정 |
| `model.loop_weight_sharing` | **`experts_and_ced_kv`** | `all` | **누락 시 All-Tied로 학습됨** (All-Tied 재현 시에만 `all`) |
| `model.loop_bptt_depth` | **`1`** | `0` | `k=2` + `carry=first` 조합으로 Pass 1·2 모두 추적 (기존 16n 동일) |
| `model.loop_bptt_carry` | **`first`** | `first` | Pass 1 연결 방식 고정 |
| `model.loop_msa_selection` | **`fixed`** | `fixed` | Pass 2에서 Pass 1 선택 블록 재사용 (추론 KV 0% 증가 전제) |
| `model.loop_msa_indexer_kl` | **`scaled`** | `scaled` | tracked pass 간 인덱서 KL 스케일링 고정 |
| `model.loop_reset_message` | **`true`** | **`false`** | **가장 치명적 누락 함정!** `false`면 Pass 2 잔차 리셋 꺼짐 |
| `model.loopback_retention` | **`1.0`** | `1.0` | 잔차 유지 계수 고정 |
| `model.loopback_retention_warmup_steps` | **`0`** | `0` | 워밍업 비활성 |
| `model.loopres_enabled` | **`true`** | `false` | LoopRes v1 본체 활성화 |
| `model.loopres_block_size` | **`4`** | `4` | 4층 × 3블록 (`LLLG` 주기 · recompute 경계 일치) |
| `model.loopres_pass_specific` | **`false`** | `false` | LoopRes v1 고정 (v2 변형 비활성) |
| `model.loopres_scale_aligned` | **`false`** | `false` | LoopRes v1 고정 |
| `model.loopres_intra_pass` | **`false`** | `false` | LoopRes v1 고정 |
| `model.loopres_readout` | **`false`** | `false` | LoopRes v1 고정 |
| *(PR `#40` 신규 실험 플래그 4종)* | `key_rmsnorm=false`, `struct_bias=false`, `reverse_exit_gate=false`, `num_heads=1` | 동일 | v1과 다른 구조로 분기되는 것 차단 |
| `export LOOP_CONTROLLER_LR` | **`6e-3`** | 미설정(`3e-5`) | **누락 시 Controller가 200배 느리게 학습되어 게이트 미개방** |

### 3.2 30B 본체 학습 · 최적화 · 메모리 고정값

- **시퀀스 · 배치 · 시드:** `seq_length=1048576` (packed `1048576`, `pad_seq_to_mult=128`), `GBS=128`, `MBS=1`, `rng.seed=1235`, `dataset.seed=1235`
- **옵티마이저 · 스케줄러:** `optimizer=muon` (`use_layer_wise_distributed_optimizer=true`, `muon_momentum=0.95`, `muon_nesterov=true`, `muon_extra_scale_factor=0.2`, `muon_scale_mode=spectral`, `muon_router_use_adam=true`, `muon_scalar_optimizer=adam`), `lr=3e-5`, `min_lr=0.0`, `cosine`, `lr_warmup_iters=100`, `lr_decay_iters=10424`, `weight_decay=0.1`, `clip_grad=1.0`, `grad_norm_skip_threshold=250.0` *(Controller는 자동으로 Adam `lr=6e-3`, `wd=0` 라우팅)*
- **정밀도:** `bf16=true`, `fp8=e4m3`, `fp8_recipe=mxfp8`, `first_last_layers_bf16=true` (양끝 1층 BF16), `fp8_param_gather=true`, `reuse_grad_buf_for_mxfp8_param_ag=true`
- **Recompute & Offload (`PP=1` 메모리 fit 핵심):** `recompute_granularity=full`, `recompute_method=uniform`, `recompute_num_layers=1`, `recompute_input_cpu_offload=true`, `pipeline_input_cpu_offload=false`, `moe_expert_chunks=1`, `moe_expert_capacity_factor=3.0`, `moe_shared_expert_overlap=false`, `overlap_moe_expert_parallel_comm=false`, `ddp.overlap_grad_reduce=false`, `ddp.check_for_nan_in_grad=true`

---

## §4. 복사-붙여넣기용 30B 런칭 레시피 & 체크포인트 규칙

### 4.1 핵심 환경변수 + Hydra 오버라이드 배열

```bash
# ===== (A) Loop Controller & 1M 연산 필수 환경변수 =====
export LOOP_CONTROLLER_LR=6e-3                 # ★ 필수! 누락 시 Controller LR 3e-5 (200배 저하)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,per_process_memory_fraction:0.95
export MEGATRON_CKPT_OFFLOAD=1 MEGATRON_CKPT_OFFLOAD_STATS=2000
export MEGATRON_PP_OFFLOAD_CHUNK_INPUT=1
export HJ_QKNORM_FUSED=1 HJ_QKNORM_ROPE_FUSED=1
export MSA_FWD_BACKEND=fa4bs MSA_FWD_MEMO=meta
export MEGATRON_MSA_CP_ROWCOPY=1 MEGATRON_MSA_FSEL_REUSE=1 MSA_SELECT_QSPLIT=1 MSA_OWN_BLOCK_DENSE=1
export MSA_MERGE_DESTINATION_MAJOR=1 MSA_MERGE_DIRECT=1 MSA_SELECT_LSE=1
export MSA_ROWDOT_TRITON=1 MSA_FAST_COPY=1 MSA_BWD_PX_ASYNC=1 MSA_BWD_TEACHER_ROTATE=1 MSA_BWD_PX_DQ_ONCE=1
export NVTE_CUTEDSL_FUSED_GROUPED_MLP=1
export NVTE_NORM_FWD_USE_CUDNN=0 NVTE_NORM_BWD_USE_CUDNN=0 NVTE_BWD_LAYERNORM_SM_MARGIN=0
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1 TORCH_NCCL_HIGH_PRIORITY=1 TORCH_NCCL_AVOID_RECORD_STREAMS=1
export CUDA_DEVICE_MAX_CONNECTIONS=1           # 기존 16노드 기준선

# ===== (B) 통신 · InfiniBand 안전 핀 (컨테이너 /etc/environment spcx 및 다중 서브넷 차단) =====
export NCCL_NET_PLUGIN=none                    # ★ 무조건 덮어쓰기 (${:-none} 금지)
export NCCL_NVLS_ENABLE=0                      # 1M CP NVLink5 보호
export NCCL_IB_HCA=mlx5_1,mlx5_2,mlx5_4,mlx5_9 # 클러스터 컴퓨트 전용 HCA에 맞게 고정
export NCCL_SOCKET_IFNAME=bond0 GLOO_SOCKET_IFNAME=bond0
# (26.08.1 다중 리프 환경에서는 NCCL_NET=IB NCCL_IB_DISABLE=0 NCCL_NET_SHARED_BUFFERS=0 5-Pin 가드 함께 권장)
```

```bash
# ===== (C) 30B LoopRes v1 (k=2, Expert-Tied) Hydra 오버라이드 배열 =====
LOOP_30B_OVERRIDES=(
  # 병렬화 & PP=1 메모리/Recompute
  model.pipeline_model_parallel_size=1
  model.pipeline_model_parallel_layout=null
  model.tensor_model_parallel_size=1
  model.context_parallel_size=4
  model.expert_model_parallel_size=8
  model.recompute_granularity=full
  model.recompute_method=uniform
  model.recompute_num_layers=1
  model.recompute_input_cpu_offload=true
  model.pipeline_input_cpu_offload=false
  model.moe_expert_chunks=1
  model.moe_expert_capacity_factor=3.0
  model.moe_shared_expert_overlap=false
  model.overlap_moe_expert_parallel_comm=false
  model.moe_hybridep_recompute_skip_combine=true
  model.cp_swa_halo_exchange=true
  model.moe_token_drop_fused=true
  model.moe_router_gating_split_bf16_bwd=true
  model.moe_router_recompute_input=true
  model.recompute_qkv_qk_norm=true
  model.moe_fused_mlp_bf16_act_recompute=true
  model.msa_xstage_trim_receive=true
  model.msa_xstage_free_ced_relay=true
  model.msa_xstage_free_indexer_stash=true
  ddp.overlap_grad_reduce=false
  ddp.check_for_nan_in_grad=true
  dist.distributed_timeout_minutes=60
  checkpoint.also_save_hf_checkpoint=false

  # ★ Loop & LoopRes v1 (k=2, Expert-Tied) 고정 파라미터 (기존 16노드 실험 100% 동일)
  model.loop_prelude_layers=26
  model.loop_core_layers=12
  model.loop_max_count=2
  model.loop_unrolled_pp=false
  model.loop_weight_sharing=experts_and_ced_kv   # All-Tied 재현 시에만 all
  model.loop_count_train=fixed:2
  model.loop_count_eval=2
  model.loop_sample_seed=0
  model.loop_bptt_depth=1
  model.loop_bptt_carry=first
  model.loop_msa_selection=fixed
  model.loop_msa_indexer_kl=scaled
  model.loop_reset_message=true
  model.loopback_retention=1.0
  model.loopback_retention_warmup_steps=0
  model.loopres_enabled=true
  model.loopres_block_size=4
  model.loopres_pass_specific=false
  model.loopres_scale_aligned=false
  model.loopres_intra_pass=false
  model.loopres_readout=false
  model.loop_health_interval=10
)
```

### 4.2 체크포인트 Warmstart vs Resume 규칙

| 시나리오 | 필수 체크포인트 플래그 | 비고 |
|---|---|---|
| **50층 No-Loop 트렁크에서 최초 시작** | `--pretrained-checkpoint /path/to/trunk_ckpt` + `checkpoint.finetune=true checkpoint.load_optim=false checkpoint.load_rng=false checkpoint.load_main_params_from_ckpt=false` | `LoopController` zero-init + Pass-2 비공유 가중치 129개 텐서 Pass-1에서 자동 복제 → Step-0 No-Loop bit-exact |
| **Expert-Tied 체크포인트에서 재개 (Resume)** | `checkpoint.finetune=false checkpoint.load_optim=true checkpoint.load_rng=true checkpoint.pretrained_checkpoint=null checkpoint.load=/path/to/checkpoints checkpoint.ckpt_step=<STEP>` | 옵티마이저 · RNG · iteration 완전 복원 |
| **All-Tied 체크포인트 → Expert-Tied 전환** | `checkpoint.finetune=true checkpoint.load_optim=false checkpoint.load_main_params_from_ckpt=false` | **`load_optim=true`는 Bridge가 fail-closed 거부** (Pass-2 옵티마이저 상태 부재) |

*(로그 위치 참고: Megatron `iteration ... | lm loss:`는 `print_rank_last`로 마지막 랭크 로그에 기록되고, `Initialized untied` · 메모리 · `Step Time`은 Rank 0 로그에 기록됩니다.)*

---

## §5. 기동 전 검증 게이트 & 기존 16노드 실측 기준선

### 5.1 스모크/초반 3스텝 필수 합격 기준 (Golden Check)

| 검증 항목 | 합격 기준 | 기존 16노드 Expert-Tied 실측값 |
|---|---|---|
| Core 레이어 분할 | `ced_core_layers == 3`, `swa_core_layers == 9`, `blocks == 3` | `3 / 9 / 3` (`Initialized untied pass-2+ core weights (129 tensors)`) |
| Step-0 Pass-1/2 일치 | `init_pass1_vs_pass2_diffs == 0.0` (router / attn_proj / shared_mlp) | `0.0 / 0.0 / 0.0` |
| Step-0 No-Loop Parity | `k=1, 2` 모두 `logit_abs_max == 0.0`, `lm_loss_abs_delta == 0.0`, `msa_id_mismatches == 0` | `0.0 / 0.0 / 0` (`lm_loss=0.831024`) |
| Step-1 손실 & Controller LR | 동일 데이터(`seed=1235`, `GBS=128`) 시 **`lm_loss == 0.848631`**, `reader_lr == 6e-3`, 3블록 `loopres_gain` grad > 0 | `0.848631`, `lr=6.0e-3`, `gain_grad=[2272, 1912, 2896]` |
| Step 2–3 Pass 분화 | `pass1_vs_pass2_diffs > 0` (Pass 1/2 독립 학습 개시 확인) | Step 2: `3.05e-5 ~ 6.10e-5`, Step 3: `6.10e-5 ~ 1.22e-4` |

### 5.2 기존 16노드 30B 실측 성능 · 메모리 · Loss 기준선 (`128× B200`, `1M`, `GBS=128`)

| 항목 | 기존 Loop PP1 (`uniform:1-4`) | LoopRes v1 All-Tied (`fixed:2`) | LoopRes v1 Expert-Tied (`fixed:2`) |
|---|---|---|---|
| 진행 스텝 / 상태 | 3,451스텝 (1에폭) | **9,750스텝 완료** (2EP/3EP 평가 완료) | **660스텝** (`iter_0000500` 저장 · HF 변환 검증 완료) |
| 스텝 시간 (median) | — | `79.50 s` (`21,353 TF/G`) | **`79.38 s` (`21,387 TF/G`)** (오버헤드 `0%`) |
| 피크 VRAM (`after 2 iters`) | — | `141.0–142.4 GB` alloc / `143.3–145.0 GB` res | **`141.6–143.0 GB` alloc / `144.5–145.7 GB` res** (`+0.6~1.3 GB`, `0` retries) |
| Step 1 LM Loss | `0.84863` | `0.84863` | `0.84863` (동일 배치 순서 일치) |
| Step 660 LM Loss (20스텝 평균) | `0.81457` | `0.81095` (`-0.00362`) | **`0.80869` (`-0.00588`)** |
| 최근 100스텝 평균 Δ (Step 561–660) | 기준 (`0`) | `-0.00315` | **`-0.00545` (`1.73배` 개선폭, All-Tied 대비 `-0.00230`, Step 200–660 중 98.7% 우위)** |
| 다운스트림 벤치마크 (All-Tied 참고) | — | 2EP(7,000): `+1.47%p` (9승 4패) · 3EP(9,750): **`+1.65%p` (12승 2패)** | 본학습 확장 및 서빙 연동 대기 |

---

## §6. 절대 금지 설정 (Anti-Patterns — 기존 16노드 실험과 달라지는 함정)

| 금지 설정 / 실수 | 발생 문제 | 올바른 고정값 |
|---|---|---|
| `model.loop_reset_message` 누락 (`false` 기본값) | Pass 2 진입 시 잔차 리셋이 꺼져 **완전히 다른 LoopRes 모델**로 학습됨 | **`model.loop_reset_message=true`** |
| `LOOP_CONTROLLER_LR=6e-3` 환경변수 누락 | Controller가 `3e-5`로 200배 느리게 학습되어 게이트가 사실상 열리지 않음 | **`export LOOP_CONTROLLER_LR=6e-3`** |
| `model.loop_weight_sharing` 미지정 (`all` 기본값) | Expert-Tied가 아니라 **All-Tied**로 조용히 실행됨 | **`model.loop_weight_sharing=experts_and_ced_kv`** |
| 750B 값(`P=38, C=20`, `unrolled_pp=true`, `CP=8`) 복사 | 30B `50L / ced_split=26 / KV=4`와 불일치해 즉시 실패 또는 잘못된 구간 반복 | **`P=26, C=12, unrolled_pp=false, CP=4`** |
| `model.loop_count_train=uniform:1-4` 사용 | LoopRes v1이 아닌 구버전 가변-k Loop 세팅 | **`model.loop_count_train=fixed:2`** |
| PR `#40` 신규 실험 플래그(`key_rmsnorm`, `struct_bias`, `reverse_exit_gate`, `pass_specific` 등) 활성화 | 16노드 검증 LoopRes v1과 다른 아키텍처로 분기 | **모두 `false` / `num_heads=1` 유지** |
| 트렁크 warmstart에 `load_main_params_from_ckpt=true` 또는 `finetune=false` | PR `#36` Turn-9 P0 가드 에러 또는 불완전 옵티마이저 상태 | **`finetune=true load_optim=false load_rng=false load_main_params_from_ckpt=false`** |
| `NCCL_NET_PLUGIN=spcx` 방치 / `NCCL_NVLS_ENABLE=1` | 컨테이너 `/etc/environment`의 `spcx` 플러그인으로 IB 데이터 오염 · 1M CP NVLink 저하 | **`NCCL_NET_PLUGIN=none` · `NCCL_NVLS_ENABLE=0`** |
| 공유 Lustre 스토리지 하드링크 생성 (`cp -al`, 일반 `git clone`) | 스토리지 메타데이터 손상 위험 | **`git clone --no-hardlinks`**, `cp -a`, `rsync -a` |
