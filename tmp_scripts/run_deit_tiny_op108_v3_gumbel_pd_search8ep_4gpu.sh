#!/usr/bin/env bash
set -euo pipefail

QATS="${QATS:-/home_ext/quyanyi/tiger/resume_repos/QATs}"
DATA="${DATA:-/datadisk2/linyichen/OFQ/ImageNet-1K}"
OUT="${OUT:-/datadisk2/quyanyi/qat_runs}"
EXP="${EXP:-deit_tiny_op108_v3_gumbel_pd_search8ep_4gpu_20261228}"
LOG="${LOG:-${OUT}/${EXP}.log}"
TEACHER="${TEACHER:-/home_ext/quyanyi/qat_weights/deit_tiny_distilled_patch16_224-b40b3cf7.pth}"
PY="${PY:-/datadisk2/quyanyi/envs/qat_env/bin/python}"
DEVICES="${DEVICES:-1,2,3,4}"
NPROC="${NPROC:-4}"
MASTER_PORT="${MASTER_PORT:-30993}"

export PYTHONUNBUFFERED=1
export OFQ_DIST_BACKEND=gloo
export GLOO_SOCKET_IFNAME=lo
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Op108-v3: Zero-cheating single-path Gumbel-ST (hard=True) + Exact E[b_a^2] + Online Primal-Dual
# W in {1,2,3} (48 gates) x A in {2,3} (60 gates, A1 banned, attn_mm_a decoupled from qkv_a)
export MIXED_BIT_GATE_ENABLE=1
export MIXED_BIT_GRANULARITY=op108
export MIXED_BIT_CANDIDATES="1,2,3"
export MIXED_BIT_WEIGHT_CANDIDATES="1,2,3"
export MIXED_BIT_ACT_CANDIDATES="2,3"
export MIXED_BIT_INIT_LOGITS="0.0,0.8,0.0"
export MIXED_BIT_WEIGHT_INIT_LOGITS="0.0,0.8,0.0"
export MIXED_BIT_ACT_INIT_LOGITS="0.9,0.0"
export MIXED_BIT_TARGET_BITS=2.0
export MIXED_BIT_TARGET_BITOPS=1.0
export MIXED_BIT_TARGET_WBITS=2.0
export MIXED_BIT_TARGET_ABITS=0.0
export MIXED_BIT_BUDGET_MARGIN=0.002
export MIXED_BIT_BUDGET_FLOOR_BITOPS=0.97
export MIXED_BIT_BUDGET_FLOOR_BITS=0.0
export MIXED_BIT_BUDGET_MODE=primal_dual
export MIXED_BIT_BUDGET_WEIGHT=1.0
export MIXED_BIT_DUAL_LR=0.05
export MIXED_BIT_DUAL_MAX=30.0
export MIXED_BIT_DUAL_RHO=20.0
export MIXED_BIT_USE_GUMBEL=1
export MIXED_BIT_WARMUP_HARD=1
export MIXED_BIT_EVAL_ARGMAX=1
export MIXED_BIT_SEARCH_START_EPOCH=2
export MIXED_BIT_HARD_START_EPOCH=2
export MIXED_BIT_FREEZE_EPOCH=8
export MIXED_BIT_WEIGHT_RAMP_EPOCHS=1
export MIXED_BIT_GATE_LR=0.006
export MIXED_BIT_TAU_START=1.0
export MIXED_BIT_TAU_MID=0.5
export MIXED_BIT_TAU_END=0.25
export MIXED_BIT_TAU_ANNEAL_MODE=exp
export MIXED_BIT_STEP_ANNEAL=1
export MIXED_BIT_ENTROPY_WEIGHT=0.5
export MIXED_BIT_ENTROPY_START_EPOCH=5.0
export MIXED_BIT_HARD_BUDGET=0
export MIXED_BIT_SMOKE_BATCHES="${MIXED_BIT_SMOKE_BATCHES:-0}"

mkdir -p "${OUT}"
rm -f "${LOG}"

{
  echo "===== DeiT-Tiny Op108-v3 Zero-Cheating Single-Path Gumbel-ST + Primal-Dual 8ep Search, $(date '+%F %T') ====="
  echo "EXP=${EXP}"
  echo "DEVICES=${DEVICES} NPROC=${NPROC} BACKEND=${OFQ_DIST_BACKEND}"
  echo "GRANULARITY=${MIXED_BIT_GRANULARITY} W_CAND=${MIXED_BIT_WEIGHT_CANDIDATES} A_CAND=${MIXED_BIT_ACT_CANDIDATES}"
  echo "W_INIT=${MIXED_BIT_WEIGHT_INIT_LOGITS} A_INIT=${MIXED_BIT_ACT_INIT_LOGITS}"
  echo "BUDGET: mode=${MIXED_BIT_BUDGET_MODE} FullBitOPs<=${MIXED_BIT_TARGET_BITOPS}x LinBitOPs<=${MIXED_BIT_TARGET_BITOPS}x W_avg<=${MIXED_BIT_TARGET_WBITS} A_cap=off(A in {2,3}) dual_lr=${MIXED_BIT_DUAL_LR} rho=${MIXED_BIT_DUAL_RHO}"
  echo "PHASES: Ep0-1 SEEQ warmup (Gumbel-ST single-path, gates locked) | Ep2-7 Gumbel-ST hard=True exp tau 1.0->0.25 + Primal-Dual + late ent(Ep5-7: 0->0.5) | Ep7 end exact freeze + TestFrozen"
} | tee -a "${LOG}"

"${PY}" -u "${QATS}/qat_launch.py"   --method ofq   --stage train   --config "${QATS}/third_party/OFQ/configs/deit_tiny_qat_baseline_100ep.yml"   --model deit_tiny_distilled_patch16_224   --model-type deit   --teacher deit_tiny_distilled_patch16_224   --teacher-type deit   --teacher-checkpoint "${TEACHER}"   --teacher-pretrained   --data "${DATA}"   --dataset-format folder   --output "${OUT}"   --experiment "${EXP}"   --devices "${DEVICES}"   --nproc-per-node "${NPROC}"   --master-port "${MASTER_PORT}"   --epochs "${EPOCHS:-8}"   --scheduler-epochs "${EPOCHS:-8}"   --batch-size 128   --forward-micro-batch-size 64   --workers 6   --lr 5e-4   --min-lr 5e-5   --weight-decay 5e-2   --warmup-epochs 1   --grad-accum-steps 1   --epoch-checkpoint-interval 2   --checkpoint-hist 3   --num-aug-repeats 0   --wbits 2   --abits 2   --wq-mode statsq   --aq-mode lsq   --wq-per-channel   --aq-per-channel   --aq-clip-learnable   --pretrained   --pretrained-initialized   --use-kd   --kd-hard-and-soft 1   --ofq-official-kd-heads   --teacher-soft-temperature 1.0   --logit-rank-weight 0   --attn-rank-weight 0   --quantized   --qk-reparam   --qk-reparam-type 0   --amp   --amp-dtype bf16   --extra-arg=--smoothing   --extra-arg=0.1   --extra-arg=--mixup   --extra-arg=0.0   --extra-arg=--cutmix   --extra-arg=0.0   --extra-arg=--aa   --extra-arg=rand-m9-mstd0.5-inc1   --extra-arg=--color-jitter   --extra-arg=0.4   --extra-arg=--reprob   --extra-arg=0.25   --extra-arg=--seed   --extra-arg=42   --extra-arg=--log-interval   --extra-arg=100   --round-curriculum-mode direct   --round-curriculum-scope all   --round-curriculum-init-prob 0.99   --round-curriculum-final-prob 0.0   --round-curriculum-end-epoch-ratio 0.25   --round-curriculum-granularity step   2>&1 | tee -a "${LOG}"
