#!/usr/bin/env bash
set -euo pipefail

QATS="${QATS:-/home_ext/quyanyi/tiger/resume_repos/QATs}"
DATA="${DATA:-/datadisk2/linyichen/OFQ/ImageNet-1K}"
OUT="${OUT:-/datadisk2/quyanyi/qat_runs}"
EXP="${EXP:-deit_tiny_op96_321_seeq_triplebudget_search10ep_4gpu_20261228}"
LOG="${LOG:-${OUT}/${EXP}.log}"
TEACHER="${TEACHER:-/home_ext/quyanyi/qat_weights/deit_tiny_distilled_patch16_224-b40b3cf7.pth}"
PY="${PY:-/datadisk2/quyanyi/envs/qat_env/bin/python}"
DEVICES="${DEVICES:-1,2,3,4}"
NPROC="${NPROC:-4}"
MASTER_PORT="${MASTER_PORT:-30991}"

export PYTHONUNBUFFERED=1
export OFQ_DIST_BACKEND=gloo
export GLOO_SOCKET_IFNAME=lo
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# 96-dim operator-level W/A decoupled gating with exact triple-budget constraints
export MIXED_BIT_GATE_ENABLE=1
export MIXED_BIT_GRANULARITY=op96
export MIXED_BIT_CANDIDATES="1,2,3"
export MIXED_BIT_INIT_LOGITS="0.0,0.8,0.0"
export MIXED_BIT_TARGET_BITS=2.0
export MIXED_BIT_TARGET_BITOPS=1.0
export MIXED_BIT_TARGET_WBITS=2.0
export MIXED_BIT_TARGET_ABITS=2.0
export MIXED_BIT_BUDGET_MARGIN=0.003
export MIXED_BIT_BUDGET_WEIGHT=20.0
export MIXED_BIT_SEARCH_START_EPOCH=1
export MIXED_BIT_HARD_START_EPOCH=5
export MIXED_BIT_FREEZE_EPOCH=8
export MIXED_BIT_WEIGHT_RAMP_EPOCHS=2
export MIXED_BIT_GATE_LR=0.006
export MIXED_BIT_TAU_START=1.2
export MIXED_BIT_TAU_MID=0.4
export MIXED_BIT_TAU_END=0.15
export MIXED_BIT_HARD_BUDGET=1
export MIXED_BIT_SMOKE_BATCHES=0

mkdir -p "${OUT}"
rm -f "${LOG}"

{
  echo "===== DeiT-Tiny Op96 96-Dim Triple-Budget SEEQ-Aware Search (10ep), $(date '+%F %T') ====="
  echo "EXP=${EXP}"
  echo "DEVICES=${DEVICES} NPROC=${NPROC} BACKEND=${OFQ_DIST_BACKEND}"
  echo "GRANULARITY=${MIXED_BIT_GRANULARITY} CANDIDATES=${MIXED_BIT_CANDIDATES} INIT_LOGITS=${MIXED_BIT_INIT_LOGITS}"
  echo "BUDGETS: FullBitOPs<=${MIXED_BIT_TARGET_BITOPS}x LinBitOPs<=${MIXED_BIT_TARGET_BITOPS}x W_avg<=${MIXED_BIT_TARGET_WBITS} A_avg<=${MIXED_BIT_TARGET_ABITS} margin=${MIXED_BIT_BUDGET_MARGIN} weight=${MIXED_BIT_BUDGET_WEIGHT}"
  echo "PHASES: warmup=0 soft=1-4 st_hard=5-7 frozen=8-9 | SEEQ: direct all 0.99->0.0 r=0.40 (ep0-3)"
  echo "BUGFIXES: proj_init + lsq_1bit_ste + statsq_1bit_clamp + adamw_no_wd"
} | tee -a "${LOG}"

"${PY}" -u "${QATS}/qat_launch.py" \
  --method ofq \
  --stage train \
  --config "${QATS}/third_party/OFQ/configs/deit_tiny_qat_baseline_100ep.yml" \
  --model deit_tiny_distilled_patch16_224 \
  --model-type deit \
  --teacher deit_tiny_distilled_patch16_224 \
  --teacher-type deit \
  --teacher-checkpoint "${TEACHER}" \
  --teacher-pretrained \
  --data "${DATA}" \
  --dataset-format folder \
  --output "${OUT}" \
  --experiment "${EXP}" \
  --devices "${DEVICES}" \
  --nproc-per-node "${NPROC}" \
  --master-port "${MASTER_PORT}" \
  --epochs 10 \
  --scheduler-epochs 10 \
  --batch-size 128 \
  --forward-micro-batch-size 64 \
  --workers 6 \
  --lr 5e-4 \
  --min-lr 5e-5 \
  --weight-decay 5e-2 \
  --warmup-epochs 1 \
  --grad-accum-steps 1 \
  --epoch-checkpoint-interval 2 \
  --checkpoint-hist 3 \
  --num-aug-repeats 0 \
  --wbits 2 \
  --abits 2 \
  --wq-mode statsq \
  --aq-mode lsq \
  --wq-per-channel \
  --aq-per-channel \
  --aq-clip-learnable \
  --pretrained \
  --pretrained-initialized \
  --use-kd \
  --kd-hard-and-soft 1 \
  --ofq-official-kd-heads \
  --teacher-soft-temperature 1.0 \
  --logit-rank-weight 0 \
  --attn-rank-weight 0 \
  --quantized \
  --qk-reparam \
  --qk-reparam-type 0 \
  --amp \
  --amp-dtype bf16 \
  --extra-arg=--smoothing \
  --extra-arg=0.1 \
  --extra-arg=--mixup \
  --extra-arg=0.0 \
  --extra-arg=--cutmix \
  --extra-arg=0.0 \
  --extra-arg=--aa \
  --extra-arg=rand-m9-mstd0.5-inc1 \
  --extra-arg=--color-jitter \
  --extra-arg=0.4 \
  --extra-arg=--reprob \
  --extra-arg=0.25 \
  --extra-arg=--seed \
  --extra-arg=42 \
  --extra-arg=--log-interval \
  --extra-arg=100 \
  --round-curriculum-mode direct \
  --round-curriculum-scope all \
  --round-curriculum-init-prob 0.99 \
  --round-curriculum-final-prob 0.0 \
  --round-curriculum-end-epoch-ratio 0.40 \
  --round-curriculum-granularity step \
  2>&1 | tee -a "${LOG}"
