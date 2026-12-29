#!/usr/bin/env bash
set -euo pipefail

QATS="${QATS:-/home_ext/quyanyi/tiger/resume_repos/QATs}"
DATA="${DATA:-/datadisk2/linyichen/OFQ/ImageNet-1K}"
OUT="${OUT:-/datadisk2/quyanyi/qat_runs}"
EXP="${EXP:-deit_tiny_w2a2_phase1_staircase_all_r04_60ep_4gpu}"
LOG="${LOG:-${OUT}/${EXP}.log}"
TEACHER="${TEACHER:-/home_ext/quyanyi/qat_weights/deit_tiny_distilled_patch16_224-b40b3cf7.pth}"
PY="${PY:-/datadisk2/quyanyi/envs/qat_env/bin/python}"
DEVICES="${DEVICES:-4,5,6,7}"
NPROC="${NPROC:-$(echo "${DEVICES}" | tr ',' '\n' | grep -c .)}"
MASTER_PORT="${MASTER_PORT:-30992}"
BATCH_SIZE="${BATCH_SIZE:-128}"
FORWARD_MICRO_BATCH_SIZE="${FORWARD_MICRO_BATCH_SIZE:-0}"
GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-1}"
EPOCHS="${EPOCHS:-60}"
SCHEDULER_EPOCHS="${SCHEDULER_EPOCHS:-60}"
CHECKPOINT_HIST="${CHECKPOINT_HIST:-5}"

mkdir -p "${OUT}"

{
  echo "===== DeiT-Tiny W2A2 Phase 1 (staircase), $(date '+%F %T') ====="
  echo "EXP=${EXP}"
  echo "DEVICES=${DEVICES} NPROC=${NPROC} MASTER_PORT=${MASTER_PORT}"
  echo "BATCH_SIZE=${BATCH_SIZE} FORWARD_MICRO_BATCH_SIZE=${FORWARD_MICRO_BATCH_SIZE} GRAD_ACCUM_STEPS=${GRAD_ACCUM_STEPS} EPOCHS=${EPOCHS} SCHEDULER_EPOCHS=${SCHEDULER_EPOCHS}"
} | tee "${LOG}"

"${PY}" "${QATS}/qat_launch.py" \
  --method ofq --stage train \
  --config "${QATS}/third_party/OFQ/configs/deit_tiny_qat_baseline_100ep.yml" \
  --model deit_tiny_distilled_patch16_224 --model-type deit \
  --teacher deit_tiny_distilled_patch16_224 --teacher-type deit \
  --teacher-checkpoint "${TEACHER}" --teacher-pretrained \
  --data "${DATA}" --dataset-format folder \
  --output "${OUT}" --experiment "${EXP}" \
  --devices "${DEVICES}" --nproc-per-node "${NPROC}" --master-port "${MASTER_PORT}" \
  --epochs "${EPOCHS}" --scheduler-epochs "${SCHEDULER_EPOCHS}" \
  --batch-size "${BATCH_SIZE}" --forward-micro-batch-size "${FORWARD_MICRO_BATCH_SIZE}" --workers 8 \
  --lr 5e-4 --min-lr 1e-5 --weight-decay 5e-2 --warmup-epochs 5 \
  --grad-accum-steps "${GRAD_ACCUM_STEPS}" \
  --epoch-checkpoint-interval 1 --checkpoint-hist "${CHECKPOINT_HIST}" \
  --num-aug-repeats 0 \
  --wbits 2 --abits 2 --wq-mode statsq --aq-mode lsq \
  --wq-per-channel --aq-per-channel --aq-clip-learnable \
  --pretrained --pretrained-initialized \
  --use-kd --kd-hard-and-soft 1 --ofq-official-kd-heads \
  --teacher-soft-temperature 1.0 \
  --logit-rank-weight 0 --attn-rank-weight 0 \
  --quantized --qk-reparam --qk-reparam-type 0 \
  --amp --amp-dtype bf16 \
  --extra-arg=--smoothing --extra-arg=0.1 \
  --extra-arg=--mixup --extra-arg=0.0 \
  --extra-arg=--cutmix --extra-arg=0.0 \
  --extra-arg=--aa --extra-arg=rand-m9-mstd0.5-inc1 \
  --extra-arg=--color-jitter --extra-arg=0.4 \
  --extra-arg=--reprob --extra-arg=0.25 \
  --extra-arg=--seed --extra-arg=42 \
  --extra-arg=--log-interval --extra-arg=50 \
  --round-curriculum-mode staircase --round-curriculum-scope all --round-curriculum-stages fp,4,2,1 \
  --round-curriculum-init-prob 0.99 --round-curriculum-final-prob 0.0 \
  --round-curriculum-end-epoch-ratio 0.4 --round-curriculum-granularity step \
  >> "${LOG}" 2>&1
