#!/usr/bin/env bash
set -euo pipefail
export OFQ_DIST_BACKEND="${OFQ_DIST_BACKEND:-gloo}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-lo}"

QATS="${QATS:-/home_ext/quyanyi/tiger/resume_repos/QATs}"
DATA="${DATA:-/datadisk2/linyichen/OFQ/ImageNet-1K}"
OUT="${OUT:-/datadisk2/quyanyi/qat_runs}"
DEVICES="${DEVICES:-1,2,3,4}"
NPROC="${NPROC:-$(echo "${DEVICES}" | tr ',' '\n' | grep -c .)}"
GLOBAL_BS="${GLOBAL_BS:-512}"
BATCH_SIZE="${BATCH_SIZE:-$((GLOBAL_BS / NPROC))}"
FORWARD_MICRO_BATCH_SIZE="${FORWARD_MICRO_BATCH_SIZE:-128}"
GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-1}"
WORKERS="${WORKERS:-4}"
RESUME="${RESUME:-}"
EPOCHS="${EPOCHS:-60}"
SCHEDULER_EPOCHS="${SCHEDULER_EPOCHS:-50}"
MIN_LR="${MIN_LR:-1e-5}"
COOLDOWN_MIN_LR="${COOLDOWN_MIN_LR:-1e-6}"
CHECKPOINT_HIST="${CHECKPOINT_HIST:-5}"
MASTER_PORT="${MASTER_PORT:-30998}"
WEIGHT_BIT_PROFILE="${WEIGHT_BIT_PROFILE:-3,3,2,3,2,3,3,2,3,2,2,1,3,1,2,1,2,1,2,1,2,1,3,2}"
ACT_BIT_PROFILE="${ACT_BIT_PROFILE:-2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2}"
BIT_RATIOS="${BIT_RATIOS:-3:0.15,2:0.30,1:0.45,0:0.45}"
EXP="${EXP:-deit_tiny_sub24_plan2a_w321_a2_bitaware_seeq_projfix_e50cd10_4gpu_20261227}"
LOG="${LOG:-${OUT}/${EXP}.log}"
TEACHER="${TEACHER:-/home_ext/quyanyi/qat_weights/deit_tiny_distilled_patch16_224-b40b3cf7.pth}"
PY="${PY:-/datadisk2/quyanyi/envs/qat_env/bin/python}"

mkdir -p "${OUT}"

{
  echo "===== DeiT-Tiny Plan-2A (W321-A2) + Plan-A Bit-Aware SEEQ + proj-fix + 50+10 cosine (1e-6), $(date '+%F %T') ====="
  echo "EXP=${EXP}"
  echo "DEVICES=${DEVICES} NPROC=${NPROC} MASTER_PORT=${MASTER_PORT}"
  echo "GLOBAL_BS=${GLOBAL_BS} BATCH_SIZE=${BATCH_SIZE} FORWARD_MICRO_BATCH_SIZE=${FORWARD_MICRO_BATCH_SIZE} GRAD_ACCUM_STEPS=${GRAD_ACCUM_STEPS}"
  echo "EPOCHS=${EPOCHS} SCHEDULER_EPOCHS=${SCHEDULER_EPOCHS} MIN_LR=${MIN_LR} COOLDOWN_MIN_LR=${COOLDOWN_MIN_LR}"
  echo "WEIGHT_BIT_PROFILE=${WEIGHT_BIT_PROFILE}"
  echo "ACT_BIT_PROFILE=${ACT_BIT_PROFILE}"
  echo "BIT_RATIOS=${BIT_RATIOS}"
  echo "RESUME=${RESUME}"
} | tee "${LOG}"

RESUME_ARGS=()
if [[ -n "${RESUME}" ]]; then
  RESUME_ARGS=(--resume "${RESUME}")
fi

"${PY}" -u "${QATS}/qat_launch.py" \
  --method ofq --stage train \
  --config "${QATS}/third_party/OFQ/configs/deit_tiny_qat_baseline_100ep.yml" \
  --model deit_tiny_distilled_patch16_224 --model-type deit \
  --teacher deit_tiny_distilled_patch16_224 --teacher-type deit \
  --teacher-checkpoint "${TEACHER}" --teacher-pretrained \
  --data "${DATA}" --dataset-format folder \
  --output "${OUT}" --experiment "${EXP}" \
  --devices "${DEVICES}" --nproc-per-node "${NPROC}" --master-port "${MASTER_PORT}" \
  --epochs "${EPOCHS}" --scheduler-epochs "${SCHEDULER_EPOCHS}" \
  --batch-size "${BATCH_SIZE}" --forward-micro-batch-size "${FORWARD_MICRO_BATCH_SIZE}" --workers "${WORKERS}" \
  --lr 5e-4 --min-lr "${MIN_LR}" --cooldown-min-lr "${COOLDOWN_MIN_LR}" --weight-decay 5e-2 --warmup-epochs 5 \
  --grad-accum-steps "${GRAD_ACCUM_STEPS}" \
  --epoch-checkpoint-interval 1 --checkpoint-hist "${CHECKPOINT_HIST}" \
  --num-aug-repeats 0 \
  --wbits 2 --abits 2 --wq-mode statsq --aq-mode lsq \
  --wq-per-channel --aq-per-channel --aq-clip-learnable \
  --depth-weight-bit-profile "${WEIGHT_BIT_PROFILE}" \
  --depth-act-bit-profile "${ACT_BIT_PROFILE}" \
  "${RESUME_ARGS[@]}" \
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
  --round-curriculum-mode direct --round-curriculum-scope all \
  --round-curriculum-init-prob 0.99 --round-curriculum-final-prob 0.0 \
  --round-curriculum-end-epoch-ratio 0.45 --round-curriculum-bit-ratios "${BIT_RATIOS}" \
  --round-curriculum-granularity step \
  >> "${LOG}" 2>&1
