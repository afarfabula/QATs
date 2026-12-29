#!/usr/bin/env bash
set -euo pipefail

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export OFQ_SHARING_STRATEGY="${OFQ_SHARING_STRATEGY:-file_system}"
export OFQ_DIST_BACKEND="${OFQ_DIST_BACKEND:-gloo}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-lo}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

QATS="${QATS:-/home_ext/quyanyi/tiger/resume_repos/QATs}"
DATA="${DATA:-/datadisk2/linyichen/OFQ/ImageNet-1K}"
OUT="${OUT:-/datadisk2/quyanyi/qat_runs}"
DEVICES="${DEVICES:-1,2}"
NPROC="${NPROC:-$(echo "${DEVICES}" | tr ',' '\n' | grep -c .)}"
GLOBAL_BS="${GLOBAL_BS:-512}"
BATCH_SIZE="${BATCH_SIZE:-$((GLOBAL_BS / NPROC))}"
FORWARD_MICRO_BATCH_SIZE="${FORWARD_MICRO_BATCH_SIZE:-128}"
GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-1}"
WORKERS="${WORKERS:-12}"
EPOCHS="${EPOCHS:-60}"
SCHEDULER_EPOCHS="${SCHEDULER_EPOCHS:-50}"
MIN_LR="${MIN_LR:-1e-5}"
COOLDOWN_MIN_LR="${COOLDOWN_MIN_LR:-1e-6}"
CHECKPOINT_HIST="${CHECKPOINT_HIST:-5}"
MASTER_PORT="${MASTER_PORT:-30996}"
EXP="${EXP:-deit_tiny_op108_v3_static_seeq_r040_e50cd10_2gpu_triton2c_20261229}"
LOG="${LOG:-${OUT}/${EXP}.log}"
TEACHER="${TEACHER:-/home_ext/quyanyi/qat_weights/deit_tiny_distilled_patch16_224-b40b3cf7.pth}"
PY="${PY:-/datadisk2/quyanyi/envs/qat_env/bin/python}"
TRITON_OUT_DTYPE="${TRITON_OUT_DTYPE:-bf16}"

export OP_BIT_PROFILE_JSON="${OP_BIT_PROFILE_JSON:-/datadisk2/quyanyi/qat_runs/deit_tiny_op108_v3_gumbel_pd_search8ep_4gpu_20261228/frozen_op_bit_profile.json}"
export MIXED_BIT_GATE_ENABLE=0
export MIXED_BIT_SMOKE_BATCHES="${MIXED_BIT_SMOKE_BATCHES:-0}"

mkdir -p "${OUT}"
rm -f "${LOG}"

{
  echo "===== DeiT-Tiny Op108-v3 Static 60ep QAT + SEEQ [Stage 2C Triton-${TRITON_OUT_DTYPE} + CompiledTeacher] (r=0.40, 50+10 cosine 1e-6, 4 Core Fixes), $(date '+%F %T') ====="
  echo "EXP=${EXP}"
  echo "DEVICES=${DEVICES} NPROC=${NPROC} BACKEND=${OFQ_DIST_BACKEND} MASTER_PORT=${MASTER_PORT}"
  echo "GLOBAL_BS=${GLOBAL_BS} BATCH_SIZE=${BATCH_SIZE} FORWARD_MICRO_BATCH_SIZE=${FORWARD_MICRO_BATCH_SIZE} GRAD_ACCUM_STEPS=${GRAD_ACCUM_STEPS} WORKERS=${WORKERS}"
  echo "OMP_NUM_THREADS=${OMP_NUM_THREADS} OFQ_SHARING_STRATEGY=${OFQ_SHARING_STRATEGY} TRITON_OUT_DTYPE=${TRITON_OUT_DTYPE}"
  echo "EPOCHS=${EPOCHS} SCHEDULER_EPOCHS=${SCHEDULER_EPOCHS} LR=5e-4 MIN_LR=${MIN_LR} COOLDOWN_MIN_LR=${COOLDOWN_MIN_LR}"
  echo "OP_BIT_PROFILE_JSON=${OP_BIT_PROFILE_JSON}"
} | tee -a "${LOG}"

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
  --epoch-checkpoint-interval 2 --checkpoint-hist "${CHECKPOINT_HIST}" \
  --num-aug-repeats 0 \
  --wbits 2 --abits 2 --wq-mode statsq --aq-mode lsq \
  --wq-per-channel --aq-per-channel --aq-clip-learnable \
  --pretrained --pretrained-initialized \
  --use-kd --kd-hard-and-soft 1 --ofq-official-kd-heads \
  --teacher-soft-temperature 1.0 \
  --logit-rank-weight 0 --attn-rank-weight 0 \
  --quantized --qk-reparam --qk-reparam-type 0 \
  --amp --amp-dtype bf16 \
  --triton-lsq-seeq --triton-lsq-seeq-out-dtype "${TRITON_OUT_DTYPE}" \
  --extra-arg=--smoothing --extra-arg=0.1 \
  --extra-arg=--mixup --extra-arg=0.0 \
  --extra-arg=--cutmix --extra-arg=0.0 \
  --extra-arg=--aa --extra-arg=rand-m9-mstd0.5-inc1 \
  --extra-arg=--color-jitter --extra-arg=0.4 \
  --extra-arg=--reprob --extra-arg=0.25 \
  --extra-arg=--seed --extra-arg=42 \
  --extra-arg=--log-interval --extra-arg=100 \
  --round-curriculum-mode direct --round-curriculum-scope all \
  --round-curriculum-init-prob 0.99 --round-curriculum-final-prob 0.0 \
  --round-curriculum-end-epoch-ratio 0.40 \
  --round-curriculum-granularity step \
  2>&1 | tee -a "${LOG}"
