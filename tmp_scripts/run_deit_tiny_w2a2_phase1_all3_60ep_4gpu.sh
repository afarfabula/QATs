#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DEVICES="${DEVICES:-4,5,6,7}"
BASE_PORT="${MASTER_PORT:-30990}"
OUT="${OUT:-/datadisk2/quyanyi/qat_runs}"
RUNS=(strict direct_all_r04 staircase_all_r04)

printf 'DeiT-Tiny W2A2 Phase 1 | devices=%s | output=%s\n' "${DEVICES}" "${OUT}"
for i in "${!RUNS[@]}"; do
  printf '  Run %d | %s | port=%d\n' "$((i + 1))" "${RUNS[i]}" "$((BASE_PORT + i))"
done

for i in "${!RUNS[@]}"; do
  EXP="deit_tiny_w2a2_phase1_${RUNS[i]}_60ep_4gpu"
  printf 'Starting run %d | %s\n' "$((i + 1))" "${EXP}"
  DEVICES="${DEVICES}" MASTER_PORT="$((BASE_PORT + i))" OUT="${OUT}" \
    EXP="${EXP}" LOG="${OUT}/${EXP}.log" bash "${SCRIPT_DIR}/run_${EXP}.sh"
done
printf 'Completed all three Phase 1 runs.\n'
