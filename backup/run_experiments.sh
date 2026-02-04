#!/usr/bin/env bash
set -uo pipefail

# Batch runner for root_parallel_1d experiments.
# Edit/add commands below to enumerate all experiments you want to run.
#
# Usage:
#   chmod +x scripts/run_experiments.sh
#   PYTHONHASHSEED=0 scripts/run_experiments.sh
#
# Notes:
# - Change OUTDIR if you want outputs elsewhere.
# - All commands use absolute paths as requested.

PYTHON_BIN="/usr/bin/python3"
PROJECT_ROOT="/root/continuous-MCTS-aggregate-methods"
ENTRYPOINT="${PROJECT_ROOT}/para_conti_algorithms/src/root_parallel.py"
OUTDIR="${PROJECT_ROOT}/outputs"
mkdir -p "${OUTDIR}"

timestamp() { date; }
TS="$(timestamp)"
OUTFILE="${OUTDIR}/experiments_${TS}.csv"

echo "[INFO] Starting batch at ${TS}"
echo "[INFO] Aggregated output: ${OUTFILE}"

# Run a single experiment; do not stop batch on failure
run_exp() {
  echo "[INFO] Running: $*"
  if "$@"; then
    echo "[INFO] Done: $*"
  else
    rc=$?
    echo "[WARN] Experiment failed (exit ${rc}): $*"
  fi
}

# -------------------------------
# Mountain Car - GP All Variation (algo=9) with different thresholds
# -------------------------------

# run_exp ${PYTHON_BIN} "${ENTRYPOINT}" \
#   --env noisy_teleporter \   #Narrow Corridor
#   --algo 2 \
#   --trials 20 \
#   --pw-trials 16 \
#   --time 100 \
#   --start 0,0 \
#   --goal 0,150 \
#   --radius 15 \
#   --max-action-dist 5 \
#   --min-action-dist 1 \
#   --max-workers 4 \
#   --override B=2 C=1.2 alpha=0.4 beta=0.2 uct_weight=10 rollout_steps=100 uct_max_trial_length=10 \
#   --algo-override gamma=1 \ 
#   --output "${OUTFILE}"

# run_exp ${PYTHON_BIN} "${ENTRYPOINT}" \
#   --env noisy_teleporter \    # Wide Corridor
#   --algo 2 \
#   --trials 20 \
#   --pw-trials 66 \
#   --time 100 \
#   --start 0,0 \
#   --goal 0,150 \
#   --radius 15 \
#   --max-action-dist 5 \
#   --min-action-dist 1 \
#   --max-workers 4 \
#   --override B=2 C=1.2 alpha=0.4 beta=0.2 uct_weight=10 rollout_steps=100 uct_max_trial_length=10 \
#   --algo-override gamma=1 \ 
#   --output "${OUTFILE}"

# run_exp ${PYTHON_BIN} "${ENTRYPOINT}" \
#   --env lunar_lander \
#   --algo 2 \
#   --trials 50 \
#   --pw-trials 15 \
#   --time 160 \
#   --max-workers 4 \
#   --override B=2 C=1 alpha=0.4 beta=1 uct_weight=7 rollout_steps=100 uct_max_trial_length=100 \
#   --algo-override gamma=1.5 \ 
#   --output "${OUTFILE}"

# run_exp ${PYTHON_BIN} "${ENTRYPOINT}" \
#   --env pendulum \
#   --algo 2 \
#   --trials 30 \
#   --pw-trials 41 \
#   --time 150 \
#   --max-workers 4 \
#   --override B=5 C=1 alpha=0.12 beta=1 uct_weight=2 rollout_steps=10 uct_max_trial_length=100 \
#   --algo-override gamma=5 \ 
#   --output "${OUTFILE}"


# run_exp ${PYTHON_BIN} "${ENTRYPOINT}" \
#   --env mountain_car \
#   --algo 2 \
#   --trials 30 \
#   --pw-trials 15 \
#   --time 200 \
#   --max-workers 4 \
#   --override B=5 C=1 alpha=0.2 beta=1 uct_weight=2 rollout_steps=100 uct_max_trial_length=200 \
#   --algo-override gamma=5 \ 
#   --output "${OUTFILE}"

# run_exp ${PYTHON_BIN} "${ENTRYPOINT}" \
#   --env noisy_teleporter \
#   --algo 9 \
#   --trials 20 \
#   --pw-trials 15 \
#   --time 100 \
#   --start 0,0 \
#   --goal 100,100 \
#   --radius 25 \
#   --max-action-dist 5 \
#   --min-action-dist 1 \
#   --max-workers 4 \
#   --override B=2 C=1.2 alpha=0.4 beta=0.2 uct_weight=10 rollout_steps=100 uct_max_trial_length=10 \
#   --algo-override threshold=1 \ 
#   --output "${OUTFILE}"

#---------------------------------------------------------------------------------------------------------------

run_exp ${PYTHON_BIN} "${ENTRYPOINT}" \
  --env noisy_teleporter \
  --algo 11 \
  --trials 20 \
  --pw-trials 15 \
  --time 100 \
  --start 0,0 \
  --goal 100,100 \
  --radius 25 \
  --max-action-dist 5 \
  --min-action-dist 1 \
  --max-workers 4 \
  --override B=2 C=1.2 alpha=0.4 beta=0.2 uct_weight=10 rollout_steps=100 uct_max_trial_length=10 \
  --algo-override threshold=1 \ 
  --output "${OUTFILE}"


# run_exp ${PYTHON_BIN} "${ENTRYPOINT}" \
#   --env pendulum \
#   --algo 11 \
#   --trials 30 \
#   --pw-trials 15 \
#   --time 150 \
#   --max-workers 4 \
#   --override B=5 C=1 alpha=0.12 beta=1 uct_weight=2 rollout_steps=10 uct_max_trial_length=100 \
#   --algo-override threshold=1 \
#   --output "${OUTFILE}"

# run_exp ${PYTHON_BIN} "${ENTRYPOINT}" \
#   --env pendulum \
#   --algo 11 \
#   --trials 30 \
#   --pw-trials 20 \
#   --time 150 \
#   --max-workers 4 \
#   --override B=5 C=1 alpha=0.12 beta=1 uct_weight=2 rollout_steps=10 uct_max_trial_length=100 \
#   --algo-override threshold=1 \
#   --output "${OUTFILE}"

# run_exp ${PYTHON_BIN} "${ENTRYPOINT}" \
#   --env pendulum \
#   --algo 11 \
#   --trials 30 \
#   --pw-trials 30 \
#   --time 150 \
#   --max-workers 4 \
#   --override B=5 C=1 alpha=0.12 beta=1 uct_weight=2 rollout_steps=10 uct_max_trial_length=100 \
#   --algo-override threshold=4 \
#   --output "${OUTFILE}"

# run_exp ${PYTHON_BIN} "${ENTRYPOINT}" \
#   --env pendulum \
#   --algo 11 \
#   --trials 30 \
#   --pw-trials 40 \
#   --time 150 \
#   --max-workers 4 \
#   --override B=5 C=1 alpha=0.12 beta=1 uct_weight=2 rollout_steps=10 uct_max_trial_length=100 \
#   --algo-override threshold=5 \
#   --output "${OUTFILE}"





