#!/usr/bin/env bash
set -u

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/root/miniconda3/bin/python}"
TRAINING_EPISODES="${TRAINING_EPISODES:-400}"
TRAINING_DEVICE="${TRAINING_DEVICE:-cpu}"
TRAINING_WORKERS="${TRAINING_WORKERS:-32}"
TRAINING_ENERGY_DEVICE="${TRAINING_ENERGY_DEVICE:-cpu}"
LOG_DIR="${PROJECT_DIR}/out/logs"
mkdir -p "${LOG_DIR}"

cd "${PROJECT_DIR}" || exit 1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MPLBACKEND="${MPLBACKEND:-Agg}"

while true; do
    printf 'auto_resume_start %s\n' "$(date -Is)" >> "${LOG_DIR}/auto_resume_status.log"
    "${PYTHON_BIN}" -u main.py \
        --train-rolling "${TRAINING_EPISODES}" \
        --training-device "${TRAINING_DEVICE}" \
        --training-workers "${TRAINING_WORKERS}" \
        --training-energy-device "${TRAINING_ENERGY_DEVICE}" \
        --resume >> "${LOG_DIR}/auto_resume_console.log" 2>&1
    exit_code=$?
    printf 'auto_resume_exit %s %s\n' "${exit_code}" "$(date -Is)" >> "${LOG_DIR}/auto_resume_status.log"
    if [ "${exit_code}" -eq 0 ]; then
        touch "${LOG_DIR}/training_complete.txt"
        exit 0
    fi
    sleep 10
done
