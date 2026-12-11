#!/usr/bin/env bash
set -eu

PROJECT_DIR="/root/autodl-tmp/UAV-UGV-energy/2.0"

for attempt in $(seq 1 60); do
    if [ -f "${PROJECT_DIR}/run_training_auto_resume.sh" ]; then
        break
    fi
    sleep 5
done

if [ ! -f "${PROJECT_DIR}/run_training_auto_resume.sh" ]; then
    exit 1
fi

if screen -ls | grep -q 'uav-ugv-auto'; then
    :
else
    screen -dmS uav-ugv-auto bash -lc \
        "cd '${PROJECT_DIR}' && TRAINING_EPISODES=400 TRAINING_DEVICE=cpu TRAINING_WORKERS=32 TRAINING_ENERGY_DEVICE=cpu ./run_training_auto_resume.sh"
fi

if ! screen -ls | grep -q 'uav-ugv-finalize'; then
    screen -dmS uav-ugv-finalize bash -lc "cd '${PROJECT_DIR}' && ./finalize_training.sh"
fi
