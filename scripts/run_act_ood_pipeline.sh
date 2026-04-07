#!/usr/bin/env bash
set -euo pipefail

LAUNCH_FILE="${LAUNCH_FILE:-/home/ustc/ws_aic/src/aic/aic_bringup/launch/act_data_collection_ood.launch.py}"

exec env \
  LAUNCH_FILE="${LAUNCH_FILE}" \
  /home/ustc/ws_aic/src/aic/scripts/run_act_pipeline.sh
