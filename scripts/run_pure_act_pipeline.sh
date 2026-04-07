#!/usr/bin/env bash
set -euo pipefail

POLICY_MODULE="aic_example_policies.ros.PureACTMoveOnly"
ACT_DEVICE="${ACT_DEVICE:-cpu}"
ACT_CHECKPOINT_PATH="${ACT_CHECKPOINT_PATH:-/home/ustc/ws_aic/output/train_act_9/checkpoints/last/pretrained_model}"

exec env \
  POLICY_MODULE="${POLICY_MODULE}" \
  ACT_DEVICE="${ACT_DEVICE}" \
  ACT_CHECKPOINT_PATH="${ACT_CHECKPOINT_PATH}" \
  /home/ustc/ws_aic/src/aic/scripts/run_act_pipeline.sh
