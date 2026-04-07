#!/usr/bin/env bash
set -euo pipefail

WORKSPACE_ROOT="/home/ustc/ws_aic"
REPO_ROOT="${WORKSPACE_ROOT}/src/aic"
SCENE_METADATA_PATH="${WORKSPACE_ROOT}/output/aic_scene/latest_scene.json"
CHECKPOINT_PATH="${WORKSPACE_ROOT}/output/train_act_9/checkpoints/last/pretrained_model"
LAUNCH_FILE="${REPO_ROOT}/aic_bringup/launch/act_data_collection5.launch.py"

DBX_CONTAINER_MANAGER="${DBX_CONTAINER_MANAGER:-docker}"
DISTROBOX_NAME="${DISTROBOX_NAME:-aic_eval}"
GROUND_TRUTH="${GROUND_TRUTH:-true}"
START_ZENOH_ROUTER="${START_ZENOH_ROUTER:-true}"
START_AIC_ENGINE="${START_AIC_ENGINE:-false}"
SCENE_WAIT_SEC="${SCENE_WAIT_SEC:-12}"
MODEL_WAIT_SEC="${MODEL_WAIT_SEC:-8}"
SKIP_PIXI_REINSTALL="${SKIP_PIXI_REINSTALL:-false}"

scene_pid=""
model_pid=""

cleanup() {
  if [[ -n "${model_pid}" ]] && kill -0 "${model_pid}" 2>/dev/null; then
    kill "${model_pid}" 2>/dev/null || true
  fi
  if [[ -n "${scene_pid}" ]] && kill -0 "${scene_pid}" 2>/dev/null; then
    kill "${scene_pid}" 2>/dev/null || true
  fi
}

trap cleanup EXIT INT TERM

echo "[1/5] Ensuring scene metadata directory exists..."
mkdir -p "$(dirname "${SCENE_METADATA_PATH}")"

echo "[2/5] Starting random scene in distrobox '${DISTROBOX_NAME}'..."
export DBX_CONTAINER_MANAGER
distrobox enter -r "${DISTROBOX_NAME}" -- bash -lc "
  set -euo pipefail
  source /ws_aic/install/setup.bash
  ros2 launch '${LAUNCH_FILE}' \
    ground_truth:='${GROUND_TRUTH}' \
    scene_metadata_path:='${SCENE_METADATA_PATH}' \
    start_zenoh_router:='${START_ZENOH_ROUTER}' \
    start_aic_engine:='${START_AIC_ENGINE}'
" &
scene_pid=$!

echo "    Waiting ${SCENE_WAIT_SEC}s for Gazebo/TF/scene metadata..."
sleep "${SCENE_WAIT_SEC}"

if [[ ! -f "${SCENE_METADATA_PATH}" ]]; then
  echo "Scene metadata was not created: ${SCENE_METADATA_PATH}" >&2
  exit 1
fi

cd "${REPO_ROOT}"

if [[ "${SKIP_PIXI_REINSTALL}" != "true" ]]; then
  echo "[3/5] Reinstalling updated Pixi package..."
  pixi reinstall ros-kilted-aic-example-policies
else
  echo "[3/5] Skipping Pixi reinstall because SKIP_PIXI_REINSTALL=true"
fi

echo "[4/5] Starting aic_model with ActTargetFollower..."
pixi run ros2 run aic_model aic_model --ros-args \
  -p use_sim_time:=true \
  -p policy:=aic_example_policies.ros.ActTargetFollower \
  -p act_checkpoint_path:="${CHECKPOINT_PATH}" &
model_pid=$!

echo "    Waiting ${MODEL_WAIT_SEC}s for aic_model to initialize..."
sleep "${MODEL_WAIT_SEC}"

echo "[5/5] Sending scene-derived task..."
pixi run ros2 run aic_example_policies run_scene_task --ros-args \
  -p scene_metadata_path:="${SCENE_METADATA_PATH}"

echo "Task runner exited. Scene and model processes are still attached to this script."
echo "Press Ctrl+C to stop them."
wait
