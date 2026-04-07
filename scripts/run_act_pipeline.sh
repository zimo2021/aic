#!/usr/bin/env bash
set -euo pipefail

DISTROBOX_NAME="${DISTROBOX_NAME:-aic_eval}"
WORKSPACE_ROOT="${WORKSPACE_ROOT:-/home/ustc/ws_aic}"
REPO_ROOT="${REPO_ROOT:-${WORKSPACE_ROOT}/src/aic}"
SCENE_METADATA_PATH="${SCENE_METADATA_PATH:-${WORKSPACE_ROOT}/output/aic_scene/latest_scene.json}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-${WORKSPACE_ROOT}/output/train_act_9/checkpoints/last/pretrained_model}"
LOG_DIR="${LOG_DIR:-${WORKSPACE_ROOT}/output/act_pipeline_logs}"
LAUNCH_FILE="${LAUNCH_FILE:-${REPO_ROOT}/aic_bringup/launch/act_data_collection5.launch.py}"
POLICY_MODULE="${POLICY_MODULE:-aic_example_policies.ros.ActTargetFollower}"
PIX_PACKAGE_REINSTALL="${PIX_PACKAGE_REINSTALL:-ros-kilted-aic-example-policies}"

GROUND_TRUTH="${GROUND_TRUTH:-true}"
START_ZENOH_ROUTER="${START_ZENOH_ROUTER:-true}"
START_AIC_ENGINE="${START_AIC_ENGINE:-false}"
SEED="${SEED:--1}"
ACT_DEVICE="${ACT_DEVICE:-cpu}"
ACT_MOVE_ONLY="${ACT_MOVE_ONLY:-true}"
SCENE_WAIT_SEC="${SCENE_WAIT_SEC:-15}"
MODEL_WAIT_SEC="${MODEL_WAIT_SEC:-8}"
SKIP_PIXI_REINSTALL="${SKIP_PIXI_REINSTALL:-false}"
KEEP_ALIVE="${KEEP_ALIVE:-true}"

if [[ "${1:-}" != "--inside-distrobox" ]]; then
  if [[ -f "/.dockerenv" || -f "/run/.containerenv" || -n "${DISTROBOX_ENTER_PATH:-}" ]]; then
    set -- --inside-distrobox "$@"
  else
    export DBX_CONTAINER_MANAGER="${DBX_CONTAINER_MANAGER:-docker}"
    exec distrobox enter -r "${DISTROBOX_NAME}" -- bash -lc \
      "'${REPO_ROOT}/scripts/run_act_pipeline.sh' --inside-distrobox"
  fi
fi

mkdir -p "$(dirname "${SCENE_METADATA_PATH}")" "${LOG_DIR}"

set +u
source /ws_aic/install/setup.bash
set -u

export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_zenoh_cpp}"
export ZENOH_CONFIG_OVERRIDE="${ZENOH_CONFIG_OVERRIDE:-transport/shared_memory/enabled=false}"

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

echo "[1/5] Starting random scene inside distrobox..."
ros2 launch "${LAUNCH_FILE}" \
  seed:="${SEED}" \
  ground_truth:="${GROUND_TRUTH}" \
  scene_metadata_path:="${SCENE_METADATA_PATH}" \
  start_zenoh_router:="${START_ZENOH_ROUTER}" \
  start_aic_engine:="${START_AIC_ENGINE}" \
  > "${LOG_DIR}/scene.log" 2>&1 &
scene_pid=$!

echo "      scene log: ${LOG_DIR}/scene.log"
echo "      launch file: ${LAUNCH_FILE}"
echo "      scene seed: ${SEED}"
echo "      waiting ${SCENE_WAIT_SEC}s for scene startup..."
sleep "${SCENE_WAIT_SEC}"

if [[ ! -f "${SCENE_METADATA_PATH}" ]]; then
  echo "Scene metadata was not created: ${SCENE_METADATA_PATH}" >&2
  echo "Check scene log: ${LOG_DIR}/scene.log" >&2
  exit 1
fi

cd "${REPO_ROOT}"

if command -v pixi >/dev/null 2>&1; then
  if [[ "${SKIP_PIXI_REINSTALL}" != "true" ]]; then
    echo "[2/5] Reinstalling ${PIX_PACKAGE_REINSTALL} in pixi..."
    pixi reinstall "${PIX_PACKAGE_REINSTALL}"
  else
    echo "[2/5] Skipping pixi reinstall because SKIP_PIXI_REINSTALL=true"
  fi
else
  echo "pixi command not found inside distrobox. Please ensure pixi is available." >&2
  exit 1
fi

echo "[3/5] Starting aic_model with policy ${POLICY_MODULE}..."
pixi run ros2 run aic_model aic_model --ros-args \
  -p use_sim_time:=true \
  -p policy:="${POLICY_MODULE}" \
  -p act_checkpoint_path:="${CHECKPOINT_PATH}" \
  -p act_device:="${ACT_DEVICE}" \
  -p act_move_only:="${ACT_MOVE_ONLY}" \
  > "${LOG_DIR}/model.log" 2>&1 &
model_pid=$!

echo "      model log: ${LOG_DIR}/model.log"
echo "      waiting ${MODEL_WAIT_SEC}s for model startup..."
sleep "${MODEL_WAIT_SEC}"

echo "[4/5] Sending scene-derived task..."
pixi run ros2 run aic_example_policies run_scene_task --ros-args \
  -p scene_metadata_path:="${SCENE_METADATA_PATH}" \
  | tee "${LOG_DIR}/task_runner.log"

echo "[5/5] Pipeline finished."
echo "      scene log: ${LOG_DIR}/scene.log"
echo "      model log: ${LOG_DIR}/model.log"
echo "      task log:  ${LOG_DIR}/task_runner.log"
if [[ "${KEEP_ALIVE}" == "true" ]]; then
  echo "Keeping Gazebo/RViz/model alive for inspection."
  echo "Press Ctrl+C to stop background processes."
  wait
else
  echo "Stopping background processes..."
  cleanup
fi
