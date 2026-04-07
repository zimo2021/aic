#
#  Copyright (C) 2026 Intrinsic Innovation LLC
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.
#

import json
import math
import random
from datetime import datetime
from pathlib import Path

from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    IncludeLaunchDescription,
    LogInfo,
    OpaqueFunction,
)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare


SCENE_METADATA_DIR = "/home/ustc/ws_aic/output/aic_scene"


# Cable type to slot type mapping
# Each cable type determines which target slot types are compatible
CABLE_SLOT_MAPPING = {
    "sfp_sc_cable": {
        "cable_type": "sfp_sc_cable",
        "compatible_slots": {
            "nic_card_mount": {
                "count": 5,  # 0-4
                "port_names": ["sfp_port_0", "sfp_port_1"],
                "translation_range": (-0.0215, 0.0234),
                "display_name": "NIC Card Mount",
            },
        },
        "description": "LC plug (held by gripper) -> SFP port on NIC Card Mount",
    },
    "sfp_sc_cable_reversed": {
        "cable_type": "sfp_sc_cable_reversed",
        "compatible_slots": {
            "sc_port": {
                "count": 2,  # sc_port_0, sc_port_1
                "port_names": ["sc_port"],
                "translation_range": (-0.055, 0.055),
                "display_name": "SC Port",
            },
        },
        "description": "LC plug (held by gripper) -> SC Port",
    },
}


# ============================================================================
# 5 FIXED BOARD POSITIONS AND ANGLES
# These positions are within the reachable workspace of the UR5e robot
# ============================================================================
FIXED_BOARD_POSITIONS = [
    # Position 1: Left-front, angled left
    {"x": 0.10, "y": -0.20, "z": 1.14, "roll": 0.0, "pitch": 0.0, "yaw": math.pi - 0.3},
    # Position 2: Center-front, straight
    {"x": 0.15, "y": -0.15, "z": 1.14, "roll": 0.0, "pitch": 0.0, "yaw": math.pi},
    # Position 3: Right-front, angled right
    {"x": 0.20, "y": -0.10, "z": 1.14, "roll": 0.0, "pitch": 0.0, "yaw": math.pi + 0.3},
    # Position 4: Left-back, angled left
    {"x": 0.12, "y": -0.22, "z": 1.14, "roll": 0.0, "pitch": 0.0, "yaw": math.pi - 0.4},
    # Position 5: Right-back, angled right
    {"x": 0.18, "y": -0.08, "z": 1.14, "roll": 0.0, "pitch": 0.0, "yaw": math.pi + 0.4},
]


# ============================================================================
# FIXED TARGET SLOT CONFIGURATION
# Target slot type and position are fixed (not randomized)
# ============================================================================
FIXED_TARGET_CONFIG = {
    "cable_type": "sfp_sc_cable",  # Fixed cable type
    "slot_type": "nic_card_mount",  # Fixed slot type
    "slot_index": 0,  # Fixed slot index (nic_card_mount_0)
    "port_name": "sfp_port_0",  # Fixed port name
    "slot_translation": 0.0,  # Fixed translation (center position)
}


def _generate_scene_filename() -> str:
    """Generate a unique scene filename with timestamp."""
    timestamp = datetime.now().strftime("scene_%Y%m%d_%H%M%S")
    return f"{timestamp}.json"


def _launch_setup(context, *args, **kwargs):
    seed_value = int(LaunchConfiguration("seed").perform(context))
    
    # Generate dynamic scene filename if using default directory
    scene_metadata_path_arg = LaunchConfiguration("scene_metadata_path").perform(context)
    if scene_metadata_path_arg == SCENE_METADATA_DIR:
        # Auto-generate unique filename with timestamp
        scene_dir = Path(SCENE_METADATA_DIR).expanduser()
        scene_filename = _generate_scene_filename()
        metadata_path = scene_dir / scene_filename
    else:
        metadata_path = Path(scene_metadata_path_arg).expanduser()
    ground_truth = LaunchConfiguration("ground_truth")
    launch_rviz = LaunchConfiguration("launch_rviz")
    start_aic_engine = LaunchConfiguration("start_aic_engine")
    start_zenoh_router = LaunchConfiguration("start_zenoh_router")

    rng = random.Random()
    if seed_value >= 0:
        rng.seed(seed_value)

    # ========================================================================
    # SELECT ONE OF THE 5 FIXED BOARD POSITIONS RANDOMLY
    # ========================================================================
    position_index = rng.randint(0, len(FIXED_BOARD_POSITIONS) - 1)
    selected_position = FIXED_BOARD_POSITIONS[position_index]
    
    board_pose = {
        "x": f"{selected_position['x']:.6f}",
        "y": f"{selected_position['y']:.6f}",
        "z": f"{selected_position['z']:.6f}",
        "roll": f"{selected_position['roll']:.6f}",
        "pitch": f"{selected_position['pitch']:.6f}",
        "yaw": f"{selected_position['yaw']:.6f}",
    }

    # ========================================================================
    # USE FIXED TARGET SLOT CONFIGURATION (NO RANDOMIZATION)
    # ========================================================================
    cable_type = FIXED_TARGET_CONFIG["cable_type"]
    slot_type = FIXED_TARGET_CONFIG["slot_type"]
    slot_index = FIXED_TARGET_CONFIG["slot_index"]
    target_port_name = FIXED_TARGET_CONFIG["port_name"]
    slot_translation = f"{FIXED_TARGET_CONFIG['slot_translation']:.6f}"

    # Build module name based on slot type
    if slot_type == "nic_card_mount":
        target_module_name = f"nic_card_mount_{slot_index}"
    elif slot_type in ["lc_mount_rail", "sfp_mount_rail", "sc_mount_rail"]:
        target_module_name = f"{slot_type}_{slot_index}"
    elif slot_type == "sc_port":
        target_module_name = f"sc_port_{slot_index}"
    else:
        target_module_name = f"{slot_type}_{slot_index}"

    scene_metadata = {
        "seed": seed_value,
        "position_index": position_index,  # Which of the 5 fixed positions was selected
        "cable_type": cable_type,
        "board_pose": {k: float(v) for k, v in board_pose.items()},
        "target_slot_type": slot_type,
        "target_module_name": target_module_name,
        "target_port_name": target_port_name,
        "target_slot_index": slot_index,
        "slot_translation": float(slot_translation),
        "slot_pose": {
            "translation": float(slot_translation),
            "roll": 0.0,
            "pitch": 0.0,
            "yaw": 0.0,
        },
        "notes": {
            "placement": "fixed_5_positions",
            "position_description": f"Position {position_index + 1} of 5 fixed positions",
            "reason": "Board position is randomly selected from 5 predefined positions for consistent data collection.",
            "cable_slot_matching": f"Cable type '{cable_type}' is fixed (not randomized).",
            "target_slot_alignment": f"Target slot type '{slot_type}' is fixed. Target slot pose is fixed for consistent data collection.",
            "fixed_positions": [
                {"index": i, "pose": pos} for i, pos in enumerate(FIXED_BOARD_POSITIONS)
            ],
        },
    }
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(scene_metadata, indent=2), encoding="utf-8")
    
    # Also create a "latest_scene.json" symlink/copy for easy access by teleop
    latest_scene_path = metadata_path.parent / "latest_scene.json"
    latest_scene_path.write_text(json.dumps(scene_metadata, indent=2), encoding="utf-8")

    bringup_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution(
                [FindPackageShare("aic_bringup"), "launch", "aic_gz_bringup.launch.py"]
            )
        ),
        launch_arguments={
            "ground_truth": ground_truth,
            "spawn_task_board": "false",
            "spawn_cable": "true",
            "attach_cable_to_gripper": "true",
            "cable_type": cable_type,
            "launch_rviz": launch_rviz,
            "start_aic_engine": start_aic_engine,
        }.items(),
    )

    zenoh_router = ExecuteProcess(
        cmd=["ros2", "run", "rmw_zenoh_cpp", "rmw_zenohd"],
        output="screen",
        condition=IfCondition(start_zenoh_router),
    )

    # Build spawn arguments based on slot type
    spawn_args = {
        "task_board_description_file": PathJoinSubstitution(
            [FindPackageShare("aic_description"), "urdf", "task_board.urdf.xacro"]
        ),
        "task_board_x": board_pose["x"],
        "task_board_y": board_pose["y"],
        "task_board_z": board_pose["z"],
        "task_board_roll": board_pose["roll"],
        "task_board_pitch": board_pose["pitch"],
        "task_board_yaw": board_pose["yaw"],
    }

    # Add slot-specific present and pose arguments
    if slot_type == "nic_card_mount":
        spawn_args[f"nic_card_mount_{slot_index}_present"] = "true"
        spawn_args[f"nic_card_mount_{slot_index}_translation"] = slot_translation
        spawn_args[f"nic_card_mount_{slot_index}_roll"] = "0.0"
        spawn_args[f"nic_card_mount_{slot_index}_pitch"] = "0.0"
        spawn_args[f"nic_card_mount_{slot_index}_yaw"] = "0.0"
    elif slot_type == "lc_mount_rail":
        spawn_args[f"lc_mount_rail_{slot_index}_present"] = "true"
        spawn_args[f"lc_mount_rail_{slot_index}_translation"] = slot_translation
        spawn_args[f"lc_mount_rail_{slot_index}_roll"] = "0.0"
        spawn_args[f"lc_mount_rail_{slot_index}_pitch"] = "0.0"
        spawn_args[f"lc_mount_rail_{slot_index}_yaw"] = "0.0"
    elif slot_type == "sfp_mount_rail":
        spawn_args[f"sfp_mount_rail_{slot_index}_present"] = "true"
        spawn_args[f"sfp_mount_rail_{slot_index}_translation"] = slot_translation
        spawn_args[f"sfp_mount_rail_{slot_index}_roll"] = "0.0"
        spawn_args[f"sfp_mount_rail_{slot_index}_pitch"] = "0.0"
        spawn_args[f"sfp_mount_rail_{slot_index}_yaw"] = "0.0"
    elif slot_type == "sc_mount_rail":
        spawn_args[f"sc_mount_rail_{slot_index}_present"] = "true"
        spawn_args[f"sc_mount_rail_{slot_index}_translation"] = slot_translation
        spawn_args[f"sc_mount_rail_{slot_index}_roll"] = "0.0"
        spawn_args[f"sc_mount_rail_{slot_index}_pitch"] = "0.0"
        spawn_args[f"sc_mount_rail_{slot_index}_yaw"] = "0.0"
    elif slot_type == "sc_port":
        spawn_args[f"sc_port_{slot_index}_present"] = "true"
        spawn_args[f"sc_port_{slot_index}_translation"] = slot_translation
        spawn_args[f"sc_port_{slot_index}_roll"] = "0.0"
        spawn_args[f"sc_port_{slot_index}_pitch"] = "0.0"
        spawn_args[f"sc_port_{slot_index}_yaw"] = "0.0"

    spawn_task_board_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution(
                [FindPackageShare("aic_bringup"), "launch", "spawn_task_board.launch.py"]
            )
        ),
        launch_arguments=spawn_args.items(),
    )

    return [
        LogInfo(msg="ACT data collection scene ready (5 fixed positions mode)."),
        LogInfo(
            msg=(
                f"Selected position {position_index + 1}/5: x={board_pose['x']}, y={board_pose['y']}, "
                f"yaw={board_pose['yaw']}"
            )
        ),
        LogInfo(
            msg=(
                f"Cable type: {cable_type} -> Target slot: type={slot_type}, module={target_module_name}, "
                f"port={target_port_name}, slot_index={slot_index} (FIXED)"
            )
        ),
        LogInfo(msg=f"Scene metadata written to: {metadata_path}"),
        LogInfo(
            msg=(
                "ACT collection options: "
                f"ground_truth={ground_truth.perform(context)}, "
                f"start_aic_engine={start_aic_engine.perform(context)}, "
                f"start_zenoh_router={start_zenoh_router.perform(context)}"
            )
        ),
        zenoh_router,
        bringup_launch,
        spawn_task_board_launch,
    ]


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "seed",
                default_value="-1",
                description="Random seed for reproducible ACT data collection scenes. Use -1 for nondeterministic randomization.",
            ),
            DeclareLaunchArgument(
                "scene_metadata_path",
                default_value=SCENE_METADATA_DIR,
                description="Directory where scene JSON metadata will be stored. A unique timestamped filename will be auto-generated.",
            ),
            DeclareLaunchArgument(
                "ground_truth",
                default_value="false",
                description=(
                    "Whether to publish ground-truth TF while collecting data. "
                    "Defaults to false to match the evaluation entrypoint workflow."
                ),
            ),
            DeclareLaunchArgument(
                "launch_rviz",
                default_value="true",
                description="Whether to launch RViz alongside Gazebo.",
            ),
            DeclareLaunchArgument(
                "start_aic_engine",
                default_value="true",
                description=(
                    "Whether to start aic_engine along with the ACT collection scene. "
                    "Defaults to true to match `/entrypoint.sh ground_truth:=false start_aic_engine:=true`."
                ),
            ),
            DeclareLaunchArgument(
                "start_zenoh_router",
                default_value="true",
                description=(
                    "Whether to start a local Zenoh router for this ACT collection launch. "
                    "Enabled by default so pixi teleop and the simulator join the same session."
                ),
            ),
            OpaqueFunction(function=_launch_setup),
        ]
    )
