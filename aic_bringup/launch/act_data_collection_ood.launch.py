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

OOD_BOARD_POSE = {
    "x": 0.23,
    "y": 0.18,
    "z": 1.14,
    "roll": 0.0,
    "pitch": 0.0,
    "yaw": math.pi - 0.15,
}

FIXED_TARGET_CONFIG = {
    "cable_type": "sfp_sc_cable",
    "slot_type": "nic_card_mount",
    "slot_index": 0,
    "port_name": "sfp_port_0",
    "slot_translation": 0.0,
}


def _generate_scene_filename() -> str:
    timestamp = datetime.now().strftime("scene_ood_%Y%m%d_%H%M%S")
    return f"{timestamp}.json"


def _launch_setup(context, *args, **kwargs):
    scene_metadata_path_arg = LaunchConfiguration("scene_metadata_path").perform(context)
    if scene_metadata_path_arg == SCENE_METADATA_DIR:
        scene_dir = Path(SCENE_METADATA_DIR).expanduser()
        metadata_path = scene_dir / _generate_scene_filename()
    else:
        metadata_path = Path(scene_metadata_path_arg).expanduser()

    ground_truth = LaunchConfiguration("ground_truth")
    launch_rviz = LaunchConfiguration("launch_rviz")
    start_aic_engine = LaunchConfiguration("start_aic_engine")
    start_zenoh_router = LaunchConfiguration("start_zenoh_router")

    board_pose = {
        "x": f"{float(LaunchConfiguration('task_board_x').perform(context)):.6f}",
        "y": f"{float(LaunchConfiguration('task_board_y').perform(context)):.6f}",
        "z": f"{float(LaunchConfiguration('task_board_z').perform(context)):.6f}",
        "roll": f"{float(LaunchConfiguration('task_board_roll').perform(context)):.6f}",
        "pitch": f"{float(LaunchConfiguration('task_board_pitch').perform(context)):.6f}",
        "yaw": f"{float(LaunchConfiguration('task_board_yaw').perform(context)):.6f}",
    }

    cable_type = FIXED_TARGET_CONFIG["cable_type"]
    slot_type = FIXED_TARGET_CONFIG["slot_type"]
    slot_index = FIXED_TARGET_CONFIG["slot_index"]
    target_port_name = FIXED_TARGET_CONFIG["port_name"]
    slot_translation = f"{FIXED_TARGET_CONFIG['slot_translation']:.6f}"
    target_module_name = f"nic_card_mount_{slot_index}"

    scene_metadata = {
        "seed": None,
        "position_index": None,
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
            "placement": "ood_fixed_pose",
            "position_description": "Single fixed board pose outside the 5 training positions.",
            "reason": "Used to probe ACT generalization to an unseen board pose.",
            "cable_slot_matching": f"Cable type '{cable_type}' is fixed (not randomized).",
            "target_slot_alignment": f"Target slot type '{slot_type}' is fixed for evaluation.",
        },
    }
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(scene_metadata, indent=2), encoding="utf-8")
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
        "nic_card_mount_0_present": "true",
        "nic_card_mount_0_translation": slot_translation,
        "nic_card_mount_0_roll": "0.0",
        "nic_card_mount_0_pitch": "0.0",
        "nic_card_mount_0_yaw": "0.0",
    }

    spawn_task_board_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution(
                [FindPackageShare("aic_bringup"), "launch", "spawn_task_board.launch.py"]
            )
        ),
        launch_arguments=spawn_args.items(),
    )

    return [
        LogInfo(msg="ACT OOD generalization scene ready."),
        LogInfo(
            msg=(
                f"OOD board pose: x={board_pose['x']}, y={board_pose['y']}, "
                f"z={board_pose['z']}, yaw={board_pose['yaw']}"
            )
        ),
        LogInfo(
            msg=(
                f"Cable type: {cable_type} -> Target slot: type={slot_type}, module={target_module_name}, "
                f"port={target_port_name}, slot_index={slot_index} (FIXED)"
            )
        ),
        LogInfo(msg=f"Scene metadata written to: {metadata_path}"),
        zenoh_router,
        bringup_launch,
        spawn_task_board_launch,
    ]


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "scene_metadata_path",
                default_value=SCENE_METADATA_DIR,
                description="Directory where scene JSON metadata will be stored. A unique timestamped filename will be auto-generated.",
            ),
            DeclareLaunchArgument(
                "ground_truth",
                default_value="false",
                description="Whether to publish ground-truth TF while collecting data.",
            ),
            DeclareLaunchArgument(
                "launch_rviz",
                default_value="true",
                description="Whether to launch RViz alongside Gazebo.",
            ),
            DeclareLaunchArgument(
                "start_aic_engine",
                default_value="true",
                description="Whether to start aic_engine along with the scene.",
            ),
            DeclareLaunchArgument(
                "start_zenoh_router",
                default_value="true",
                description="Whether to start a local Zenoh router for this launch.",
            ),
            DeclareLaunchArgument(
                "task_board_x",
                default_value=f"{OOD_BOARD_POSE['x']:.6f}",
                description="OOD board x position in world frame.",
            ),
            DeclareLaunchArgument(
                "task_board_y",
                default_value=f"{OOD_BOARD_POSE['y']:.6f}",
                description="OOD board y position in world frame.",
            ),
            DeclareLaunchArgument(
                "task_board_z",
                default_value=f"{OOD_BOARD_POSE['z']:.6f}",
                description="OOD board z position in world frame.",
            ),
            DeclareLaunchArgument(
                "task_board_roll",
                default_value=f"{OOD_BOARD_POSE['roll']:.6f}",
                description="OOD board roll in world frame.",
            ),
            DeclareLaunchArgument(
                "task_board_pitch",
                default_value=f"{OOD_BOARD_POSE['pitch']:.6f}",
                description="OOD board pitch in world frame.",
            ),
            DeclareLaunchArgument(
                "task_board_yaw",
                default_value=f"{OOD_BOARD_POSE['yaw']:.6f}",
                description="OOD board yaw in world frame.",
            ),
            OpaqueFunction(function=_launch_setup),
        ]
    )
