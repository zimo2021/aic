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
import time
import warnings
from pathlib import Path

import cv2
import draccus
import numpy as np
import torch
from aic_model.policy import (
    GetObservationCallback,
    MoveRobotCallback,
    Policy,
    SendFeedbackCallback,
)
from aic_model_interfaces.msg import Observation
from aic_task_interfaces.msg import Task
from geometry_msgs.msg import Point, Pose, Quaternion, Transform
from geometry_msgs.msg import Twist, Vector3, Wrench
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.time import Time
from safetensors.torch import load_file
from tf2_ros import TransformException
from transforms3d._gohlketransforms import quaternion_multiply

from aic_control_interfaces.msg import MotionUpdate, TrajectoryGenerationMode
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy


class ActTargetFollower(Policy):
    """Run a local ACT checkpoint and bias it toward the random-scene target port."""

    def __init__(self, parent_node: Node):
        super().__init__(parent_node)
        self._declare_parameter("act_device", "auto")
        self.device = self._select_device()

        self._declare_parameter(
            "act_checkpoint_path",
            "/home/ustc/ws_aic/output/train_act_9/checkpoints/last/pretrained_model",
        )
        self._declare_parameter("act_runtime_sec", 45.0)
        self._declare_parameter("act_control_period_sec", 0.10)
        self._declare_parameter("act_wait_for_target_tf_sec", 10.0)
        self._declare_parameter("act_prediction_correction_gain", 0.35)
        self._declare_parameter("act_max_target_correction_m", 0.04)
        self._declare_parameter("act_approach_height_m", 0.08)
        self._declare_parameter("act_insert_height_m", 0.005)
        self._declare_parameter("act_descend_xy_threshold_m", 0.03)
        self._declare_parameter("act_success_distance_m", 0.02)
        self._declare_parameter("act_require_target_tf", True)
        self._declare_parameter("act_move_only", True)
        self._declare_parameter(
            "act_scene_metadata_path",
            "/home/ustc/ws_aic/output/aic_scene/latest_scene.json",
        )
        self._declare_parameter("act_use_scene_target", True)
        self._declare_parameter("act_scene_target_blend", 0.65)
        self._declare_parameter("act_scene_target_max_step_m", 0.12)
        self._declare_parameter("act_delta_scale", 1.0)
        self._declare_parameter("act_delta_max_step_m", 0.03)
        self._declare_parameter("act_use_model_z", False)
        self._declare_parameter("act_z_step_m", 0.01)
        self._declare_parameter("act_control_z", False)
        self._declare_parameter("act_use_velocity_control", True)
        self._declare_parameter("act_xy_velocity_gain", 2.0)
        self._declare_parameter("act_xy_velocity_limit", 0.05)
        self._declare_parameter("act_enable_staged_descent", True)
        self._declare_parameter("act_xy_align_threshold_m", 0.02)
        self._declare_parameter("act_descent_step_m", 0.004)
        self._declare_parameter("act_target_z_offset_m", 0.0)
        self._declare_parameter("act_hover_above_target_m", 0.05)
        self._declare_parameter("act_descent_velocity_mps", 0.003)
        self._declare_parameter("act_hover_stop_xy_threshold_m", 0.01)
        self._declare_parameter("act_hover_stop_z_tolerance_m", 0.01)

        checkpoint_path = Path(
            self._parent_node.get_parameter("act_checkpoint_path")
            .get_parameter_value()
            .string_value
        ).expanduser()
        self.runtime_sec = (
            self._parent_node.get_parameter("act_runtime_sec")
            .get_parameter_value()
            .double_value
        )
        self.control_period_sec = (
            self._parent_node.get_parameter("act_control_period_sec")
            .get_parameter_value()
            .double_value
        )
        self.wait_for_target_tf_sec = (
            self._parent_node.get_parameter("act_wait_for_target_tf_sec")
            .get_parameter_value()
            .double_value
        )
        self.prediction_correction_gain = (
            self._parent_node.get_parameter("act_prediction_correction_gain")
            .get_parameter_value()
            .double_value
        )
        self.max_target_correction_m = (
            self._parent_node.get_parameter("act_max_target_correction_m")
            .get_parameter_value()
            .double_value
        )
        self.approach_height_m = (
            self._parent_node.get_parameter("act_approach_height_m")
            .get_parameter_value()
            .double_value
        )
        self.insert_height_m = (
            self._parent_node.get_parameter("act_insert_height_m")
            .get_parameter_value()
            .double_value
        )
        self.descend_xy_threshold_m = (
            self._parent_node.get_parameter("act_descend_xy_threshold_m")
            .get_parameter_value()
            .double_value
        )
        self.success_distance_m = (
            self._parent_node.get_parameter("act_success_distance_m")
            .get_parameter_value()
            .double_value
        )
        self.require_target_tf = (
            self._parent_node.get_parameter("act_require_target_tf")
            .get_parameter_value()
            .bool_value
        )
        self.move_only = (
            self._parent_node.get_parameter("act_move_only")
            .get_parameter_value()
            .bool_value
        )
        self.scene_metadata_path = Path(
            self._parent_node.get_parameter("act_scene_metadata_path")
            .get_parameter_value()
            .string_value
        ).expanduser()
        self.use_scene_target = (
            self._parent_node.get_parameter("act_use_scene_target")
            .get_parameter_value()
            .bool_value
        )
        self.scene_target_blend = (
            self._parent_node.get_parameter("act_scene_target_blend")
            .get_parameter_value()
            .double_value
        )
        self.scene_target_max_step_m = (
            self._parent_node.get_parameter("act_scene_target_max_step_m")
            .get_parameter_value()
            .double_value
        )
        self.delta_scale = (
            self._parent_node.get_parameter("act_delta_scale")
            .get_parameter_value()
            .double_value
        )
        self.delta_max_step_m = (
            self._parent_node.get_parameter("act_delta_max_step_m")
            .get_parameter_value()
            .double_value
        )
        self.use_model_z = (
            self._parent_node.get_parameter("act_use_model_z")
            .get_parameter_value()
            .bool_value
        )
        self.z_step_m = (
            self._parent_node.get_parameter("act_z_step_m")
            .get_parameter_value()
            .double_value
        )
        self.control_z = (
            self._parent_node.get_parameter("act_control_z")
            .get_parameter_value()
            .bool_value
        )
        self.use_velocity_control = (
            self._parent_node.get_parameter("act_use_velocity_control")
            .get_parameter_value()
            .bool_value
        )
        self.xy_velocity_gain = (
            self._parent_node.get_parameter("act_xy_velocity_gain")
            .get_parameter_value()
            .double_value
        )
        self.xy_velocity_limit = (
            self._parent_node.get_parameter("act_xy_velocity_limit")
            .get_parameter_value()
            .double_value
        )
        self.enable_staged_descent = (
            self._parent_node.get_parameter("act_enable_staged_descent")
            .get_parameter_value()
            .bool_value
        )
        self.xy_align_threshold_m = (
            self._parent_node.get_parameter("act_xy_align_threshold_m")
            .get_parameter_value()
            .double_value
        )
        self.descent_step_m = (
            self._parent_node.get_parameter("act_descent_step_m")
            .get_parameter_value()
            .double_value
        )
        self.target_z_offset_m = (
            self._parent_node.get_parameter("act_target_z_offset_m")
            .get_parameter_value()
            .double_value
        )
        self.hover_above_target_m = (
            self._parent_node.get_parameter("act_hover_above_target_m")
            .get_parameter_value()
            .double_value
        )
        self.descent_velocity_mps = (
            self._parent_node.get_parameter("act_descent_velocity_mps")
            .get_parameter_value()
            .double_value
        )
        self.hover_stop_xy_threshold_m = (
            self._parent_node.get_parameter("act_hover_stop_xy_threshold_m")
            .get_parameter_value()
            .double_value
        )
        self.hover_stop_z_tolerance_m = (
            self._parent_node.get_parameter("act_hover_stop_z_tolerance_m")
            .get_parameter_value()
            .double_value
        )

        self._load_checkpoint(checkpoint_path)

    def _declare_parameter(self, name: str, default_value):
        if not self._parent_node.has_parameter(name):
            self._parent_node.declare_parameter(name, default_value)

    def _select_device(self) -> torch.device:
        requested_device = (
            self._parent_node.get_parameter("act_device")
            .get_parameter_value()
            .string_value
        )
        if requested_device in ("cpu", "cuda"):
            return torch.device(requested_device)

        if not torch.cuda.is_available():
            return torch.device("cpu")

        try:
            major, minor = torch.cuda.get_device_capability()
            supported_arches = set(torch.cuda.get_arch_list())
            current_arch = f"sm_{major}{minor}"
            if current_arch not in supported_arches:
                self.get_logger().warn(
                    "Current GPU architecture is not supported by this PyTorch build. "
                    f"Falling back to CPU. gpu_arch={current_arch} supported={sorted(supported_arches)}"
                )
                return torch.device("cpu")
        except Exception as exc:
            self.get_logger().warn(
                f"Unable to validate CUDA architecture ({exc}). Falling back to CPU."
            )
            return torch.device("cpu")

        return torch.device("cuda")

    def _load_checkpoint(self, checkpoint_path: Path) -> None:
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint path does not exist: {checkpoint_path}")

        with open(checkpoint_path / "config.json", "r", encoding="utf-8") as file_obj:
            config_dict = json.load(file_obj)
        config_dict.pop("type", None)
        config_dict["device"] = str(self.device)
        config_dict["pretrained_backbone_weights"] = None
        config = draccus.decode(ACTConfig, config_dict)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.policy = ACTPolicy(config)
        self.policy.load_state_dict(load_file(checkpoint_path / "model.safetensors"))
        self.policy.eval()
        self.policy.to(self.device)

        pre_stats = load_file(
            checkpoint_path / "policy_preprocessor_step_3_normalizer_processor.safetensors"
        )
        post_stats = load_file(
            checkpoint_path
            / "policy_postprocessor_step_0_unnormalizer_processor.safetensors"
        )

        self.state_mean = pre_stats["observation.state.mean"].to(self.device).view(1, -1)
        self.state_std = pre_stats["observation.state.std"].to(self.device).view(1, -1)
        self.action_mean = post_stats["action.mean"].to(self.device).view(1, -1)
        self.action_std = post_stats["action.std"].to(self.device).view(1, -1)

        self.image_stats = {}
        for camera_name in ("left", "center", "right"):
            prefix = f"observation.images.{camera_name}"
            self.image_stats[camera_name] = {
                "mean": pre_stats[f"{prefix}.mean"].to(self.device).view(1, 3, 1, 1),
                "std": pre_stats[f"{prefix}.std"].to(self.device).view(1, 3, 1, 1),
            }

        image_shapes = config.input_features
        self.expected_image_shapes = {
            "left": tuple(image_shapes["observation.images.left"].shape),
            "center": tuple(image_shapes["observation.images.center"].shape),
            "right": tuple(image_shapes["observation.images.right"].shape),
        }
        self.state_dim = config.input_features["observation.state"].shape[0]
        self.action_dim = config.output_features["action"].shape[0]

        self.get_logger().info(
            f"Loaded local ACT checkpoint from {checkpoint_path} on {self.device}. "
            f"state_dim={self.state_dim}, action_dim={self.action_dim}"
        )

    def _wait_for_tf(
        self, target_frame: str, source_frame: str, timeout_sec: float
    ) -> bool:
        self.get_logger().info(
            f"Waiting for TF {source_frame} -> {target_frame} (timeout={timeout_sec:.1f}s)"
        )
        start_wall_time = time.monotonic()
        next_log_time = start_wall_time + 1.0
        while (time.monotonic() - start_wall_time) < timeout_sec:
            try:
                self._parent_node._tf_buffer.lookup_transform(
                    target_frame, source_frame, Time()
                )
                self.get_logger().info(
                    f"TF ready: {source_frame} -> {target_frame}"
                )
                return True
            except TransformException:
                if time.monotonic() >= next_log_time:
                    self.get_logger().info(
                        f"Still waiting for TF {source_frame} -> {target_frame}"
                    )
                    next_log_time = time.monotonic() + 1.0
                time.sleep(0.1)
        self.get_logger().warn(
            f"Timed out waiting for TF {source_frame} -> {target_frame} after {timeout_sec:.1f}s"
        )
        return False

    def _lookup_transform(self, target_frame: str, source_frame: str):
        return self._parent_node._tf_buffer.lookup_transform(
            target_frame, source_frame, Time()
        )

    def _img_to_tensor(self, image_msg, camera_name: str) -> torch.Tensor:
        image_np = np.frombuffer(image_msg.data, dtype=np.uint8).reshape(
            image_msg.height, image_msg.width, 3
        )
        _, expected_h, expected_w = self.expected_image_shapes[camera_name]
        if image_np.shape[0] != expected_h or image_np.shape[1] != expected_w:
            image_np = cv2.resize(
                image_np, (expected_w, expected_h), interpolation=cv2.INTER_AREA
            )

        tensor = (
            torch.from_numpy(image_np)
            .permute(2, 0, 1)
            .float()
            .div(255.0)
            .unsqueeze(0)
            .to(self.device)
        )
        return (
            tensor - self.image_stats[camera_name]["mean"]
        ) / self.image_stats[camera_name]["std"]

    def _build_state_vector(self, obs_msg: Observation) -> np.ndarray:
        tcp_pose = obs_msg.controller_state.tcp_pose
        ref_pose = obs_msg.controller_state.reference_tcp_pose

        state_values = np.array(
            [
                tcp_pose.position.x,
                tcp_pose.position.y,
                tcp_pose.position.z,
                tcp_pose.orientation.x,
                tcp_pose.orientation.y,
                tcp_pose.orientation.z,
                tcp_pose.orientation.w,
                ref_pose.position.x,
                ref_pose.position.y,
                ref_pose.position.z,
                ref_pose.orientation.x,
                ref_pose.orientation.y,
                ref_pose.orientation.z,
                ref_pose.orientation.w,
                obs_msg.controller_state.tcp_error[0],
                obs_msg.controller_state.tcp_error[1],
                obs_msg.controller_state.tcp_error[2],
                obs_msg.joint_states.position[0],
                obs_msg.joint_states.position[1],
                obs_msg.joint_states.position[2],
                obs_msg.joint_states.position[3],
                obs_msg.joint_states.position[4],
                obs_msg.joint_states.position[5],
                obs_msg.joint_states.position[6],
            ],
            dtype=np.float32,
        )

        if state_values.shape[0] != self.state_dim:
            adjusted = np.zeros((self.state_dim,), dtype=np.float32)
            copy_count = min(self.state_dim, state_values.shape[0])
            adjusted[:copy_count] = state_values[:copy_count]
            state_values = adjusted
            self.get_logger().warn(
                f"Adjusted state vector to match checkpoint dimension {self.state_dim}."
            )

        return state_values

    def _prepare_observations(self, obs_msg: Observation) -> dict[str, torch.Tensor]:
        state_np = self._build_state_vector(obs_msg)
        state_tensor = (
            torch.from_numpy(state_np).float().unsqueeze(0).to(self.device)
        )

        return {
            "observation.images.left": self._img_to_tensor(obs_msg.left_image, "left"),
            "observation.images.center": self._img_to_tensor(
                obs_msg.center_image, "center"
            ),
            "observation.images.right": self._img_to_tensor(
                obs_msg.right_image, "right"
            ),
            "observation.state": (state_tensor - self.state_mean) / self.state_std,
        }

    def _predict_action_xyz(self, obs_msg: Observation) -> np.ndarray:
        with torch.inference_mode():
            normalized_action = self.policy.select_action(
                self._prepare_observations(obs_msg)
            )
        action_tensor = normalized_action * self.action_std + self.action_mean
        action_xyz = action_tensor[0].detach().cpu().numpy().astype(np.float64)
        if action_xyz.shape[0] != self.action_dim:
            raise RuntimeError(
                f"Expected {self.action_dim} action dims but got {action_xyz.shape[0]}"
            )
        return action_xyz

    def _compute_gripper_target_orientation(
        self, port_transform: Transform, plug_transform: Transform, gripper_transform: Transform
    ) -> Quaternion:
        q_port = (
            port_transform.rotation.w,
            port_transform.rotation.x,
            port_transform.rotation.y,
            port_transform.rotation.z,
        )
        q_plug = (
            plug_transform.rotation.w,
            plug_transform.rotation.x,
            plug_transform.rotation.y,
            plug_transform.rotation.z,
        )
        q_plug_inv = (-q_plug[0], q_plug[1], q_plug[2], q_plug[3])
        q_diff = quaternion_multiply(q_port, q_plug_inv)

        q_gripper = (
            gripper_transform.rotation.w,
            gripper_transform.rotation.x,
            gripper_transform.rotation.y,
            gripper_transform.rotation.z,
        )
        q_gripper_target = quaternion_multiply(q_diff, q_gripper)
        return Quaternion(
            w=q_gripper_target[0],
            x=q_gripper_target[1],
            y=q_gripper_target[2],
            z=q_gripper_target[3],
        )

    def _clip_vector(self, vector: np.ndarray, max_norm: float) -> np.ndarray:
        norm = np.linalg.norm(vector)
        if norm <= max_norm or norm <= 1e-9:
            return vector
        return vector * (max_norm / norm)

    def _set_cartesian_twist_target(
        self, move_robot: MoveRobotCallback, linear_xyz: np.ndarray, frame_id: str = "base_link"
    ) -> None:
        motion_update = MotionUpdate()
        motion_update.header.frame_id = frame_id
        motion_update.header.stamp = self.get_clock().now().to_msg()
        motion_update.velocity = Twist(
            linear=Vector3(
                x=float(linear_xyz[0]),
                y=float(linear_xyz[1]),
                z=float(linear_xyz[2]),
            ),
            angular=Vector3(x=0.0, y=0.0, z=0.0),
        )
        motion_update.target_stiffness = np.diag(
            [85.0, 85.0, 85.0, 50.0, 50.0, 50.0]
        ).flatten()
        motion_update.target_damping = np.diag(
            [75.0, 75.0, 75.0, 20.0, 20.0, 20.0]
        ).flatten()
        motion_update.feedforward_wrench_at_tip = Wrench(
            force=Vector3(x=0.0, y=0.0, z=0.0),
            torque=Vector3(x=0.0, y=0.0, z=0.0),
        )
        motion_update.wrench_feedback_gains_at_tip = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        motion_update.trajectory_generation_mode.mode = (
            TrajectoryGenerationMode.MODE_VELOCITY
        )
        move_robot(motion_update=motion_update)

    def _stop_robot(self, move_robot: MoveRobotCallback) -> None:
        self._set_cartesian_twist_target(
            move_robot=move_robot,
            linear_xyz=np.array([0.0, 0.0, 0.0], dtype=np.float64),
            frame_id="base_link",
        )

    @staticmethod
    def _rpy_to_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
        cr, sr = math.cos(roll), math.sin(roll)
        cp, sp = math.cos(pitch), math.sin(pitch)
        cy, sy = math.cos(yaw), math.sin(yaw)
        return np.array(
            [
                [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                [-sp, cp * sr, cp * cr],
            ],
            dtype=np.float64,
        )

    @classmethod
    def _make_transform(
        cls, translation: np.ndarray, roll: float, pitch: float, yaw: float
    ) -> np.ndarray:
        transform = np.eye(4, dtype=np.float64)
        transform[:3, :3] = cls._rpy_to_matrix(roll, pitch, yaw)
        transform[:3, 3] = translation
        return transform

    @staticmethod
    def _transform_point(transform: np.ndarray, point: np.ndarray) -> np.ndarray:
        hom = np.ones((4,), dtype=np.float64)
        hom[:3] = point
        return (transform @ hom)[:3]

    def _compute_scene_target_base_xyz(self) -> np.ndarray | None:
        if not self.scene_metadata_path.exists():
            self.get_logger().warn(
                f"Scene metadata file not found: {self.scene_metadata_path}"
            )
            return None

        with open(self.scene_metadata_path, "r", encoding="utf-8") as file_obj:
            scene = json.load(file_obj)

        if (
            scene.get("target_module_name") != "nic_card_mount_0"
            or scene.get("target_port_name") != "sfp_port_0"
        ):
            self.get_logger().warn(
                "Scene target approximation currently only supports nic_card_mount_0/sfp_port_0."
            )
            return None

        board_pose = scene["board_pose"]
        slot_translation = float(scene.get("slot_translation", 0.0))
        slot_pose = scene.get("slot_pose", {})

        board_tf = self._make_transform(
            np.array(
                [board_pose["x"], board_pose["y"], board_pose["z"]], dtype=np.float64
            ),
            float(board_pose.get("roll", 0.0)),
            float(board_pose.get("pitch", 0.0)),
            float(board_pose.get("yaw", 0.0)),
        )
        mount_tf = self._make_transform(
            np.array(
                [-0.081418 + slot_translation, -0.1745, 0.012], dtype=np.float64
            ),
            float(slot_pose.get("roll", 0.0)),
            float(slot_pose.get("pitch", 0.0)),
            float(slot_pose.get("yaw", 0.0)),
        )
        nic_card_tf = self._make_transform(
            np.array([-0.002, -0.01785, 0.0899], dtype=np.float64),
            -1.57,
            0.0,
            0.0,
        )
        sfp_port_tf = self._make_transform(
            np.array([0.01295, -0.031572, 0.00501], dtype=np.float64),
            4.69895,
            0.0,
            0.0,
        )
        entrance_tf = self._make_transform(
            np.array([0.0, 0.0, -0.0458], dtype=np.float64), 0.0, 0.0, 0.0
        )

        world_target_tf = board_tf @ mount_tf @ nic_card_tf @ sfp_port_tf @ entrance_tf
        world_target_xyz = world_target_tf[:3, 3]

        robot_base_tf = self._make_transform(
            np.array([-0.2, 0.2, 1.14], dtype=np.float64), 0.0, 0.0, -3.141
        )
        base_target_xyz = self._transform_point(
            np.linalg.inv(robot_base_tf), world_target_xyz
        )

        self.get_logger().info(
            "Scene-derived target in base frame: "
            f"({base_target_xyz[0]:.4f}, {base_target_xyz[1]:.4f}, {base_target_xyz[2]:.4f})"
        )
        return base_target_xyz

    def insert_cable(
        self,
        task: Task,
        get_observation: GetObservationCallback,
        move_robot: MoveRobotCallback,
        send_feedback: SendFeedbackCallback,
    ) -> bool:
        self.policy.reset()
        self.get_logger().info(f"ActTargetFollower.insert_cable() task: {task}")

        if self.move_only:
            self.get_logger().info(
                "Running in move-only mode: ignoring target-slot TF and using ACT output "
                "to command TCP positions directly."
            )
            return self._run_move_only(get_observation, move_robot, send_feedback)

        port_frame = f"task_board/{task.target_module_name}/{task.port_name}_link"
        plug_frame = f"{task.cable_name}/{task.plug_name}_link"
        gripper_frame = "gripper/tcp"

        frames_ready = all(
            [
                self._wait_for_tf("base_link", port_frame, self.wait_for_target_tf_sec),
                self._wait_for_tf("base_link", plug_frame, self.wait_for_target_tf_sec),
                self._wait_for_tf("base_link", gripper_frame, self.wait_for_target_tf_sec),
            ]
        )
        if not frames_ready and self.require_target_tf:
            self.get_logger().error(
                "Required target TF frames are unavailable. Relaunch with ground_truth:=true."
            )
            return False

        start_time = time.time()
        loop_count = 0
        while time.time() - start_time < self.runtime_sec:
            loop_count += 1
            loop_start = time.time()
            obs_msg = get_observation()
            if obs_msg is None:
                self.get_logger().info("Waiting for first observation...")
                time.sleep(0.1)
                continue

            self.get_logger().info(f"Control loop {loop_count}: observation received")

            inference_start = time.time()
            predicted_xyz = self._predict_action_xyz(obs_msg)
            self.get_logger().info(
                "Inference finished in "
                f"{time.time() - inference_start:.3f}s with predicted_xyz="
                f"({predicted_xyz[0]:.4f}, {predicted_xyz[1]:.4f}, {predicted_xyz[2]:.4f})"
            )

            current_pose = obs_msg.controller_state.tcp_pose
            command_position = np.array(predicted_xyz, dtype=np.float64)
            command_orientation = current_pose.orientation
            current_distance = math.inf
            xy_distance = math.inf

            try:
                port_tf = self._lookup_transform("base_link", port_frame).transform
                plug_tf = self._lookup_transform("base_link", plug_frame).transform
                gripper_tf = self._lookup_transform("base_link", gripper_frame).transform

                plug_tip_gripper_offset = np.array(
                    [
                        gripper_tf.translation.x - plug_tf.translation.x,
                        gripper_tf.translation.y - plug_tf.translation.y,
                        gripper_tf.translation.z - plug_tf.translation.z,
                    ],
                    dtype=np.float64,
                )

                port_xyz = np.array(
                    [
                        port_tf.translation.x,
                        port_tf.translation.y,
                        port_tf.translation.z,
                    ],
                    dtype=np.float64,
                )
                plug_xyz = np.array(
                    [
                        plug_tf.translation.x,
                        plug_tf.translation.y,
                        plug_tf.translation.z,
                    ],
                    dtype=np.float64,
                )

                current_distance = float(np.linalg.norm(port_xyz - plug_xyz))
                xy_distance = float(np.linalg.norm((port_xyz - plug_xyz)[:2]))
                desired_height = (
                    self.insert_height_m
                    if xy_distance < self.descend_xy_threshold_m
                    else self.approach_height_m
                )
                desired_gripper_xyz = (
                    port_xyz
                    + np.array([0.0, 0.0, desired_height], dtype=np.float64)
                    + plug_tip_gripper_offset
                )

                predicted_gripper_xyz = command_position + plug_tip_gripper_offset
                target_correction = desired_gripper_xyz - predicted_gripper_xyz
                target_correction = self._clip_vector(
                    target_correction, self.max_target_correction_m
                )
                command_position = (
                    predicted_gripper_xyz
                    + self.prediction_correction_gain * target_correction
                )
                command_orientation = self._compute_gripper_target_orientation(
                    port_tf, plug_tf, gripper_tf
                )
            except TransformException as exc:
                if self.require_target_tf:
                    self.get_logger().warn(f"TF lookup failed: {exc}")

            self.set_pose_target(
                move_robot=move_robot,
                pose=Pose(
                    position=Point(
                        x=float(command_position[0]),
                        y=float(command_position[1]),
                        z=float(command_position[2]),
                    ),
                    orientation=command_orientation,
                ),
            )

            send_feedback(
                f"distance={current_distance:.4f}m xy={xy_distance:.4f}m "
                f"pred=({predicted_xyz[0]:.4f}, {predicted_xyz[1]:.4f}, {predicted_xyz[2]:.4f})"
            )
            self.get_logger().info(
                f"Command pose=({command_position[0]:.4f}, {command_position[1]:.4f}, {command_position[2]:.4f}) "
                f"distance={current_distance:.4f} xy={xy_distance:.4f}"
            )

            if current_distance < self.success_distance_m:
                self.get_logger().info(
                    f"Reached target slot neighborhood: distance={current_distance:.4f}m"
                )
                return True

            elapsed = time.time() - loop_start
            sleep_sec = max(0.0, self.control_period_sec - elapsed)
            if sleep_sec > 0.0:
                time.sleep(sleep_sec)

        self.get_logger().warn("ACT target follower timed out before reaching target.")
        return False

    def _run_move_only(
        self,
        get_observation: GetObservationCallback,
        move_robot: MoveRobotCallback,
        send_feedback: SendFeedbackCallback,
    ) -> bool:
        start_time = time.time()
        loop_count = 0
        scene_target_xyz = (
            self._compute_scene_target_base_xyz() if self.use_scene_target else None
        )

        while time.time() - start_time < self.runtime_sec:
            loop_count += 1
            loop_start = time.time()
            obs_msg = get_observation()
            if obs_msg is None:
                self.get_logger().info("Waiting for first observation...")
                time.sleep(0.1)
                continue

            self.get_logger().info(f"Move-only loop {loop_count}: observation received")
            inference_start = time.time()
            predicted_xyz = self._predict_action_xyz(obs_msg)
            self.get_logger().info(
                "Inference finished in "
                f"{time.time() - inference_start:.3f}s with predicted_xyz="
                f"({predicted_xyz[0]:.4f}, {predicted_xyz[1]:.4f}, {predicted_xyz[2]:.4f})"
            )

            tcp_pose = obs_msg.controller_state.tcp_pose
            tcp_xyz = np.array(
                [tcp_pose.position.x, tcp_pose.position.y, tcp_pose.position.z],
                dtype=np.float64,
            )

            delta_xyz = self.delta_scale * predicted_xyz
            delta_xy = self._clip_vector(delta_xyz[:2], self.delta_max_step_m)
            command_xy = tcp_xyz[:2] + delta_xy
            command_z = tcp_xyz[2]

            if self.control_z and self.use_model_z:
                clipped_z = float(
                    np.clip(delta_xyz[2], -self.delta_max_step_m, self.delta_max_step_m)
                )
                command_z = tcp_xyz[2] + clipped_z

            if scene_target_xyz is not None:
                command_xy = command_xy + self.scene_target_blend * (
                    scene_target_xyz[:2] - command_xy
                )
                if self.control_z:
                    z_error = scene_target_xyz[2] - tcp_xyz[2]
                    command_z = tcp_xyz[2] + float(
                        np.clip(z_error, -self.z_step_m, self.z_step_m)
                    )

            command_xyz = np.array(
                [command_xy[0], command_xy[1], command_z], dtype=np.float64
            )
            xy_error_norm = float(np.linalg.norm(command_xyz[:2] - tcp_xyz[:2]))
            z_velocity = 0.0

            if (
                scene_target_xyz is not None
                and self.enable_staged_descent
                and xy_error_norm < self.xy_align_threshold_m
            ):
                desired_z = (
                    scene_target_xyz[2]
                    + self.target_z_offset_m
                    + self.hover_above_target_m
                )
                z_error = desired_z - tcp_xyz[2]
                if z_error < 0.0:
                    z_velocity = max(z_error, -self.descent_velocity_mps)
                command_xyz[2] = tcp_xyz[2] + float(
                    np.clip(z_error, -self.descent_step_m, self.descent_step_m)
                )

                hover_xy_error = float(np.linalg.norm(scene_target_xyz[:2] - tcp_xyz[:2]))
                hover_z_error = float(abs(desired_z - tcp_xyz[2]))
                if (
                    hover_xy_error < self.hover_stop_xy_threshold_m
                    and hover_z_error < self.hover_stop_z_tolerance_m
                ):
                    send_feedback(
                        f"hover_reached tcp=({tcp_xyz[0]:.4f}, {tcp_xyz[1]:.4f}, {tcp_xyz[2]:.4f}) "
                        f"target_hover_z={desired_z:.4f}"
                    )
                    self.get_logger().info(
                        "Reached hover pose above target slot. "
                        f"xy_error={hover_xy_error:.4f} z_error={hover_z_error:.4f}"
                    )
                    self._stop_robot(move_robot)
                    return True

            error = float(np.linalg.norm(command_xyz - tcp_xyz))
            xy_error = command_xyz[:2] - tcp_xyz[:2]
            xy_velocity = self.xy_velocity_gain * xy_error
            xy_velocity = self._clip_vector(xy_velocity, self.xy_velocity_limit)

            if self.use_velocity_control and not self.control_z:
                self._set_cartesian_twist_target(
                    move_robot=move_robot,
                    linear_xyz=np.array(
                        [xy_velocity[0], xy_velocity[1], z_velocity], dtype=np.float64
                    ),
                    frame_id="base_link",
                )
            else:
                self.set_pose_target(
                    move_robot=move_robot,
                    pose=Pose(
                        position=Point(
                            x=float(command_xyz[0]),
                            y=float(command_xyz[1]),
                            z=float(command_xyz[2]),
                        ),
                        orientation=tcp_pose.orientation,
                    ),
                )

            send_feedback(
                f"move_only tcp=({tcp_xyz[0]:.4f}, {tcp_xyz[1]:.4f}, {tcp_xyz[2]:.4f}) "
                f"target=({command_xyz[0]:.4f}, {command_xyz[1]:.4f}, {command_xyz[2]:.4f}) "
                f"error={error:.4f}"
            )
            self.get_logger().info(
                f"Delta xyz=({delta_xyz[0]:.4f}, {delta_xyz[1]:.4f}, {delta_xyz[2]:.4f}) "
                f"XY velocity=({xy_velocity[0]:.4f}, {xy_velocity[1]:.4f}) "
                f"Z velocity={z_velocity:.4f} "
                f"XY error={xy_error_norm:.4f} "
                f"Command pose=({command_xyz[0]:.4f}, {command_xyz[1]:.4f}, {command_xyz[2]:.4f}) "
                f"current_tcp=({tcp_xyz[0]:.4f}, {tcp_xyz[1]:.4f}, {tcp_xyz[2]:.4f}) "
                f"error={error:.4f}"
            )

            sleep_sec = max(0.0, self.control_period_sec - (time.time() - loop_start))
            if sleep_sec > 0.0:
                time.sleep(sleep_sec)

        self._stop_robot(move_robot)
        self.get_logger().info("Move-only ACT run completed.")
        return True
