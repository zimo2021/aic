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
import time
import warnings
from pathlib import Path

import cv2
import draccus
import numpy as np
import torch
from aic_control_interfaces.msg import MotionUpdate, TrajectoryGenerationMode
from aic_model.policy import (
    GetObservationCallback,
    MoveRobotCallback,
    Policy,
    SendFeedbackCallback,
)
from aic_model_interfaces.msg import Observation
from aic_task_interfaces.msg import Task
from geometry_msgs.msg import Twist, Vector3, Wrench
from rclpy.node import Node
from safetensors.torch import load_file

from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy


class PureACTMoveOnly(Policy):
    """A safer "pure ACT" controller that follows the model output directly.

    This policy intentionally avoids target-point planning logic and uses the
    ACT checkpoint output as the primary control signal. To keep debugging safe,
    it defaults to XY velocity control and keeps Z velocity at zero unless the
    caller explicitly enables model-driven Z.
    """

    def __init__(self, parent_node: Node):
        super().__init__(parent_node)
        self._declare_parameter("act_checkpoint_path", "/home/ustc/ws_aic/output/train_act_9/checkpoints/last/pretrained_model")
        self._declare_parameter("act_device", "auto")
        self._declare_parameter("act_runtime_sec", 30.0)
        self._declare_parameter("act_control_period_sec", 0.10)
        self._declare_parameter("act_pure_velocity_gain", 1.0)
        self._declare_parameter("act_pure_xy_velocity_limit", 0.05)
        self._declare_parameter("act_pure_use_model_z", False)
        self._declare_parameter("act_pure_z_velocity_limit", 0.01)

        self.device = self._select_device()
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
        self.velocity_gain = (
            self._parent_node.get_parameter("act_pure_velocity_gain")
            .get_parameter_value()
            .double_value
        )
        self.xy_velocity_limit = (
            self._parent_node.get_parameter("act_pure_xy_velocity_limit")
            .get_parameter_value()
            .double_value
        )
        self.use_model_z = (
            self._parent_node.get_parameter("act_pure_use_model_z")
            .get_parameter_value()
            .bool_value
        )
        self.z_velocity_limit = (
            self._parent_node.get_parameter("act_pure_z_velocity_limit")
            .get_parameter_value()
            .double_value
        )

        checkpoint_path = Path(
            self._parent_node.get_parameter("act_checkpoint_path")
            .get_parameter_value()
            .string_value
        ).expanduser()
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
            current_arch = f"sm_{major}{minor}"
            if current_arch not in set(torch.cuda.get_arch_list()):
                self.get_logger().warn(
                    "Current GPU architecture is unsupported by this PyTorch build. Falling back to CPU."
                )
                return torch.device("cpu")
        except Exception:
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
            checkpoint_path / "policy_postprocessor_step_0_unnormalizer_processor.safetensors"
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

        self.expected_image_shapes = {
            "left": tuple(config.input_features["observation.images.left"].shape),
            "center": tuple(config.input_features["observation.images.center"].shape),
            "right": tuple(config.input_features["observation.images.right"].shape),
        }
        self.state_dim = config.input_features["observation.state"].shape[0]
        self.action_dim = config.output_features["action"].shape[0]

        self.get_logger().info(
            f"Loaded local ACT checkpoint from {checkpoint_path} on {self.device}. "
            f"state_dim={self.state_dim}, action_dim={self.action_dim}"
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
        return action_tensor[0].detach().cpu().numpy().astype(np.float64)

    def _clip_vector(self, vector: np.ndarray, max_norm: float) -> np.ndarray:
        norm = np.linalg.norm(vector)
        if norm <= max_norm or norm <= 1e-9:
            return vector
        return vector * (max_norm / norm)

    def _send_cartesian_twist(
        self, move_robot: MoveRobotCallback, linear_xyz: np.ndarray
    ) -> None:
        motion_update = MotionUpdate()
        motion_update.header.frame_id = "base_link"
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
        self._send_cartesian_twist(
            move_robot=move_robot,
            linear_xyz=np.array([0.0, 0.0, 0.0], dtype=np.float64),
        )

    def insert_cable(
        self,
        task: Task,
        get_observation: GetObservationCallback,
        move_robot: MoveRobotCallback,
        send_feedback: SendFeedbackCallback,
    ) -> bool:
        self.policy.reset()
        self.get_logger().info(
            f"PureACTMoveOnly.insert_cable() task: {task}. No target-point planning is applied."
        )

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

            predicted_xyz = self._predict_action_xyz(obs_msg)

            xy_velocity = self.velocity_gain * predicted_xyz[:2]
            xy_velocity = self._clip_vector(xy_velocity, self.xy_velocity_limit)
            z_velocity = 0.0
            if self.use_model_z:
                z_velocity = float(
                    np.clip(
                        self.velocity_gain * predicted_xyz[2],
                        -self.z_velocity_limit,
                        self.z_velocity_limit,
                    )
                )

            velocity_cmd = np.array([xy_velocity[0], xy_velocity[1], z_velocity], dtype=np.float64)
            self._send_cartesian_twist(move_robot=move_robot, linear_xyz=velocity_cmd)

            tcp_pose = obs_msg.controller_state.tcp_pose
            send_feedback(
                f"pure_act tcp=({tcp_pose.position.x:.4f}, {tcp_pose.position.y:.4f}, {tcp_pose.position.z:.4f}) "
                f"pred=({predicted_xyz[0]:.4f}, {predicted_xyz[1]:.4f}, {predicted_xyz[2]:.4f}) "
                f"vel=({velocity_cmd[0]:.4f}, {velocity_cmd[1]:.4f}, {velocity_cmd[2]:.4f})"
            )
            self.get_logger().info(
                f"Loop {loop_count}: pred=({predicted_xyz[0]:.4f}, {predicted_xyz[1]:.4f}, {predicted_xyz[2]:.4f}) "
                f"vel=({velocity_cmd[0]:.4f}, {velocity_cmd[1]:.4f}, {velocity_cmd[2]:.4f})"
            )

            sleep_sec = max(0.0, self.control_period_sec - (time.time() - loop_start))
            if sleep_sec > 0.0:
                time.sleep(sleep_sec)

        self._stop_robot(move_robot)
        self.get_logger().info("Pure ACT move-only run completed.")
        return True
