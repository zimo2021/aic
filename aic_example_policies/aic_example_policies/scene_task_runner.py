#!/usr/bin/env python3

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
from pathlib import Path

import rclpy
from aic_task_interfaces.action import InsertCable
from lifecycle_msgs.msg import State, Transition
from lifecycle_msgs.srv import ChangeState, GetState
from rclpy.action import ActionClient
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node


class SceneTaskRunner(Node):
    def __init__(self):
        super().__init__("scene_task_runner")
        self.declare_parameter(
            "scene_metadata_path", "/home/ustc/ws_aic/output/aic_scene/latest_scene.json"
        )
        self.declare_parameter("task_id", "scene_task")
        self.declare_parameter("time_limit_sec", 180)

        self.action_client = ActionClient(self, InsertCable, "insert_cable")
        self.get_state_client = self.create_client(GetState, "aic_model/get_state")
        self.change_state_client = self.create_client(
            ChangeState, "aic_model/change_state"
        )

    def _get_model_state(self):
        future = self.get_state_client.call_async(GetState.Request())
        rclpy.spin_until_future_complete(self, future, timeout_sec=2.0)
        return future.result()

    def _change_model_state(self, transition_id: int) -> bool:
        request = ChangeState.Request()
        request.transition.id = transition_id
        future = self.change_state_client.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=5.0)
        result = future.result()
        return bool(result and result.success)

    def activate_model_node(self) -> bool:
        model_state = self._get_model_state().current_state
        if model_state.id == State.PRIMARY_STATE_UNCONFIGURED:
            self.get_logger().info("Configuring aic_model...")
            if not self._change_model_state(Transition.TRANSITION_CONFIGURE):
                return False
            model_state = self._get_model_state().current_state

        if model_state.id == State.PRIMARY_STATE_INACTIVE:
            self.get_logger().info("Activating aic_model...")
            if not self._change_model_state(Transition.TRANSITION_ACTIVATE):
                return False
            model_state = self._get_model_state().current_state

        return model_state.id == State.PRIMARY_STATE_ACTIVE

    def _load_scene_task(self) -> InsertCable.Goal:
        scene_path = Path(
            self.get_parameter("scene_metadata_path")
            .get_parameter_value()
            .string_value
        ).expanduser()
        task_id = self.get_parameter("task_id").get_parameter_value().string_value
        time_limit_sec = (
            self.get_parameter("time_limit_sec").get_parameter_value().integer_value
        )

        with open(scene_path, "r", encoding="utf-8") as file_obj:
            scene = json.load(file_obj)

        cable_type = scene["cable_type"]
        if cable_type == "sfp_sc_cable":
            plug_type = "sfp"
            plug_name = "sfp_tip"
            port_type = "sfp"
        elif cable_type == "sfp_sc_cable_reversed":
            plug_type = "sc"
            plug_name = "sc_tip"
            port_type = "sc"
        else:
            raise ValueError(f"Unsupported cable_type in scene metadata: {cable_type}")

        goal = InsertCable.Goal()
        goal.task.id = task_id
        goal.task.cable_type = "sfp_sc"
        goal.task.cable_name = "cable_0"
        goal.task.plug_type = plug_type
        goal.task.plug_name = plug_name
        goal.task.port_type = port_type
        goal.task.port_name = scene["target_port_name"]
        goal.task.target_module_name = scene["target_module_name"]
        goal.task.time_limit = int(time_limit_sec)
        return goal

    def send_goal(self):
        goal_msg = self._load_scene_task()
        self.get_logger().info("Waiting for insert_cable action server...")
        self.action_client.wait_for_server()
        self.get_logger().info(
            f"Sending task to {goal_msg.task.target_module_name}/{goal_msg.task.port_name}"
        )
        send_goal_future = self.action_client.send_goal_async(
            goal_msg, feedback_callback=self.feedback_callback
        )
        send_goal_future.add_done_callback(self.goal_response_callback)

    def goal_response_callback(self, future):
        goal_handle = future.result()
        if not goal_handle.accepted:
            self.get_logger().error("Goal rejected")
            rclpy.shutdown()
            return

        self.get_logger().info("Goal accepted")
        result_future = goal_handle.get_result_async()
        result_future.add_done_callback(self.get_result_callback)

    def feedback_callback(self, feedback_msg):
        self.get_logger().info(f"Feedback: {feedback_msg.feedback.message}")

    def get_result_callback(self, future):
        result = future.result().result
        self.get_logger().info(
            f"Task finished. success={result.success} message='{result.message}'"
        )
        rclpy.shutdown()


def main(args=None):
    try:
        with rclpy.init(args=args):
            node = SceneTaskRunner()
            if not node.activate_model_node():
                node.get_logger().error("aic_model failed to reach ACTIVE state.")
                return
            node.send_goal()
            rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
