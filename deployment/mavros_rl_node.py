#!/usr/bin/env python3
"""Run a trained FLARE actor and send attitude/thrust setpoints through MAVROS.

This is a ROS 1 (rospy) node.  All positions must be expressed in the same ENU
world frame.  The payload odometry is intentionally a separate input because
PX4 cannot observe the suspended payload from its own estimator. The policy
produces q_d in wxyz order plus normalized collective thrust; MAVROS performs
the ENU/FLU to PX4 NED/FRD boundary conversion.
"""

import argparse
import math
import os
import pickle
import sys
import threading

import numpy as np
import torch
import yaml

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEFAULT_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "mavros_rl.yaml")
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.px4_control import decode_policy_action
from utils.hover_thrust_estimator import OnlineHoverThrustEstimator
from utils.policy_contract import validate_policy_contract

# A Conda PyTorch environment on ROS Noetic commonly cannot see the apt-provided
# rospkg module. Load NumPy/Torch first, then expose only as a fallback the ROS
# system packages (doing this through PYTHONPATH can select Noetic's old NumPy).
try:
    import rospy
except ModuleNotFoundError as error:
    ros_system_packages = "/usr/lib/python3/dist-packages"
    if error.name != "rospkg" or not os.path.isdir(ros_system_packages):
        raise
    sys.path.append(ros_system_packages)
    import rospy

from mavros_msgs.msg import AttitudeTarget, State
from nav_msgs.msg import Odometry, Path
from std_msgs.msg import Bool, Float32MultiArray


def load_yaml_config(config_path):
    """Load one deployment YAML file and return it with its absolute path."""
    resolved_path = os.path.abspath(os.path.expanduser(os.path.expandvars(config_path)))
    with open(resolved_path, "r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if config is None:
        config = {}
    if not isinstance(config, dict):
        raise ValueError("deployment config must be a YAML mapping")
    return config, resolved_path


def resolve_config_file_path(path, config_path):
    """Resolve model/config paths relative to the deployment YAML directory."""
    expanded = os.path.expanduser(os.path.expandvars(str(path)))
    if not os.path.isabs(expanded):
        expanded = os.path.join(os.path.dirname(config_path), expanded)
    return os.path.abspath(expanded)


def quaternion_wxyz_to_matrix(q):
    """Return the 3x3 active rotation matrix used by the training environment."""
    w, x, y, z = np.asarray(q, dtype=np.float32)
    norm = math.sqrt(float(x * x + y * y + z * z + w * w))
    if norm < 1e-6:
        raise ValueError("received a zero-length vehicle quaternion")
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    return np.asarray(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )


def quaternion_xyzw_to_matrix(q):
    x, y, z, w = np.asarray(q, dtype=np.float32)
    return quaternion_wxyz_to_matrix([w, x, y, z])


def wrap_angle(angle):
    return math.atan2(math.sin(float(angle)), math.cos(float(angle)))


def quaternion_xyzw_to_yaw(q):
    """Return ENU yaw, or None for ROS's all-zero unspecified orientation."""
    quaternion = np.asarray(q, dtype=np.float64)
    if not np.all(np.isfinite(quaternion)):
        raise ValueError("waypoint orientation contains NaN/Inf")
    if np.linalg.norm(quaternion) < 1e-6:
        return None
    rotation = quaternion_xyzw_to_matrix(quaternion)
    return math.atan2(float(rotation[1, 0]), float(rotation[0, 0]))


def point_array(point):
    # ROS geometry fields are float64. Keep that range until the sample has
    # passed validation; directly casting a corrupt DBL_MAX value to float32
    # produces the less useful overflow warning seen by the policy node.
    return np.asarray([point.x, point.y, point.z], dtype=np.float64)


class Actor(torch.nn.Module):
    def __init__(self, num_obs, hidden_dims, num_actions, activation):
        super().__init__()
        activations = {
            "elu": torch.nn.ELU,
            "relu": torch.nn.ReLU,
            "selu": torch.nn.SELU,
            "tanh": torch.nn.Tanh,
        }
        if activation not in activations:
            raise ValueError("unsupported actor activation: {}".format(activation))
        layers = []
        input_dim = num_obs
        for output_dim in hidden_dims:
            layers.extend((torch.nn.Linear(input_dim, output_dim), activations[activation]()))
            input_dim = output_dim
        layers.append(torch.nn.Linear(input_dim, num_actions))
        self.actor = torch.nn.Sequential(*layers)

    def forward(self, observation):
        return self.actor(observation)


class FlareMavrosNode:
    def __init__(self, file_config=None, config_path=DEFAULT_CONFIG_PATH):
        self.file_config = dict(file_config or {})
        self.config_path = os.path.abspath(config_path)
        self.lock = threading.Lock()
        self.enabled = False
        self.vehicle_odom = None
        self.payload_odom = None
        self.autopilot_state = None
        self.vehicle_rx_time = None
        self.payload_rx_time = None
        self.payload_velocity = np.zeros(3, dtype=np.float32)
        self.vehicle_velocity = np.zeros(3, dtype=np.float32)
        self.vehicle_body_rates = np.zeros(3, dtype=np.float32)
        self.previous_payload_position = None
        self.previous_payload_stamp = None
        self.previous_vehicle_stamp = None
        self.previous_cable_angle = None
        self.previous_cable_stamp = None
        self.cable_angle_velocity = np.zeros(2, dtype=np.float32)
        self.last_setpoint = np.asarray([0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        self.waypoint_index = 0
        self.waypoint_yaws = []
        self.held_yaw = None
        self.settled_since = None
        self.last_fault = None

        checkpoint = resolve_config_file_path(
            self._param("checkpoint", os.path.join(PROJECT_ROOT, "logs/px4_attitude/model.pt")),
            self.config_path,
        )
        cfg_path = resolve_config_file_path(
            self._param("cfg_path", os.path.join(os.path.dirname(checkpoint), "cfgs.pkl")),
            self.config_path,
        )
        self.device = torch.device(self._param("device", "cpu"))

        with open(cfg_path, "rb") as stream:
            env_cfg, obs_cfg, _, _, train_cfg = pickle.load(stream)
        self.num_obs = int(obs_cfg["num_obs"])
        self.num_actions = int(env_cfg["num_actions"])
        if env_cfg.get("action_interface") != "px4_attitude_v1":
            raise ValueError(
                "cfgs.pkl does not declare action_interface=px4_attitude_v1; "
                "legacy body-rate checkpoints are intentionally rejected"
            )
        self.policy_schema_version = int(env_cfg.get("policy_schema_version", -1))
        if self.policy_schema_version not in (1, 2, 3, 4):
            raise ValueError("unsupported or missing policy_schema_version")
        if self.policy_schema_version >= 3:
            validate_policy_contract(env_cfg, obs_cfg)
        if env_cfg.get("quaternion_order", "wxyz") != "wxyz":
            raise ValueError("px4_attitude_v1 requires quaternion_order=wxyz")
        if env_cfg.get("world_body_frames", "ENU_FLU") != "ENU_FLU":
            raise ValueError("MAVROS deployment expects the policy boundary to use ENU_FLU")
        expected_num_obs = (
            56
            if self.policy_schema_version >= 4
            else 54
            if self.policy_schema_version >= 3
            else 27
        )
        if self.num_obs != expected_num_obs or self.num_actions != 5:
            raise ValueError(
                "policy schema {} requires a {} -> 5 actor, got {} -> {}".format(
                    self.policy_schema_version,
                    expected_num_obs,
                    self.num_obs,
                    self.num_actions,
                )
            )
        self.action_history_steps = int(
            env_cfg.get("policy_action_history_steps", 0)
        )
        if self.policy_schema_version >= 3 and self.action_history_steps != 4:
            raise ValueError("policy schema v3/v4 requires four raw-action history steps")
        self.raw_action_history = np.zeros(
            (self.action_history_steps, self.num_actions), dtype=np.float32
        )
        self.scales = obs_cfg["obs_scales"]
        self.action_clip = float(env_cfg.get("clip_actions", 1.0))
        self.training_min_thrust = float(env_cfg.get("min_collective_thrust", 0.0))
        self.training_max_thrust = float(env_cfg.get("max_collective_thrust", 1.0))
        self.thrust_action_mapping = env_cfg.get("thrust_action_mapping", "linear")
        if self.policy_schema_version >= 2 and self.thrust_action_mapping != "hover_centered":
            raise ValueError("policy schema v2 requires thrust_action_mapping=hover_centered")
        self.quaternion_identity_bias = float(env_cfg.get("quaternion_identity_bias", 1.0))
        self.policy_max_tilt_angle = math.radians(
            float(
                self._param(
                    "policy_max_tilt_angle_deg",
                    env_cfg.get("max_desired_tilt_deg", 35.0),
                )
            )
        )
        nominal_thrust = np.clip(
            1.0 / float(env_cfg.get("TWR_max", 2.0)),
            self.training_min_thrust,
            self.training_max_thrust,
        )
        calibrated_hover_thrust = float(
            self._param("hover_thrust", nominal_thrust)
        )
        if not (
            self.training_min_thrust
            <= calibrated_hover_thrust
            <= self.training_max_thrust
        ):
            raise ValueError("hover_thrust must lie inside the training thrust range")
        self.policy_hover_thrust = (
            calibrated_hover_thrust
            if self.thrust_action_mapping == "hover_centered"
            else None
        )
        self.neutral_setpoint = np.asarray(
            [calibrated_hover_thrust, 1.0, 0.0, 0.0, 0.0], dtype=np.float32
        )
        self.last_setpoint = self.neutral_setpoint.copy()
        policy_cfg = train_cfg["policy"]
        self.actor = Actor(
            self.num_obs,
            policy_cfg["actor_hidden_dims"],
            self.num_actions,
            policy_cfg["activation"],
        ).to(self.device)
        self._load_actor(checkpoint)

        self.control_rate = float(self._param("control_rate", 100.0))
        if self.control_rate <= 0.0:
            raise ValueError("control_rate must be positive")
        training_control_rate = float(
            env_cfg.get("policy_control_rate_hz", 100.0)
        )
        if self.policy_schema_version >= 3 and not math.isclose(
            self.control_rate, training_control_rate, rel_tol=0.0, abs_tol=1e-6
        ):
            raise ValueError(
                "schema-v3 action history requires deployment control_rate "
                f"{training_control_rate:g} Hz; received {self.control_rate:g} Hz"
            )
        self.enabled = bool(self._param("enable_on_start", True))
        self.state_timeout = float(self._param("state_timeout", 0.15))
        self.min_thrust = float(self._param("min_thrust", 0.10))
        self.max_thrust = float(self._param("max_thrust", 0.80))
        self.thrust_scale = float(self._param("thrust_scale", 1.0))
        self.thrust_offset = float(self._param("thrust_offset", 0.0))
        if self.thrust_scale <= 0.0:
            raise ValueError("thrust_scale must be positive for hover estimation")
        self.vehicle_velocity_frame = str(
            self._param("vehicle_velocity_frame", "body")
        ).lower()
        if self.vehicle_velocity_frame not in ("world", "body"):
            raise ValueError("vehicle_velocity_frame must be world or body")
        self.hover_estimator_enabled = bool(self._param("hover_estimator_enabled", True))
        initial_physical_hover = self.thrust_offset + self.thrust_scale * calibrated_hover_thrust
        self.hover_estimator = OnlineHoverThrustEstimator(
            initial_physical_hover,
            minimum=float(self._param("hover_estimator_min", 0.12)),
            maximum=float(self._param("hover_estimator_max", 0.65)),
            time_constant=float(self._param("hover_estimator_time_constant", 1.0)),
            acceleration_time_constant=float(self._param("hover_estimator_accel_time_constant", 0.25)),
            max_rate=float(self._param("hover_estimator_max_rate", 0.10)),
            innovation_limit=float(self._param("hover_estimator_innovation_limit", 0.15)),
            max_tilt_deg=float(self._param("hover_estimator_max_tilt_deg", 30.0)),
            max_vertical_speed=float(self._param("hover_estimator_max_vertical_speed", 3.0)),
            max_vertical_acceleration=float(self._param("hover_estimator_max_vertical_acceleration", 8.0)),
            min_update_thrust=float(self._param("hover_estimator_min_update_thrust", 0.12)),
            max_update_thrust=float(self._param("hover_estimator_max_update_thrust", 0.75)),
        )
        self.max_tilt_angle = math.radians(float(self._param("max_tilt_angle_deg", 80.0)))
        if not (0.0 <= self.min_thrust < self.max_thrust <= 1.0):
            raise ValueError("deployment thrust guards must satisfy 0 <= min < max <= 1")
        if not (0.0 < self.max_tilt_angle < math.pi / 2.0):
            raise ValueError("max_tilt_angle_deg must be between 0 and 90 degrees")
        if not (0.0 < self.policy_max_tilt_angle <= self.max_tilt_angle):
            raise ValueError(
                "policy_max_tilt_angle_deg must be positive and no greater than max_tilt_angle_deg"
            )
        self.velocity_alpha = float(self._param("payload_velocity_alpha", 0.25))
        self.max_abs_position = float(self._param("max_abs_position", 1000.0))
        self.max_payload_speed = float(self._param("max_payload_speed", 20.0))
        self.max_vehicle_speed = float(self._param("max_vehicle_speed", 20.0))
        self.max_body_rate = float(self._param("max_body_rate", 20.0))
        self.at_target_distance = float(self._param("at_target_distance", 0.15))
        self.at_target_speed = float(self._param("at_target_speed", 0.15))
        self.at_target_angle = math.radians(float(self._param("at_target_angle_deg", 5.0)))
        self.at_target_angle_rate = float(self._param("at_target_angle_rate", 0.2))
        self.at_target_yaw_error = math.radians(
            float(self._param("at_target_yaw_error_deg", 8.0))
        )
        self.settle_hold_time = float(self._param("settle_hold_time", 0.10))
        self.expected_frame = self._param("world_frame", "map")
        self.expected_vehicle_child_frame = self._param(
            "vehicle_child_frame", "base_link"
        )

        configured_waypoints = self._param("waypoints", [])
        self.waypoints = []
        self.waypoint_yaws = []
        for configured in configured_waypoints:
            waypoint = np.asarray(configured, dtype=np.float64)
            if waypoint.shape not in ((3,), (4,)):
                raise ValueError(
                    "configured waypoint must be [x,y,z] or [x,y,z,yaw_deg]"
                )
            self.waypoints.append(waypoint[:3])
            self.waypoint_yaws.append(
                math.radians(float(waypoint[3])) if waypoint.shape == (4,) else None
            )
        if any(not self._position_is_valid(point) for point in self.waypoints):
            raise ValueError("configured waypoints contain NaN/Inf or an out-of-range position")
        self.command_pub = rospy.Publisher(
            self._param("setpoint_topic", "/mavros/setpoint_raw/attitude"),
            AttitudeTarget,
            queue_size=1,
        )
        self.action_pub = rospy.Publisher("~action", Float32MultiArray, queue_size=1)
        self.raw_action_pub = rospy.Publisher("~raw_action", Float32MultiArray, queue_size=1)
        self.observation_pub = rospy.Publisher("~observation", Float32MultiArray, queue_size=1)
        self.hover_estimate_pub = rospy.Publisher(
            "~hover_thrust_estimate", Float32MultiArray, queue_size=1
        )
        rospy.Subscriber(
            self._param("autopilot_state_topic", "/mavros/state"),
            State,
            self._state_callback,
            queue_size=1,
            tcp_nodelay=True,
        )
        rospy.Subscriber(
            self._param("vehicle_odom_topic", "/mavros/local_position/odom"),
            Odometry,
            self._vehicle_callback,
            queue_size=1,
            tcp_nodelay=True,
        )
        rospy.Subscriber(
            self._param("payload_odom_topic", "/payload/odom"),
            Odometry,
            self._payload_callback,
            queue_size=1,
            tcp_nodelay=True,
        )
        rospy.Subscriber(self._param("waypoints_topic", "/flare/waypoints"), Path, self._path_callback, queue_size=1)
        rospy.Subscriber(self._param("enable_topic", "/flare/enable"), Bool, self._enable_callback, queue_size=1)

        rospy.Timer(rospy.Duration(1.0 / self.control_rate), self._control_callback)
        if self.enabled:
            rospy.logwarn(
                "FLARE actor loaded from %s; policy setpoint pre-stream is ENABLED. "
                "Verify the topics, then switch to OFFBOARD manually when ready",
                checkpoint,
            )
        else:
            rospy.loginfo("FLARE actor loaded from %s; waiting for state, waypoints and enable", checkpoint)

    def _param(self, name, default=None):
        """Use a private ROS parameter when set, otherwise the loaded YAML value."""
        return rospy.get_param("~" + name, self.file_config.get(name, default))

    def _load_actor(self, checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
        state_dict = checkpoint.get("model_state_dict", checkpoint)
        actor_state = {
            key[len("actor.") :]: value
            for key, value in state_dict.items()
            if key.startswith("actor.")
        }
        if not actor_state:
            raise ValueError("checkpoint contains no actor.* parameters")
        try:
            self.actor.actor.load_state_dict(actor_state, strict=True)
        except RuntimeError as error:
            raise ValueError(
                "checkpoint is incompatible with the configured PX4 attitude actor"
            ) from error
        self.actor.eval()

    def _state_callback(self, message):
        with self.lock:
            self.autopilot_state = message

    def _vehicle_callback(self, message):
        if not self._frame_is_valid(message):
            rospy.logwarn_throttle(
                1.0, "rejecting vehicle odometry outside world_frame=%r", self.expected_frame
            )
            return
        if not self._vehicle_twist_frame_is_valid(message):
            rospy.logwarn_throttle(
                1.0,
                "rejecting vehicle twist: child_frame_id=%r is inconsistent with vehicle_velocity_frame=%s",
                getattr(message, "child_frame_id", ""),
                self.vehicle_velocity_frame,
            )
            return
        position = point_array(message.pose.pose.position)
        if not self._position_is_valid(position):
            rospy.logwarn_throttle(1.0, "rejecting invalid vehicle position: %s", position.tolist())
            return
        stamp = message.header.stamp if message.header.stamp != rospy.Time() else rospy.Time.now()
        with self.lock:
            q = message.pose.pose.orientation
            quaternion = np.asarray([q.x, q.y, q.z, q.w], dtype=np.float64)
            if (
                not np.all(np.isfinite(quaternion))
                or np.linalg.norm(quaternion) < 1e-6
            ):
                self.hover_estimator.reset_differentiator()
                rospy.logwarn_throttle(1.0, "rejecting invalid vehicle quaternion")
                return
            rotation = quaternion_xyzw_to_matrix([q.x, q.y, q.z, q.w])
            velocity = np.asarray(
                [
                    message.twist.twist.linear.x,
                    message.twist.twist.linear.y,
                    message.twist.twist.linear.z,
                ],
                dtype=np.float64,
            )
            angular_velocity = np.asarray(
                [
                    message.twist.twist.angular.x,
                    message.twist.twist.angular.y,
                    message.twist.twist.angular.z,
                ],
                dtype=np.float64,
            )
            if (
                not np.all(np.isfinite(velocity))
                or not np.all(np.isfinite(angular_velocity))
                or np.linalg.norm(velocity) > self.max_vehicle_speed
                or np.linalg.norm(angular_velocity) > self.max_body_rate
            ):
                self.hover_estimator.reset_differentiator()
                rospy.logwarn_throttle(1.0, "rejecting invalid vehicle twist")
                return
            if self.vehicle_velocity_frame == "body":
                velocity = rotation @ velocity
                body_rates = angular_velocity
            else:
                body_rates = rotation.T @ angular_velocity
            self.vehicle_velocity = velocity.astype(np.float32)
            self.vehicle_body_rates = body_rates.astype(np.float32)
            if self.previous_vehicle_stamp is not None:
                dt = (stamp - self.previous_vehicle_stamp).to_sec()
                velocity_z = float(velocity[2])
                tilt_cosine = float(rotation[2, 2])
                applied_physical_thrust = float(
                    np.clip(
                        self.thrust_offset + self.thrust_scale * float(self.last_setpoint[0]),
                        self.min_thrust,
                        self.max_thrust,
                    )
                )
                physical_hover = self.hover_estimator.update(
                    velocity_z,
                    dt,
                    applied_physical_thrust,
                    tilt_cosine,
                    enabled=(
                        self.enabled
                        and self.hover_estimator_enabled
                        and self.autopilot_state is not None
                        and bool(self.autopilot_state.armed)
                        and str(self.autopilot_state.mode).upper() == "OFFBOARD"
                    ),
                )
                if self.policy_hover_thrust is not None and abs(self.thrust_scale) > 1e-6:
                    self.policy_hover_thrust = float(
                        np.clip(
                            (physical_hover - self.thrust_offset) / self.thrust_scale,
                            self.training_min_thrust,
                            self.training_max_thrust,
                        )
                    )
            self.previous_vehicle_stamp = stamp
            self.vehicle_odom = message
            self.vehicle_rx_time = rospy.Time.now()

    def _payload_callback(self, message):
        now = rospy.Time.now()
        if not self._frame_is_valid(message):
            rospy.logwarn_throttle(
                1.0, "rejecting payload odometry outside world_frame=%r", self.expected_frame
            )
            return
        position = point_array(message.pose.pose.position)
        stamp = message.header.stamp if message.header.stamp != rospy.Time() else now
        if not self._position_is_valid(position):
            rospy.logwarn_throttle(1.0, "rejecting invalid payload position: %s", position.tolist())
            return
        with self.lock:
            if self.previous_payload_position is not None:
                dt = (stamp - self.previous_payload_stamp).to_sec()
                if 1e-4 < dt < 0.5:
                    raw_velocity = (position - self.previous_payload_position) / dt
                    if not np.all(np.isfinite(raw_velocity)) or np.linalg.norm(raw_velocity) > self.max_payload_speed:
                        rospy.logwarn_throttle(
                            1.0,
                            "rejecting payload odometry jump: position=%s speed=%.3f m/s",
                            position.tolist(),
                            float(np.linalg.norm(raw_velocity)),
                        )
                        # Rebase the differentiator so a tracker reset can
                        # recover on its next good sample, but keep the state
                        # receive timestamp stale and therefore inhibit output.
                        self.previous_payload_position = position
                        self.previous_payload_stamp = stamp
                        self._reset_cable_differentiator()
                        return
                    alpha = float(np.clip(self.velocity_alpha, 0.0, 1.0))
                    self.payload_velocity = (
                        alpha * raw_velocity + (1.0 - alpha) * self.payload_velocity
                    ).astype(np.float32)
            self.previous_payload_position = position
            self.previous_payload_stamp = stamp
            self.payload_odom = message
            self.payload_rx_time = now
            self._update_cable_rate_from_payload_sample(position, stamp)

    def _path_callback(self, message):
        path_frame = getattr(getattr(message, "header", None), "frame_id", "")
        pose_frames = [
            getattr(getattr(pose, "header", None), "frame_id", "")
            for pose in message.poses
        ]
        if self.expected_frame and (
            path_frame != self.expected_frame
            or any(frame and frame != self.expected_frame for frame in pose_frames)
        ):
            rospy.logerr(
                "ignoring waypoint Path outside world_frame=%r (path=%r, poses=%r)",
                self.expected_frame,
                path_frame,
                sorted(set(frame for frame in pose_frames if frame)),
            )
            return
        points = [point_array(pose.pose.position) for pose in message.poses]
        if any(not self._position_is_valid(point) for point in points):
            rospy.logerr("ignoring waypoint Path containing NaN/Inf or an out-of-range position")
            return
        try:
            yaws = []
            for pose in message.poses:
                orientation = getattr(pose.pose, "orientation", None)
                if orientation is None:
                    yaws.append(None)
                else:
                    yaws.append(
                        quaternion_xyzw_to_yaw(
                            [orientation.x, orientation.y, orientation.z, orientation.w]
                        )
                    )
        except ValueError as error:
            rospy.logerr("ignoring waypoint Path: %s", error)
            return
        with self.lock:
            self.waypoints = points
            self.waypoint_yaws = yaws
            self.waypoint_index = 0
            self.settled_since = None
            if getattr(self, "enabled", False) and self.vehicle_odom is not None:
                self.held_yaw = self._current_vehicle_yaw()
        rospy.loginfo("received %d payload position/yaw waypoints", len(points))

    def _enable_callback(self, message):
        with self.lock:
            enable = bool(message.data)
            if enable and not self.enabled and self.vehicle_odom is not None:
                self.held_yaw = self._current_vehicle_yaw()
            self.enabled = enable
            if not self.enabled:
                self.last_setpoint = self.neutral_setpoint.copy()
                self.raw_action_history[:] = 0.0
                self._reset_cable_differentiator()
                self.hover_estimator.reset_differentiator()
        rospy.logwarn("FLARE policy output %s", "ENABLED" if message.data else "disabled")

    def _fault(self, reason):
        if reason != self.last_fault:
            rospy.logwarn("not publishing an Offboard setpoint: %s", reason)
            self.last_fault = reason

    def _frame_is_valid(self, message):
        frame = getattr(getattr(message, "header", None), "frame_id", "")
        return not self.expected_frame or frame == self.expected_frame

    def _vehicle_twist_frame_is_valid(self, message):
        child_frame = getattr(message, "child_frame_id", "")
        expected = (
            self.expected_vehicle_child_frame
            if self.vehicle_velocity_frame == "body"
            else self.expected_frame
        )
        return not expected or child_frame == expected

    def _reset_cable_differentiator(self):
        self.previous_cable_angle = None
        self.previous_cable_stamp = None
        self.cable_angle_velocity[:] = 0.0

    @staticmethod
    def _cable_angle_from_positions(vehicle_position, payload_position):
        cable_vector = payload_position - vehicle_position
        if np.linalg.norm(cable_vector) < 1e-4:
            raise ValueError("vehicle and payload positions produce a zero-length cable")
        return cable_vector, np.asarray(
            [
                math.atan2(float(cable_vector[0]), float(-cable_vector[2])),
                math.atan2(float(cable_vector[1]), float(-cable_vector[2])),
            ],
            dtype=np.float32,
        )

    def _update_cable_rate_from_payload_sample(self, payload_position, stamp):
        """Differentiate once per payload sample using its source timestamp."""
        if self.vehicle_odom is None:
            self._reset_cable_differentiator()
            return
        vehicle_position = point_array(self.vehicle_odom.pose.pose.position)
        try:
            _, cable_angle = self._cable_angle_from_positions(
                vehicle_position, payload_position
            )
        except ValueError:
            self._reset_cable_differentiator()
            return

        previous_stamp = getattr(self, "previous_cable_stamp", None)
        self.cable_angle_velocity[:] = 0.0
        if self.previous_cable_angle is not None and previous_stamp is not None:
            cable_dt = (stamp - previous_stamp).to_sec()
            if 1e-4 < cable_dt < 0.5:
                delta = (
                    cable_angle - self.previous_cable_angle + math.pi
                ) % (2.0 * math.pi) - math.pi
                rate = delta / cable_dt
                if np.all(np.isfinite(rate)):
                    self.cable_angle_velocity = rate.astype(np.float32)
        self.previous_cable_angle = cable_angle.copy()
        self.previous_cable_stamp = stamp

    def _position_is_valid(self, position):
        return bool(
            position.shape == (3,)
            and np.all(np.isfinite(position))
            and np.max(np.abs(position)) <= self.max_abs_position
        )

    def _current_vehicle_yaw(self):
        orientation = self.vehicle_odom.pose.pose.orientation
        yaw = quaternion_xyzw_to_yaw(
            [orientation.x, orientation.y, orientation.z, orientation.w]
        )
        if yaw is None:
            raise ValueError("vehicle orientation cannot be an all-zero quaternion")
        return yaw

    def _target_yaw(self):
        if self.policy_schema_version < 4:
            return 0.0
        waypoint_yaws = getattr(self, "waypoint_yaws", ())
        if self.waypoint_index < len(waypoint_yaws):
            commanded = waypoint_yaws[self.waypoint_index]
            if commanded is not None:
                return commanded
        if getattr(self, "held_yaw", None) is None:
            self.held_yaw = self._current_vehicle_yaw()
        return self.held_yaw

    def _control_callback(self, _event):
        now = rospy.Time.now()
        with self.lock:
            if not self.enabled:
                self._fault("policy is disabled")
                return
            if self.vehicle_odom is None or self.payload_odom is None:
                self._fault("vehicle or payload odometry has not arrived")
                return
            if not self.waypoints:
                self._fault("no waypoints are configured")
                return
            if (now - self.vehicle_rx_time).to_sec() > self.state_timeout or (now - self.payload_rx_time).to_sec() > self.state_timeout:
                self._fault("vehicle or payload odometry is stale")
                return
            if not self._frame_is_valid(self.vehicle_odom) or not self._frame_is_valid(self.payload_odom):
                self._fault("odometry frame_id does not match world_frame={!r}".format(self.expected_frame))
                return
            try:
                observation, cable_angle = self._build_observation()
            except ValueError as error:
                self._fault(str(error))
                return
            self._advance_waypoint_if_settled(now, cable_angle)

            tensor = torch.from_numpy(observation).unsqueeze(0).to(self.device)
            current_orientation = self.vehicle_odom.pose.pose.orientation
            fallback_quat = torch.tensor(
                [[
                    current_orientation.w,
                    current_orientation.x,
                    current_orientation.y,
                    current_orientation.z,
                ]],
                dtype=tensor.dtype,
                device=self.device,
            )
            with torch.inference_mode():
                raw_action_tensor = torch.clamp(
                    self.actor(tensor), -self.action_clip, self.action_clip
                )
                thrust_tensor, desired_quat_tensor, _ = decode_policy_action(
                    raw_action_tensor,
                    thrust_min=self.training_min_thrust,
                    thrust_max=self.training_max_thrust,
                    hover_thrust=self.policy_hover_thrust,
                    quaternion_identity_bias=self.quaternion_identity_bias,
                    fallback_quat=fallback_quat,
                    max_tilt_rad=self.policy_max_tilt_angle,
                )
            raw_action = raw_action_tensor.squeeze(0).cpu().numpy().astype(np.float32)
            desired_quat = desired_quat_tensor.squeeze(0).cpu().numpy().astype(np.float32)
            trained_thrust = float(thrust_tensor.item())
            if not np.all(np.isfinite(desired_quat)) or not math.isfinite(trained_thrust):
                self._fault("policy produced a non-finite attitude setpoint")
                return
            desired_rotation = quaternion_wxyz_to_matrix(desired_quat)
            desired_tilt = math.acos(float(np.clip(desired_rotation[2, 2], -1.0, 1.0)))
            if desired_tilt > self.max_tilt_angle + 1e-5:
                self._fault("policy desired tilt exceeds max_tilt_angle_deg")
                return
            setpoint = np.concatenate(([trained_thrust], desired_quat)).astype(np.float32)
            self.last_setpoint = setpoint.copy()
            if self.action_history_steps > 1:
                self.raw_action_history[1:] = self.raw_action_history[:-1].copy()
            if self.action_history_steps > 0:
                self.raw_action_history[0] = raw_action

        self.last_fault = None
        self._publish(setpoint, raw_action, observation)

    def _build_observation(self):
        vehicle_position = point_array(self.vehicle_odom.pose.pose.position)
        payload_position = point_array(self.payload_odom.pose.pose.position)
        current = self.waypoints[self.waypoint_index]
        relative = current - payload_position

        cable_vector, cable_angle = self._cable_angle_from_positions(
            vehicle_position, payload_position
        )

        q = self.vehicle_odom.pose.pose.orientation
        rotation = quaternion_xyzw_to_matrix([q.x, q.y, q.z, q.w]).reshape(-1)
        clip = lambda values: np.clip(values, -1.0, 1.0).astype(np.float32)
        if self.policy_schema_version >= 3:
            secondary_state = clip(
                cable_vector * self.scales.get("cable_position", 1.0)
            )
        else:
            next_waypoint = self.waypoints[
                min(self.waypoint_index + 1, len(self.waypoints) - 1)
            ]
            next_relative = next_waypoint - payload_position
            secondary_state = np.concatenate(
                (
                    clip(next_relative[:2] * self.scales["rel_pos_xy"]),
                    clip(next_relative[2:] * self.scales["rel_pos_z"]),
                )
            )
        observation_parts = [
                clip(relative[:2] * self.scales["rel_pos_xy"]),
                clip(relative[2:] * self.scales["rel_pos_z"]),
                secondary_state,
                clip(self.payload_velocity[:2] * self.scales["lin_vel_xy"]),
                clip(self.payload_velocity[2:] * self.scales["lin_vel_z"]),
                rotation,
                self.last_setpoint,
                clip(cable_angle * self.scales.get("cable_angle", 1.0)),
                clip(self.cable_angle_velocity * self.scales.get("cable_angle_vel", 0.1)),
        ]
        if self.policy_schema_version >= 3:
            observation_parts.extend(
                (
                    clip(
                        self.vehicle_velocity
                        * self.scales.get("vehicle_lin_vel", 1.0)
                    ),
                    clip(
                        self.vehicle_body_rates
                        * self.scales.get("body_rate", 1.0)
                    ),
                    np.asarray([self.policy_hover_thrust], dtype=np.float32),
                )
            )
            if self.policy_schema_version >= 4:
                yaw_error = wrap_angle(
                    self._target_yaw() - self._current_vehicle_yaw()
                )
                observation_parts.append(
                    np.asarray(
                        [math.sin(yaw_error), math.cos(yaw_error)],
                        dtype=np.float32,
                    )
                )
            observation_parts.append(self.raw_action_history.reshape(-1))
        observation = np.concatenate(observation_parts).astype(np.float32)
        if observation.shape != (self.num_obs,) or not np.all(np.isfinite(observation)):
            raise ValueError("invalid policy observation")
        return observation, cable_angle

    def _advance_waypoint_if_settled(self, now, cable_angle):
        if self.waypoint_index >= len(self.waypoints) - 1:
            return
        payload_position = point_array(self.payload_odom.pose.pose.position)
        settled = (
            np.linalg.norm(self.waypoints[self.waypoint_index] - payload_position) < self.at_target_distance
            and np.linalg.norm(self.payload_velocity) < self.at_target_speed
            and np.linalg.norm(cable_angle) < self.at_target_angle
            and np.linalg.norm(self.cable_angle_velocity) < self.at_target_angle_rate
            and (
                self.policy_schema_version < 4
                or abs(
                    wrap_angle(self._target_yaw() - self._current_vehicle_yaw())
                )
                < self.at_target_yaw_error
            )
        )
        if not settled:
            self.settled_since = None
        elif self.settled_since is None:
            self.settled_since = now
        elif (now - self.settled_since).to_sec() >= self.settle_hold_time:
            self.waypoint_index += 1
            self.settled_since = None
            rospy.loginfo("advanced to payload waypoint %d/%d", self.waypoint_index + 1, len(self.waypoints))

    def _publish(self, setpoint, raw_action, observation):
        trained_thrust = float(setpoint[0])
        q_w, q_x, q_y, q_z = (float(value) for value in setpoint[1:])
        thrust = float(np.clip(self.thrust_offset + self.thrust_scale * trained_thrust, self.min_thrust, self.max_thrust))

        message = AttitudeTarget()
        message.header.stamp = rospy.Time.now()
        message.type_mask = (
            AttitudeTarget.IGNORE_ROLL_RATE
            | AttitudeTarget.IGNORE_PITCH_RATE
            | AttitudeTarget.IGNORE_YAW_RATE
        )
        # Policy/PX4 internal order is wxyz; geometry_msgs fields are xyzw.
        message.orientation.w = q_w
        message.orientation.x = q_x
        message.orientation.y = q_y
        message.orientation.z = q_z
        message.body_rate.x = message.body_rate.y = message.body_rate.z = 0.0
        message.thrust = thrust
        self.command_pub.publish(message)
        self.action_pub.publish(Float32MultiArray(data=[float(value) for value in setpoint]))
        self.raw_action_pub.publish(Float32MultiArray(data=[float(value) for value in raw_action]))
        self.observation_pub.publish(Float32MultiArray(data=[float(value) for value in observation]))
        self.hover_estimate_pub.publish(
            Float32MultiArray(
                data=[
                    float(self.policy_hover_thrust)
                    if self.policy_hover_thrust is not None
                    else float("nan"),
                    float(self.hover_estimator.estimate),
                    float(self.hover_estimator.filtered_acceleration),
                    float(self.hover_estimator.last_innovation),
                    float(self.hover_estimator.update_valid),
                ]
            )
        )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Run the FLARE PX4 attitude policy through MAVROS"
    )
    parser.add_argument(
        "--config",
        default=DEFAULT_CONFIG_PATH,
        help="deployment YAML path (default: deployment/mavros_rl.yaml)",
    )
    ros_argv = rospy.myargv(argv=sys.argv if argv is None else argv)
    return parser.parse_args(ros_argv[1:])


def main():
    args = parse_args()
    file_config, config_path = load_yaml_config(args.config)
    rospy.init_node("flare_mavros_policy")
    rospy.loginfo("loaded FLARE deployment config from %s", config_path)
    FlareMavrosNode(file_config=file_config, config_path=config_path)
    rospy.spin()


if __name__ == "__main__":
    main()
