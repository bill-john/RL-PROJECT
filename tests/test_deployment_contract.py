import importlib.util
import math
import sys
import threading
import types
import unittest
from pathlib import Path

import numpy as np

from utils.hover_thrust_estimator import OnlineHoverThrustEstimator


class _Vector3:
    def __init__(self):
        self.x = self.y = self.z = 0.0


class _Quaternion:
    def __init__(self):
        self.x = self.y = self.z = 0.0
        self.w = 1.0


class _Header:
    def __init__(self):
        self.stamp = None


class _AttitudeTarget:
    IGNORE_ROLL_RATE = 1
    IGNORE_PITCH_RATE = 2
    IGNORE_YAW_RATE = 4
    IGNORE_ATTITUDE = 128

    def __init__(self):
        self.header = _Header()
        self.type_mask = 0
        self.orientation = _Quaternion()
        self.body_rate = _Vector3()
        self.thrust = 0.0


class _ArrayMessage:
    def __init__(self, data=None):
        self.data = data


class _Publisher:
    def __init__(self):
        self.messages = []

    def publish(self, message):
        self.messages.append(message)


def _load_deployment_module():
    rospy = types.ModuleType("rospy")
    rospy.Time = types.SimpleNamespace(now=lambda: 123)
    rospy.myargv = lambda argv=None: list(argv or [])
    sys.modules["rospy"] = rospy

    mavros_msgs = types.ModuleType("mavros_msgs")
    mavros_msgs_msg = types.ModuleType("mavros_msgs.msg")
    mavros_msgs_msg.AttitudeTarget = _AttitudeTarget
    mavros_msgs_msg.State = type("State", (), {})
    sys.modules["mavros_msgs"] = mavros_msgs
    sys.modules["mavros_msgs.msg"] = mavros_msgs_msg

    nav_msgs = types.ModuleType("nav_msgs")
    nav_msgs_msg = types.ModuleType("nav_msgs.msg")
    nav_msgs_msg.Odometry = type("Odometry", (), {})
    nav_msgs_msg.Path = type("Path", (), {})
    sys.modules["nav_msgs"] = nav_msgs
    sys.modules["nav_msgs.msg"] = nav_msgs_msg

    std_msgs = types.ModuleType("std_msgs")
    std_msgs_msg = types.ModuleType("std_msgs.msg")
    std_msgs_msg.Bool = type("Bool", (), {})
    std_msgs_msg.Float32MultiArray = _ArrayMessage
    sys.modules["std_msgs"] = std_msgs
    sys.modules["std_msgs.msg"] = std_msgs_msg

    path = Path(__file__).resolve().parents[1] / "deployment" / "mavros_rl_node.py"
    spec = importlib.util.spec_from_file_location("mavros_rl_node_contract_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_direct_run_loads_default_yaml_and_resolves_relative_model_paths():
    module = _load_deployment_module()
    config, config_path = module.load_yaml_config(module.DEFAULT_CONFIG_PATH)

    assert config["enable_on_start"] is True
    assert module.parse_args(["mavros_rl_node.py"]).config == module.DEFAULT_CONFIG_PATH
    checkpoint = module.resolve_config_file_path(config["checkpoint"], config_path)
    cfg_path = module.resolve_config_file_path(config["cfg_path"], config_path)
    assert Path(checkpoint).name.startswith("model_")
    assert Path(checkpoint).suffix == ".pt"
    assert cfg_path.endswith("/cfgs.pkl")
    assert Path(checkpoint).is_absolute()
    assert Path(cfg_path).is_absolute()
    assert 0.0 < config["policy_max_tilt_angle_deg"] <= config["max_tilt_angle_deg"]
    assert config["hover_estimator_enabled"] is True
    assert config["vehicle_velocity_frame"] == "body"
    assert config["vehicle_child_frame"] == "base_link"
    assert config["control_rate"] == 100.0


def test_mavros_publish_uses_attitude_mask_xyzw_and_positive_thrust():
    module = _load_deployment_module()
    node = module.FlareMavrosNode.__new__(module.FlareMavrosNode)
    node.thrust_offset = 0.0
    node.thrust_scale = 1.0
    node.min_thrust = 0.0
    node.max_thrust = 1.0
    node.command_pub = _Publisher()
    node.action_pub = _Publisher()
    node.raw_action_pub = _Publisher()
    node.observation_pub = _Publisher()
    node.hover_estimate_pub = _Publisher()
    node.policy_hover_thrust = 0.31
    node.hover_estimator = OnlineHoverThrustEstimator(0.31)

    q_wxyz = np.asarray([0.9, 0.1, -0.2, 0.3], dtype=np.float32)
    q_wxyz /= np.linalg.norm(q_wxyz)
    setpoint = np.concatenate(([0.42], q_wxyz))
    raw_action = np.zeros(5, dtype=np.float32)
    observation = np.zeros(27, dtype=np.float32)
    node._publish(setpoint, raw_action, observation)

    message = node.command_pub.messages[-1]
    assert message.type_mask == 7
    assert message.type_mask & _AttitudeTarget.IGNORE_ATTITUDE == 0
    assert message.body_rate.x == message.body_rate.y == message.body_rate.z == 0.0
    assert np.allclose(
        [message.orientation.w, message.orientation.x, message.orientation.y, message.orientation.z],
        q_wxyz,
    )
    assert abs(message.thrust - 0.42) < 1e-7
    assert np.allclose(node.action_pub.messages[-1].data, setpoint)
    assert np.allclose(node.raw_action_pub.messages[-1].data, raw_action)
    assert np.allclose(node.hover_estimate_pub.messages[-1].data[:2], [0.31, 0.31])


def test_online_hover_estimator_tracks_a_mass_step_without_oracle_mass():
    estimator = OnlineHoverThrustEstimator(
        0.28,
        minimum=0.12,
        maximum=0.65,
        time_constant=0.35,
        acceleration_time_constant=0.05,
        max_rate=0.30,
        innovation_limit=0.30,
        max_vertical_speed=100.0,
    )
    true_hover = 0.40
    dt = 0.02
    velocity = 0.0
    estimator.update(velocity, dt, estimator.estimate, 1.0)
    for _ in range(300):
        command = estimator.estimate
        acceleration = 9.81 * command / true_hover - 9.81
        velocity += acceleration * dt
        estimator.update(velocity, dt, command, 1.0)

    assert estimator.estimate > 0.36
    assert abs(estimator.estimate - true_hover) < 0.04


def test_hover_estimator_recovers_after_nonfinite_velocity():
    estimator = OnlineHoverThrustEstimator(0.3)
    estimator.update(0.1, 0.02, 0.3, 1.0)
    estimator.update(float("nan"), 0.02, 0.3, 1.0)
    assert estimator.previous_vertical_velocity is None
    assert estimator.filtered_acceleration == 0.0
    assert np.isfinite(estimator.estimate)
    estimator.update(0.0, 0.02, 0.3, 1.0)
    assert estimator.previous_vertical_velocity == 0.0


def test_vehicle_callback_validates_twist_before_updating_policy_state():
    module = _load_deployment_module()

    class Stamp:
        def __init__(self, value=0.0):
            self.value = value

        def __eq__(self, other):
            return isinstance(other, Stamp) and self.value == other.value

    class TimeFactory:
        def __new__(cls):
            return Stamp(0.0)

        @staticmethod
        def now():
            return Stamp(2.0)

    module.rospy.Time = TimeFactory
    module.rospy.logwarn_throttle = lambda *_args, **_kwargs: None

    def vector(values):
        return types.SimpleNamespace(x=values[0], y=values[1], z=values[2])

    def odometry(linear, angular):
        pose = types.SimpleNamespace(
            position=vector([0.0, 0.0, 1.0]),
            orientation=types.SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
        )
        twist = types.SimpleNamespace(
            linear=vector(linear), angular=vector(angular)
        )
        return types.SimpleNamespace(
            header=types.SimpleNamespace(stamp=Stamp(1.0), frame_id="map"),
            child_frame_id="base_link",
            pose=types.SimpleNamespace(pose=pose),
            twist=types.SimpleNamespace(twist=twist),
        )

    node = module.FlareMavrosNode.__new__(module.FlareMavrosNode)
    node.lock = threading.Lock()
    node.max_abs_position = 100.0
    node.max_vehicle_speed = 20.0
    node.max_body_rate = 20.0
    node.vehicle_velocity_frame = "world"
    node.expected_frame = "map"
    # A producer that explicitly declares world-frame twist must use the world
    # frame as child_frame_id under this node's fail-closed contract.
    node.expected_vehicle_child_frame = "base_link"
    node.hover_estimator = OnlineHoverThrustEstimator(0.3)
    node.previous_vehicle_stamp = None
    node.vehicle_odom = None
    valid = odometry([0.2, -0.1, 0.3], [0.01, -0.02, 0.03])
    valid.child_frame_id = "map"
    node._vehicle_callback(valid)
    assert np.allclose(node.vehicle_velocity, [0.2, -0.1, 0.3])
    assert np.allclose(node.vehicle_body_rates, [0.01, -0.02, 0.03])
    assert node.vehicle_odom is valid

    node.hover_estimator.previous_vertical_velocity = 0.3
    invalid = odometry([float("nan"), 0.0, 0.0], [0.0, 0.0, 0.0])
    invalid.child_frame_id = "map"
    node._vehicle_callback(invalid)
    assert node.vehicle_odom is valid
    assert node.hover_estimator.previous_vertical_velocity is None


def test_vehicle_callback_rejects_twist_frame_mismatch():
    module = _load_deployment_module()
    module.rospy.logwarn_throttle = lambda *_args, **_kwargs: None
    node = module.FlareMavrosNode.__new__(module.FlareMavrosNode)
    node.expected_frame = "map"
    node.expected_vehicle_child_frame = "base_link"
    node.vehicle_velocity_frame = "body"
    message = types.SimpleNamespace(
        header=types.SimpleNamespace(frame_id="map"),
        child_frame_id="odom",
    )
    node.vehicle_odom = None
    node._vehicle_callback(message)
    assert node.vehicle_odom is None


def test_cable_rate_uses_payload_source_timestamp_and_is_held_between_samples():
    module = _load_deployment_module()

    class Duration:
        def __init__(self, value):
            self.value = value

        def to_sec(self):
            return self.value

    class Stamp:
        def __init__(self, value):
            self.value = value

        def __sub__(self, other):
            return Duration(self.value - other.value)

    def odometry(position):
        point = types.SimpleNamespace(
            x=float(position[0]), y=float(position[1]), z=float(position[2])
        )
        quaternion = types.SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0)
        pose = types.SimpleNamespace(position=point, orientation=quaternion)
        return types.SimpleNamespace(pose=types.SimpleNamespace(pose=pose))

    node = module.FlareMavrosNode.__new__(module.FlareMavrosNode)
    node.vehicle_odom = odometry([0.0, 0.0, 0.0])
    node.previous_cable_angle = None
    node.previous_cable_stamp = None
    node.cable_angle_velocity = np.zeros(2, dtype=np.float32)
    node._update_cable_rate_from_payload_sample(
        np.asarray([0.0, 0.0, -1.0]), Stamp(1.0)
    )
    node._update_cable_rate_from_payload_sample(
        np.asarray([math.tan(0.04), 0.0, -1.0]), Stamp(1.04)
    )
    assert np.allclose(node.cable_angle_velocity, [1.0, 0.0], atol=1e-5)

    node.payload_odom = odometry([math.tan(0.04), 0.0, -1.0])
    node.waypoints = [np.asarray([0.0, 0.0, -1.0])]
    node.waypoint_index = 0
    node.policy_schema_version = 3
    node.num_obs = 54
    node.scales = {
        "rel_pos_xy": 0.5,
        "rel_pos_z": 1.0,
        "cable_position": 1.5,
        "lin_vel_xy": 0.75,
        "lin_vel_z": 0.75,
        "cable_angle": 2.0,
        "cable_angle_vel": 0.5,
    }
    node.payload_velocity = np.zeros(3, dtype=np.float32)
    node.vehicle_velocity = np.zeros(3, dtype=np.float32)
    node.vehicle_body_rates = np.zeros(3, dtype=np.float32)
    node.last_setpoint = np.asarray([0.3, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    node.policy_hover_thrust = 0.3
    node.action_history_steps = 4
    node.raw_action_history = np.zeros((4, 5), dtype=np.float32)
    node._build_observation()
    node._build_observation()
    assert np.allclose(node.cable_angle_velocity, [1.0, 0.0], atol=1e-5)


def test_path_callback_rejects_wrong_world_frame():
    module = _load_deployment_module()
    module.rospy.logerr = lambda *_args, **_kwargs: None
    module.rospy.loginfo = lambda *_args, **_kwargs: None

    def pose(frame, xyz):
        point = types.SimpleNamespace(x=xyz[0], y=xyz[1], z=xyz[2])
        return types.SimpleNamespace(
            header=types.SimpleNamespace(frame_id=frame),
            pose=types.SimpleNamespace(position=point),
        )

    node = module.FlareMavrosNode.__new__(module.FlareMavrosNode)
    node.lock = threading.Lock()
    node.expected_frame = "map"
    node.max_abs_position = 100.0
    node.waypoints = [np.asarray([9.0, 9.0, 9.0])]
    node.waypoint_index = 0
    node.settled_since = None
    wrong = types.SimpleNamespace(
        header=types.SimpleNamespace(frame_id="odom"),
        poses=[pose("odom", [1.0, 2.0, 3.0])],
    )
    node._path_callback(wrong)
    assert np.allclose(node.waypoints[0], [9.0, 9.0, 9.0])

    correct = types.SimpleNamespace(
        header=types.SimpleNamespace(frame_id="map"),
        poses=[pose("map", [1.0, 2.0, 3.0])],
    )
    node._path_callback(correct)
    assert np.allclose(node.waypoints[0], [1.0, 2.0, 3.0])


def test_schema_v3_observation_uses_measurable_cable_vector_not_next_waypoint():
    module = _load_deployment_module()
    node = module.FlareMavrosNode.__new__(module.FlareMavrosNode)

    def odometry(position):
        point = types.SimpleNamespace(
            x=float(position[0]), y=float(position[1]), z=float(position[2])
        )
        quaternion = types.SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0)
        pose = types.SimpleNamespace(position=point, orientation=quaternion)
        return types.SimpleNamespace(pose=types.SimpleNamespace(pose=pose))

    node.vehicle_odom = odometry([1.0, 2.0, 3.0])
    node.payload_odom = odometry([1.1, 1.8, 2.5])
    node.waypoints = [
        np.asarray([1.4, 2.0, 2.6]),
        np.asarray([-100.0, 100.0, 50.0]),
    ]
    node.waypoint_index = 0
    node.policy_schema_version = 3
    node.num_obs = 54
    node.scales = {
        "rel_pos_xy": 0.5,
        "rel_pos_z": 1.0,
        "cable_position": 1.5,
        "lin_vel_xy": 0.75,
        "lin_vel_z": 0.75,
        "cable_angle": 2.0,
        "cable_angle_vel": 0.5,
    }
    node.payload_velocity = np.asarray([0.1, -0.2, 0.3], dtype=np.float32)
    node.last_setpoint = np.asarray([0.3, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    node.previous_cable_angle = None
    node.cable_angle_velocity = np.zeros(2, dtype=np.float32)
    node.control_rate = 100.0
    node.vehicle_velocity = np.asarray([0.2, 0.0, -0.1], dtype=np.float32)
    node.vehicle_body_rates = np.asarray([0.01, -0.02, 0.03], dtype=np.float32)
    node.policy_hover_thrust = 0.31
    node.action_history_steps = 4
    node.raw_action_history = np.zeros((4, 5), dtype=np.float32)

    observation, _ = node._build_observation()

    expected_cable = 1.5 * np.asarray([0.1, -0.2, -0.5])
    assert np.allclose(observation[3:6], expected_cable)
    # The deliberately extreme next waypoint must not enter schema v3.
    assert np.max(np.abs(observation[3:6])) < 1.0


def test_schema_v4_observation_contains_wrapped_commanded_yaw_error():
    module = _load_deployment_module()
    node = module.FlareMavrosNode.__new__(module.FlareMavrosNode)

    def odometry(position, yaw=0.0):
        point = types.SimpleNamespace(
            x=float(position[0]), y=float(position[1]), z=float(position[2])
        )
        quaternion = types.SimpleNamespace(
            x=0.0,
            y=0.0,
            z=math.sin(0.5 * yaw),
            w=math.cos(0.5 * yaw),
        )
        pose = types.SimpleNamespace(position=point, orientation=quaternion)
        return types.SimpleNamespace(pose=types.SimpleNamespace(pose=pose))

    node.vehicle_odom = odometry([0.0, 0.0, 1.0], yaw=math.radians(170.0))
    node.payload_odom = odometry([0.0, 0.0, 0.5])
    node.waypoints = [np.asarray([0.0, 0.0, 0.5])]
    node.waypoint_yaws = [math.radians(-170.0)]
    node.held_yaw = None
    node.waypoint_index = 0
    node.policy_schema_version = 4
    node.num_obs = 56
    node.scales = {
        "rel_pos_xy": 0.5,
        "rel_pos_z": 1.0,
        "cable_position": 1.5,
        "lin_vel_xy": 0.75,
        "lin_vel_z": 0.75,
        "cable_angle": 2.0,
        "cable_angle_vel": 0.5,
    }
    node.payload_velocity = np.zeros(3, dtype=np.float32)
    node.last_setpoint = np.asarray([0.3, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    node.previous_cable_angle = None
    node.cable_angle_velocity = np.zeros(2, dtype=np.float32)
    node.vehicle_velocity = np.zeros(3, dtype=np.float32)
    node.vehicle_body_rates = np.zeros(3, dtype=np.float32)
    node.policy_hover_thrust = 0.31
    node.action_history_steps = 4
    node.raw_action_history = np.zeros((4, 5), dtype=np.float32)

    observation, _ = node._build_observation()
    expected_error = math.radians(20.0)
    assert observation.shape == (56,)
    assert np.allclose(
        observation[34:36],
        [math.sin(expected_error), math.cos(expected_error)],
        atol=1e-6,
    )


def load_tests(_loader, _tests, _pattern):
    suite = unittest.TestSuite()
    for name, value in sorted(globals().items()):
        if name.startswith("test_") and callable(value):
            suite.addTest(unittest.FunctionTestCase(value, description=name))
    return suite


if __name__ == "__main__":
    unittest.main()
