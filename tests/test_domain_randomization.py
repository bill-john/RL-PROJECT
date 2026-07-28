import math
import unittest

import torch

from envs.scenario1_env import HoverEnv


class _Link:
    def __init__(self, idx_local):
        self.idx_local = idx_local


class _RecordingDrone:
    def __init__(self):
        self.n_propellers = 4
        self.mass_calls = []
        self.com_calls = []

    def set_mass_shift(self, value, links_idx_local, envs_idx):
        self.mass_calls.append(
            (value.clone(), list(links_idx_local), envs_idx.clone())
        )

    def set_COM_shift(self, value, links_idx_local, envs_idx):
        self.com_calls.append(
            (value.clone(), list(links_idx_local), envs_idx.clone())
        )


def _make_env():
    env = HoverEnv.__new__(HoverEnv)
    env.device = torch.device("cpu")
    env.eval_mode = False
    env.num_envs = 4
    env.nominal_vehicle_mass = 0.300
    env.nominal_payload_mass = 0.068
    env.nominal_system_mass = 0.3742
    env.nominal_cable_length = 0.480
    env.nominal_wheelbase = 0.22627417
    env.nominal_motor_kv = 1700.0
    env.twr_max = 3.5
    env.min_collective_thrust = 0.0
    env.max_collective_thrust = 1.0
    env.policy_hover_thrust = torch.full((4,), 1.0 / env.twr_max)
    env.true_hover_thrust = torch.full((4,), 1.0 / env.twr_max)
    env.base_init_pos = torch.tensor([0.0, 0.0, 1.0])
    env.vehicle_mass = torch.full((4,), env.nominal_vehicle_mass)
    env.payload_mass = torch.full((4,), env.nominal_payload_mass)
    env.cable_length = torch.full((4,), env.nominal_cable_length)
    env.wheelbase = torch.full((4,), env.nominal_wheelbase)
    env.motor_kv = torch.full((4,), env.nominal_motor_kv)
    env.motor_strength = torch.ones(4)
    env.motor_imbalance = torch.ones((4, 4))
    env.motor_time_constant = torch.zeros(4)
    env.payload_com_offset_local = torch.zeros((4, 3))
    env.payload_init_pos = env.base_init_pos.repeat(4, 1)
    env.payload_init_pos[:, 2] -= env.nominal_cable_length
    env.action_latency_steps = torch.zeros(4, dtype=torch.long)
    env.max_action_latency = 2
    env.simulate_action_latency = True
    env.eval_mode = True
    env.total_control_steps = 0
    env.curriculum_cfg = {}
    env.curriculum_mode = "time"
    env.adaptive_curriculum_factors = {}
    env.PROFILE_FRONTIER = 0
    env.PROFILE_EASY = 1
    env.PROFILE_NOMINAL = 2
    env.PROFILE_BOUNDARY = 3
    env.episode_profile = torch.zeros(4, dtype=torch.long)
    env.episode_curriculum_factors = {
        name: torch.ones(4)
        for name in (
            "command",
            "vehicle_mass",
            "payload_mass",
            "cable_length",
            "motor_strength",
            "latency",
            "mass_change",
            "generalization",
        )
    }
    env.base_link = _Link(1)
    env.payload_link = _Link(65)
    env.drone = _RecordingDrone()
    env.domain_rand_cfg = {
        "enabled": True,
        "vehicle_mass_range": [0.25, 0.38],
        "payload_mass_range": [0.045, 0.110],
        "cable_length_range": [0.40, 0.56],
        "motor_strength_range": [0.90, 1.10],
        "per_motor_strength_range": [0.97, 1.03],
        "motor_time_constant_range": [0.0, 0.03],
        "action_latency_steps_range": [0, 2],
    }
    return env


def test_randomization_changes_only_reset_subset_and_stays_in_range():
    torch.manual_seed(7)
    env = _make_env()
    reset_ids = torch.tensor([1, 3], dtype=torch.long)
    env._randomize_physics(reset_ids)

    assert torch.equal(env.vehicle_mass[[0, 2]], torch.tensor([0.3, 0.3]))
    assert torch.equal(env.payload_mass[[0, 2]], torch.tensor([0.068, 0.068]))
    assert torch.equal(env.cable_length[[0, 2]], torch.tensor([0.48, 0.48]))
    assert bool(torch.all((env.vehicle_mass[reset_ids] >= 0.25) & (env.vehicle_mass[reset_ids] <= 0.38)))
    assert bool(torch.all((env.payload_mass[reset_ids] >= 0.045) & (env.payload_mass[reset_ids] <= 0.110)))
    assert bool(torch.all((env.cable_length[reset_ids] >= 0.40) & (env.cable_length[reset_ids] <= 0.56)))
    assert bool(torch.all((env.motor_strength[reset_ids] >= 0.90) & (env.motor_strength[reset_ids] <= 1.10)))
    assert bool(torch.all((env.motor_time_constant[reset_ids] >= 0.0) & (env.motor_time_constant[reset_ids] <= 0.03)))
    assert torch.allclose(
        torch.mean(env.motor_imbalance[reset_ids], dim=1),
        torch.ones(len(reset_ids)),
        atol=1e-6,
    )
    expected_hover = (
        env.nominal_system_mass
        + env.vehicle_mass[reset_ids]
        - env.nominal_vehicle_mass
        + env.payload_mass[reset_ids]
        - env.nominal_payload_mass
    ) / (env.nominal_system_mass * env.twr_max * env.motor_strength[reset_ids])
    assert torch.allclose(env.true_hover_thrust[reset_ids], expected_hover)
    # Physics randomization must not leak the exact mass into the policy-side
    # decoding center; only the online estimator is allowed to move it.
    assert torch.allclose(
        env.policy_hover_thrust[reset_ids], torch.full((2,), 1.0 / env.twr_max)
    )
    assert bool(torch.all((env.action_latency_steps[reset_ids] >= 0) & (env.action_latency_steps[reset_ids] <= 2)))

    # Long cables lift the vehicle reference while keeping the payload start
    # height inside the workspace.
    reset_base_z = (
        env.base_init_pos[2]
        + env.cable_length[reset_ids]
        - env.nominal_cable_length
    )
    measured_length = reset_base_z - env.payload_init_pos[reset_ids, 2]
    assert torch.allclose(measured_length, env.cable_length[reset_ids])
    assert torch.allclose(
        env.payload_com_offset_local[reset_ids, 2],
        -(env.cable_length[reset_ids] - env.nominal_cable_length),
    )


def test_wheelbase_authority_accepts_a_partial_reset_batch():
    env = _make_env()
    env.wheelbase[:] = torch.tensor([0.25, 0.30, 0.40, 0.55])
    reset_ids = torch.tensor([3], dtype=torch.long)
    motor_thrust = torch.tensor([[0.25, 0.35, 0.15, 0.25]])

    effective = env._effective_motor_thrust(motor_thrust, reset_ids)

    assert effective.shape == (1, 4)
    assert torch.allclose(torch.mean(effective, dim=1), torch.tensor([0.25]))


def test_mass_shift_is_absolute_not_accumulated_across_resets():
    torch.manual_seed(11)
    env = _make_env()
    reset_ids = torch.tensor([1, 3], dtype=torch.long)
    env._randomize_physics(reset_ids)
    env._randomize_physics(reset_ids)

    submitted_shift, links, submitted_ids = env.drone.mass_calls[-1]
    expected_shift = torch.stack(
        (
            env.vehicle_mass[reset_ids] - env.nominal_vehicle_mass,
            env.payload_mass[reset_ids] - env.nominal_payload_mass,
        ),
        dim=1,
    )
    assert torch.allclose(submitted_shift, expected_shift)
    assert links == [env.base_link.idx_local, env.payload_link.idx_local]
    assert torch.equal(submitted_ids, reset_ids)


def test_randomization_is_reproducible_with_torch_seed():
    reset_ids = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    samples = []
    for _ in range(2):
        torch.manual_seed(1234)
        env = _make_env()
        env._randomize_physics(reset_ids)
        samples.append(
            torch.stack(
                (env.vehicle_mass, env.payload_mass, env.cable_length, env.motor_strength),
                dim=1,
            )
        )
    assert torch.equal(samples[0], samples[1])


def test_inflight_payload_change_updates_physics_but_not_estimator_oracle():
    torch.manual_seed(19)
    env = _make_env()
    env.inflight_mass_cfg = {
        "enabled": True,
        "step_range_kg": [0.02, 0.02],
        "max_events_per_episode": 1,
    }
    env.episode_length_buf = torch.tensor([10, 10, 10, 10], dtype=torch.long)
    env.next_mass_change_step = torch.tensor([99, 10, 99, 10], dtype=torch.long)
    env.max_episode_length = 1000
    env.episode_mass_change_count = torch.zeros(4, dtype=torch.int32)
    env.episode_mass_increase_count = torch.zeros(4, dtype=torch.int32)
    env.episode_mass_decrease_count = torch.zeros(4, dtype=torch.int32)
    old_mass = env.payload_mass.clone()
    old_estimate = env.policy_hover_thrust.clone()

    env._apply_inflight_mass_changes()

    due = torch.tensor([1, 3])
    assert bool(torch.all(torch.abs(env.payload_mass[due] - old_mass[due]) > 0.0))
    assert torch.equal(env.policy_hover_thrust, old_estimate)
    assert int(env.episode_mass_change_count[due].sum()) == 2
    assert len(env.drone.mass_calls) == 1


def test_attitude_and_thrust_safety_rewards_are_dense_and_scaled():
    env = HoverEnv.__new__(HoverEnv)
    env.reward_cfg = {
        "desired_tilt_reference_deg": 20.0,
        "safe_desired_tilt_deg": 25.0,
        "unsafe_tilt_normalization_deg": 10.0,
        "safe_collective_thrust_min": 0.15,
        "safe_collective_thrust_max": 0.70,
    }
    env.desired_tilt = torch.deg2rad(torch.tensor([0.0, 20.0, 35.0]))
    env.collective_thrust = torch.tensor([0.0, 0.3, 1.0])

    assert torch.allclose(
        env._reward_desired_tilt(),
        torch.tensor([0.0, 1.0, (35.0 / 20.0) ** 2]),
        atol=1e-6,
    )
    assert torch.allclose(
        env._reward_unsafe_desired_tilt(), torch.tensor([0.0, 0.0, 1.0]), atol=1e-6
    )
    assert torch.allclose(
        env._reward_thrust_saturation(), torch.tensor([1.0, 0.0, 1.0]), atol=1e-6
    )


def test_progress_and_settled_waypoint_rewards_drive_motion_and_completion():
    env = HoverEnv.__new__(HoverEnv)
    env.dt = 0.01
    env.reward_cfg = {"progress_velocity_clip": 2.0}
    env.last_rel_pos_payload = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    env.rel_pos_payload = torch.tensor([[0.99, 0.0, 0.0], [1.01, 0.0, 0.0]])
    env.reached_target_mask = torch.tensor([0.0, 1.0])

    assert torch.allclose(env._reward_progress(), torch.tensor([1.0, -1.0]), atol=1e-5)
    assert torch.equal(env._reward_waypoint(), torch.tensor([0.0, 1.0]))

    env.reward_cfg.update(
        {
            "target_velocity_gain": 1.0,
            "target_velocity_max": 1.0,
            "velocity_tracking_lambda": 1.0,
        }
    )
    env.rel_pos_payload = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    env.payload_lin_vel = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    assert torch.allclose(
        env._reward_velocity_tracking(), torch.tensor([1.0, math.exp(-1.0)])
    )


def test_curriculum_ramps_from_warmup_to_full_task():
    env = HoverEnv.__new__(HoverEnv)
    env.eval_mode = False
    env.curriculum_cfg = {"enabled": True, "warmup_steps": 20, "ramp_steps": 80}

    env.total_control_steps = 0
    assert env._curriculum_factor() == 0.0
    env.total_control_steps = 60
    assert abs(env._curriculum_factor() - 0.5) < 1e-12
    env.total_control_steps = 100
    assert env._curriculum_factor() == 1.0


def test_split_curriculum_delays_domain_and_mass_changes():
    env = HoverEnv.__new__(HoverEnv)
    env.eval_mode = False
    env.curriculum_cfg = {
        "enabled": True,
        "command_warmup_steps": 30,
        "command_ramp_steps": 70,
        "domain_warmup_steps": 70,
        "domain_ramp_steps": 80,
        "mass_change_warmup_steps": 100,
        "mass_change_ramp_steps": 50,
    }
    env.total_control_steps = 90
    assert abs(env._curriculum_factor("command") - 60.0 / 70.0) < 1e-12
    assert abs(env._curriculum_factor("domain") - 20.0 / 80.0) < 1e-12
    assert env._curriculum_factor("mass_change") == 0.0
    env.total_control_steps = 150
    assert env._curriculum_factor("command") == 1.0
    assert env._curriculum_factor("domain") == 1.0
    assert env._curriculum_factor("mass_change") == 1.0
    env.eval_mode = True
    env.total_control_steps = 0
    assert env._curriculum_factor() == 1.0


def test_performance_curriculum_factors_are_runner_controlled_and_separate():
    env = HoverEnv.__new__(HoverEnv)
    env.eval_mode = False
    env.curriculum_cfg = {"enabled": True, "mode": "performance"}
    env.curriculum_mode = "performance"
    env.adaptive_curriculum_factors = {
        "command": 1.0,
        "vehicle_mass": 0.6,
        "payload_mass": 0.4,
        "cable_length": 0.2,
        "motor_strength": 0.0,
        "latency": 0.0,
        "mass_change": 0.0,
    }

    assert env._curriculum_factor("command") == 1.0
    assert env._curriculum_factor("payload_mass") == 0.4
    assert abs(env._curriculum_factor("domain") - 0.24) < 1e-12
    assert env._curriculum_factor() == 0.0
    env.set_curriculum_factors({"motor_strength": 1.5, "latency": -1.0})
    assert env._curriculum_factor("motor_strength") == 1.0
    assert env._curriculum_factor("latency") == 0.0


def test_mass_change_factor_scales_event_magnitude_and_event_count():
    torch.manual_seed(31)
    env = _make_env()
    env.inflight_mass_cfg = {
        "enabled": True,
        "step_range_kg": [0.02, 0.02],
        "max_events_per_episode": 2,
    }
    env.episode_curriculum_factors["mass_change"][:] = 0.25
    env.episode_length_buf = torch.tensor([10, 10, 10, 10], dtype=torch.long)
    env.next_mass_change_step = torch.tensor([99, 10, 99, 99], dtype=torch.long)
    env.max_episode_length = 1000
    env.episode_mass_change_count = torch.zeros(4, dtype=torch.int32)
    env.episode_mass_increase_count = torch.zeros(4, dtype=torch.int32)
    env.episode_mass_decrease_count = torch.zeros(4, dtype=torch.int32)
    old_mass = env.payload_mass.clone()

    env._apply_inflight_mass_changes()

    assert abs(float(torch.abs(env.payload_mass[1] - old_mass[1])) - 0.005) < 1e-6
    # ceil(0.25 * 2) == 1, so no second event is scheduled.
    assert int(env.next_mass_change_step[1]) == env.max_episode_length + 1


def test_waypoint_sampling_is_local_and_never_jumps_across_workspace():
    torch.manual_seed(37)
    env = HoverEnv.__new__(HoverEnv)
    env.device = torch.device("cpu")
    env.num_envs = 512
    env.eval_mode = False
    env.base_init_pos = torch.tensor([0.0, 0.0, 1.0])
    env.nominal_cable_length = 0.48
    env.command_cfg = {
        "pos_x_range": [-1.5, 1.5],
        "pos_y_range": [-1.5, 1.5],
        "pos_z_range": [0.5, 1.5],
        "max_waypoint_step_xy": 1.25,
        "max_waypoint_step_z": 0.5,
    }
    env.curriculum_cfg = {"enabled": True, "initial_command_scale": 0.2}
    env.curriculum_mode = "performance"
    env.adaptive_curriculum_factors = {"command": 1.0}
    env.domain_rand_cfg = {"easy_command_factor": 0.25}
    env.PROFILE_EASY = 1
    env.episode_profile = torch.zeros(env.num_envs, dtype=torch.long)
    env.episode_curriculum_factors = {"command": torch.ones(env.num_envs)}
    env.commands = torch.zeros((env.num_envs, 3))
    env.commands[:, 2] = 0.52
    env.next_commands = env.commands.clone()
    env.command_yaw = torch.zeros(env.num_envs)
    env.next_command_yaw = env.command_yaw.clone()
    ids = torch.arange(env.num_envs)

    env._resample_commands(ids)
    env._resample_commands(ids)
    delta = torch.abs(env.next_commands - env.commands)

    assert bool(torch.all(delta[:, :2] <= 1.25 + 1e-6))
    assert bool(torch.all(delta[:, 2] <= 0.50 + 1e-6))
    assert bool(torch.all((env.next_commands[:, :2] >= -1.5) & (env.next_commands[:, :2] <= 1.5)))


def test_waypoint_requires_consecutive_settle_hold_steps():
    env = HoverEnv.__new__(HoverEnv)
    env.env_cfg = {
        "at_target_threshold": 0.15,
        "at_target_payload_speed_threshold": 0.15,
        "at_target_swing_angle_deg": 5.0,
        "at_target_swing_rate_threshold": 0.2,
    }
    env.rel_pos_payload = torch.zeros((2, 3))
    env.payload_lin_vel = torch.zeros((2, 3))
    env.cable_angle = torch.zeros((2, 2))
    env.cable_angle_vel = torch.zeros((2, 2))
    env.command_yaw = torch.zeros(2)
    env.base_euler = torch.zeros((2, 3))
    env.settle_counter = torch.zeros(2, dtype=torch.long)
    env.settle_hold_steps = 3
    env.episode_settle_condition_sum = torch.zeros(2)

    assert len(env._at_target()) == 0
    assert len(env._at_target()) == 0
    assert torch.equal(env._at_target(), torch.tensor([0, 1]))
    env.payload_lin_vel[1, 0] = 0.2
    reached = env._at_target()
    assert torch.equal(reached, torch.tensor([0]))
    assert int(env.settle_counter[1]) == 0


def test_schema_v4_observation_exposes_yaw_motion_hover_and_latency_history():
    env = HoverEnv.__new__(HoverEnv)
    env.num_envs = 2
    env.num_obs = 56
    env.num_privileged_obs = None
    env.eval_mode = False
    env.observation_noise_cfg = {"enabled": False}
    env.obs_scales = {
        "rel_pos_xy": 0.5,
        "rel_pos_z": 1.0,
        "cable_position": 1.5,
        "lin_vel_xy": 0.75,
        "lin_vel_z": 0.75,
        "vehicle_lin_vel": 0.5,
        "body_rate": 0.2,
        "cable_angle": 2.0,
        "cable_angle_vel": 0.5,
    }
    env.rel_pos_payload = torch.tensor([[0.2, -0.4, 0.1]]).repeat(2, 1)
    env.payload_pos = torch.tensor([[0.1, -0.2, 0.5]]).repeat(2, 1)
    env.base_pos = torch.tensor([[0.0, 0.0, 1.0]]).repeat(2, 1)
    env.payload_lin_vel = torch.tensor([[0.1, 0.2, -0.3]]).repeat(2, 1)
    env.base_quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(2, 1)
    env.base_euler = torch.zeros((2, 3))
    env.command_yaw = torch.tensor([math.pi / 2.0, -math.pi / 2.0])
    env.last_setpoint = torch.tensor([[0.3, 1.0, 0.0, 0.0, 0.0]]).repeat(2, 1)
    env.cable_angle = torch.tensor([[0.05, -0.04]]).repeat(2, 1)
    env.cable_angle_vel = torch.tensor([[0.1, -0.2]]).repeat(2, 1)
    env.base_lin_vel = torch.tensor([[0.2, 0.0, -0.1]]).repeat(2, 1)
    env.base_ang_vel = torch.tensor([[0.01, -0.02, 0.03]]).repeat(2, 1)
    env.policy_hover_thrust = torch.tensor([0.31, 0.32])
    env.vehicle_mass = torch.ones(2)
    env.action_history = torch.arange(40, dtype=torch.float32).reshape(2, 4, 5) / 40.0

    env._compute_observations()

    assert env.obs_buf.shape == (2, 56)
    assert torch.allclose(env.obs_buf[0, 3:6], torch.tensor([0.15, -0.30, -0.75]))
    assert torch.allclose(env.obs_buf[0, 27:30], torch.tensor([0.10, 0.0, -0.05]))
    assert torch.allclose(env.obs_buf[0, 30:33], torch.tensor([0.002, -0.004, 0.006]))
    assert abs(float(env.obs_buf[0, 33]) - 0.31) < 1e-6
    assert torch.allclose(env.obs_buf[0, 34:36], torch.tensor([1.0, 0.0]), atol=1e-6)
    assert torch.allclose(env.obs_buf[1, 34:36], torch.tensor([-1.0, 0.0]), atol=1e-6)
    assert torch.allclose(env.obs_buf[:, 36:56], env.action_history.reshape(2, -1))


def test_initial_pose_randomization_is_factor_gated_and_normalized():
    env = HoverEnv.__new__(HoverEnv)
    env.device = torch.device("cpu")
    env.domain_rand_cfg = {
        "initial_state_randomization": {
            "position_offset_max_m": [0.08, 0.08, 0.05],
            "attitude_max_deg": [6.0, 6.0, 10.0],
        }
    }
    env.base_init_pos = torch.tensor([0.0, 0.0, 1.0])
    env.base_init_quat = torch.tensor([1.0, 0.0, 0.0, 0.0])
    env.PROFILE_FRONTIER = 0
    env.PROFILE_EASY = 1
    env.PROFILE_NOMINAL = 2
    env.PROFILE_BOUNDARY = 3
    env.episode_profile = torch.tensor([0, 1, 3])
    env.episode_curriculum_factors = {
        "initial_state": torch.tensor([1.0, 1.0, 1.0])
    }
    torch.manual_seed(7)
    position, quaternion = env._sample_initial_pose(torch.tensor([0, 1, 2]))
    assert torch.all(torch.abs(position[0] - env.base_init_pos) <= torch.tensor([0.08, 0.08, 0.05]))
    assert torch.equal(position[1], env.base_init_pos)
    assert torch.allclose(torch.abs(position[2] - env.base_init_pos), torch.tensor([0.08, 0.08, 0.05]))
    assert torch.allclose(torch.linalg.vector_norm(quaternion, dim=1), torch.ones(3))


def load_tests(_loader, _tests, _pattern):
    suite = unittest.TestSuite()
    for name, value in sorted(globals().items()):
        if name.startswith("test_") and callable(value):
            suite.addTest(unittest.FunctionTestCase(value, description=name))
    return suite


if __name__ == "__main__":
    unittest.main()
