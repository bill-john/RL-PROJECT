import copy
import tempfile
import unittest
from pathlib import Path

import torch

from waypoint_passing_eval import (
    DEFAULT_THRESHOLDS,
    EpisodeAccumulator,
    FixedMassStepController,
    _observation_config_for_case,
    build_evaluation_cases,
    configure_env_for_case,
    evaluate_acceptance,
    load_current_training_configs,
    resolve_checkpoint,
    validate_policy_contract,
)


def _env_cfg():
    return {
        "action_interface": "px4_attitude_v1",
        "policy_schema_version": 3,
        "policy_control_rate_hz": 100.0,
        "quaternion_order": "wxyz",
        "world_body_frames": "ENU_FLU",
        "thrust_action_mapping": "hover_centered",
        "num_actions": 5,
        "policy_action_history_steps": 4,
        "simulate_action_latency": True,
        "curriculum": {"enabled": True},
        "domain_randomization": {
            "enabled": True,
            "vehicle_mass_range": [0.25, 0.38],
            "vehicle_inertia_scale_range": [0.75, 1.30],
            "payload_mass_range": [0.045, 0.110],
            "cable_length_range": [0.40, 0.56],
            "motor_strength_range": [0.90, 1.10],
            "per_motor_strength_range": [0.97, 1.03],
            "motor_time_constant_range": [0.0, 0.03],
            "action_latency_steps_range": [0, 2],
            "initial_state_randomization": {
                "position_offset_max_m": [0.08, 0.08, 0.05],
                "attitude_max_deg": [6.0, 6.0, 10.0],
            },
            "hover_thrust_estimator": {
                "enabled": True,
                "initial_error_range": [-0.02, 0.02],
            },
            "inflight_payload_mass_change": {
                "enabled": True,
                "first_event_time_range_s": [3.0, 7.0],
                "step_range_kg": [0.015, 0.040],
            },
        },
    }


def test_policy_contract_checks_semantics_not_only_tensor_shapes():
    env_cfg = _env_cfg()
    validate_policy_contract(env_cfg, {"num_obs": 54, "num_privileged_obs": 65})
    broken = copy.deepcopy(env_cfg)
    broken["quaternion_order"] = "xyzw"
    try:
        validate_policy_contract(
            broken, {"num_obs": 54, "num_privileged_obs": 65}
        )
    except ValueError as error:
        assert "quaternion_order" in str(error)
    else:
        raise AssertionError("a semantic policy mismatch was accepted")


def test_checked_in_teacher_evaluation_config_is_schema_v4():
    env_cfg, obs_cfg, _, _, train_cfg = load_current_training_configs()
    assert env_cfg["policy_schema_version"] == 4
    assert obs_cfg["num_obs"] == 56
    assert obs_cfg["num_privileged_obs"] == 67
    assert env_cfg["curriculum"]["stage_order"][-3:] == [
        "mass_change",
        "inertia",
        "generalization",
    ]
    assert env_cfg["curriculum"]["initial_factors"]["inertia"] == 0.0
    assert env_cfg["domain_randomization"]["vehicle_inertia_scale_range"] == [
        0.35,
        5.00,
    ]
    assert train_cfg["runner"]["max_iterations"] == 1600
    assert train_cfg["runner"]["checkpoint_score"]["target_rmse_m"] == 0.65


def test_latest_checkpoint_selection_is_numeric_and_ignores_malformed_names():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        for name in ("model_9.pt", "model_100.pt", "model_bad.pt"):
            (root / name).touch()
        path, iteration = resolve_checkpoint(root, -1)
        assert path.name == "model_100.pt"
        assert iteration == 100


def test_named_accepted_checkpoint_can_be_selected_explicitly():
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "model_accepted.pt").touch()
        path, label = resolve_checkpoint(root, "model_accepted.pt")
        assert path.name == "model_accepted.pt"
        assert label == "accepted"


def test_evaluation_matrix_contains_fixed_dynamic_and_held_out_cases():
    env_cfg = _env_cfg()
    cases = {case.name: case for case in build_evaluation_cases(env_cfg, "all")}
    assert len(cases) == 19
    assert cases["mass_min"].physics == {
        "vehicle_mass": 0.25,
        "payload_mass": 0.045,
    }
    assert cases["inertia_min"].physics == {"vehicle_inertia_scale": 0.75}
    assert cases["inertia_max"].physics == {"vehicle_inertia_scale": 1.30}
    assert cases["combined_worst"].latency_steps == 2
    assert cases["combined_worst"].physics["motor_time_constant"] == 0.03
    assert cases["combined_worst"].physics["vehicle_inertia_scale"] == 1.30
    assert cases["combined_worst"].motor_imbalance == (0.97, 1.03, 0.97, 1.03)
    assert cases["combined_worst"].initial_attitude_deg == (6.0, -6.0, 10.0)
    assert cases["mass_step_up"].mass_step_kg == 0.040
    assert cases["mass_step_down"].mass_step_kg == -0.040
    assert cases["wheelbase_max"].physics == {"wheelbase": 0.22627417}
    assert cases["motor_kv_min"].physics == {"motor_kv": 1700.0}
    assert cases["held_out_worst"].held_out is True
    assert cases["held_out_worst"].physics["vehicle_mass"] > 0.38
    assert cases["held_out_worst"].physics["motor_strength"] < 0.90
    assert cases["held_out_worst"].physics["motor_time_constant"] > 0.03
    assert cases["held_out_worst"].physics["vehicle_inertia_scale"] > 1.30
    assert cases["held_out_worst"].initial_position_offset_m[0] > 0.08
    assert cases["sensor_noise"].observation_noise_scale == 1.0
    assert cases["full_domain"].observation_noise_scale == 1.0
    assert cases["held_out_worst"].observation_noise_scale == 1.25


def test_case_configuration_is_isolated_and_disables_unrequested_variation():
    original = _env_cfg()
    cases = {case.name: case for case in build_evaluation_cases(original, "all")}
    configured = configure_env_for_case(original, cases["mass_max"])
    domain = configured["domain_randomization"]
    assert domain["vehicle_mass_range"] == [0.38, 0.38]
    assert domain["payload_mass_range"] == [0.110, 0.110]
    assert "cable_length_range" not in domain
    assert domain["action_latency_steps_range"] == [0, 0]
    assert domain["inflight_payload_mass_change"]["enabled"] is False
    assert domain["hover_thrust_estimator"]["initial_error_range"] == [0.0, 0.0]
    assert configured["curriculum"]["enabled"] is False
    assert original["curriculum"]["enabled"] is True
    assert original["domain_randomization"]["payload_mass_range"] == [0.045, 0.110]

    full = configure_env_for_case(original, cases["full_domain"])
    assert full["domain_randomization"]["inflight_payload_mass_change"]["enabled"]
    assert full["domain_randomization"]["payload_mass_range"] == [0.045, 0.110]
    assert full["evaluate_observation_noise"] is True


def test_sensor_noise_stress_scales_a_copy_without_mutating_training_config():
    obs_cfg = {
        "observation_noise": {
            "enabled": True,
            "rel_pos_std_m": 0.01,
            "cable_angle_std_deg": 0.3,
        }
    }
    cases = {case.name: case for case in build_evaluation_cases(_env_cfg(), "all")}
    held_out = _observation_config_for_case(obs_cfg, cases["held_out_worst"])
    assert held_out["observation_noise"]["rel_pos_std_m"] == 0.0125
    assert held_out["observation_noise"]["cable_angle_std_deg"] == 0.375
    assert obs_cfg["observation_noise"]["rel_pos_std_m"] == 0.01


class _Link:
    def __init__(self, idx):
        self.idx_local = idx


class _MassRecordingDrone:
    def __init__(self):
        self.calls = []

    def set_mass_shift(self, value, links_idx_local, envs_idx):
        self.calls.append((value.clone(), list(links_idx_local), envs_idx.clone()))


class _MassStepEnv:
    def __init__(self):
        self.dt = 0.1
        self.num_envs = 2
        self.device = torch.device("cpu")
        self.episode_length_buf = torch.tensor([50, 49])
        self.payload_mass = torch.tensor([0.068, 0.068])
        self.vehicle_mass = torch.tensor([0.300, 0.300])
        self.nominal_payload_mass = 0.068
        self.nominal_vehicle_mass = 0.300
        self.policy_hover_thrust = torch.tensor([0.29, 0.29])
        self.episode_mass_change_count = torch.zeros(2, dtype=torch.long)
        self.episode_mass_increase_count = torch.zeros(2, dtype=torch.long)
        self.episode_mass_decrease_count = torch.zeros(2, dtype=torch.long)
        self.base_link = _Link(1)
        self.payload_link = _Link(65)
        self.drone = _MassRecordingDrone()
        self.truth_updates = []

    def _calculate_true_hover_thrust(self, env_ids):
        self.truth_updates.append(env_ids.clone())


def test_fixed_mass_step_changes_physics_without_leaking_into_policy_estimate():
    env = _MassStepEnv()
    controller = FixedMassStepController(env, 0.04, event_time_s=5.0)
    old_policy_estimate = env.policy_hover_thrust.clone()
    controller.before_step()
    assert torch.allclose(env.payload_mass, torch.tensor([0.108, 0.068]))
    assert torch.equal(env.policy_hover_thrust, old_policy_estimate)
    assert torch.equal(env.episode_mass_change_count, torch.tensor([1, 0]))
    assert torch.equal(env.episode_mass_increase_count, torch.tensor([1, 0]))
    assert len(env.drone.calls) == 1
    submitted, links, env_ids = env.drone.calls[0]
    assert links == [1, 65]
    assert torch.equal(env_ids, torch.tensor([0]))
    assert torch.allclose(submitted, torch.tensor([[0.0, 0.04]]))

    controller.after_step(torch.tensor([True, False]))
    assert controller.applied.tolist() == [False, False]


class _MetricEnv:
    def __init__(self):
        self.num_envs = 2
        self.device = torch.device("cpu")
        self.dt = 0.1
        self.rel_pos_payload = torch.tensor([[3.0, 4.0, 0.2], [0.0, 0.0, -0.4]])
        self.payload_lin_vel = torch.tensor([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
        self.cable_angle = torch.tensor([[0.1, 0.0], [0.0, 0.2]])
        self.desired_tilt = torch.tensor([0.2, 0.3])
        self.policy_hover_thrust = torch.tensor([0.30, 0.35])
        self.true_hover_thrust = torch.tensor([0.32, 0.32])
        self.reached_target_mask = torch.tensor([1.0, 0.0])
        self.termination_tilt = torch.tensor([False, False])
        self.termination_position = torch.tensor([False, True])
        self.termination_ground = torch.tensor([False, False])
        self.termination_swing_count = torch.tensor([False, False])
        self.termination_cable_angle = torch.tensor([False, False])


def test_episode_accumulator_uses_only_completed_episodes_and_exact_crash_rate():
    env = _MetricEnv()
    accumulator = EpisodeAccumulator(env)
    accumulator.observe(env)
    accumulator.after_step(
        env,
        torch.tensor([True, True]),
        {
            "time_outs": torch.tensor([1.0, 0.0]),
            "episode": {"domain_vehicle_mass": 0.31, "ignored": "not scalar"},
        },
    )
    metrics = accumulator.metrics()
    expected_rmse = ((25.04 + 0.16) / 2.0) ** 0.5
    assert abs(metrics["position_rmse_m"] - expected_rmse) < 1e-6
    # The reached bit belongs to a terminal transition and therefore does not
    # count: scenario1_env deliberately does not advance targets on a done.
    assert metrics["settled_waypoints_per_episode"] == 0.0
    assert metrics["crash_rate"] == 0.5
    assert metrics["timeout_rate"] == 0.5
    assert metrics["termination_position_rate"] == 0.5
    assert abs(metrics["domain_vehicle_mass"] - 0.31) < 1e-8
    assert abs(metrics["worst_height_error_m"] - 0.4) < 1e-7


def test_episode_accumulator_prefers_exact_pre_reset_terminal_metrics():
    env = _MetricEnv()
    env.supports_terminal_evaluation_metrics = True
    accumulator = EpisodeAccumulator(env)
    accumulator.observe(env)
    terminal = {
        "env_ids": torch.tensor([0, 1]),
        "position_rmse_m": torch.tensor([0.2, 0.8]),
        "mean_payload_speed_mps": torch.tensor([0.1, 0.3]),
        "mean_cable_angle_rad": torch.tensor([0.05, 0.15]),
        "mean_yaw_error_rad": torch.tensor([0.10, 0.20]),
        "mean_desired_tilt_rad": torch.tensor([0.1, 0.2]),
        "hover_estimator_mae": torch.tensor([0.01, 0.03]),
        "settled_waypoints": torch.tensor([1.0, 2.0]),
        "success_on_terminal_transition": torch.tensor([0.0, 1.0]),
        "episode_length_steps": torch.tensor([10.0, 20.0]),
        "max_height_error_m": torch.tensor([0.4, 0.7]),
        "max_desired_tilt_rad": torch.tensor([0.2, 0.4]),
        "crash": torch.tensor([0.0, 1.0]),
        "timeout": torch.tensor([1.0, 0.0]),
        "termination_tilt": torch.tensor([0.0, 0.0]),
        "termination_position": torch.tensor([0.0, 1.0]),
        "termination_ground": torch.tensor([0.0, 0.0]),
        "termination_swing_count": torch.tensor([0.0, 0.0]),
        "termination_cable_angle": torch.tensor([0.0, 0.0]),
    }
    accumulator.after_step(
        env,
        torch.tensor([True, True]),
        {
            "time_outs": torch.tensor([1.0, 0.0]),
            "terminal_metrics": terminal,
            "episode": {"domain_vehicle_mass": 0.31},
        },
    )
    metrics = accumulator.metrics()
    assert abs(metrics["position_rmse_m"] - 0.5) < 1e-6
    assert abs(metrics["settled_waypoints_per_episode"] - 1.5) < 1e-6
    assert abs(metrics["mean_payload_speed_mps"] - 0.2) < 1e-6
    assert metrics["crash_rate"] == 0.5
    assert metrics["timeout_rate"] == 0.5
    assert abs(metrics["worst_height_error_m"] - 0.7) < 1e-6


def test_acceptance_reports_each_failed_requirement():
    metrics = {
        "position_rmse_m": 0.70,
        "settled_waypoints_per_episode": 0.10,
        "crash_rate": 0.0,
        "mean_payload_speed_mps": 0.30,
        "mean_cable_angle_deg": 10.0,
        "mean_yaw_error_deg": 5.0,
        "hover_estimator_mae": 0.005,
        "worst_height_error_m": 0.8,
    }
    result = evaluate_acceptance(metrics, DEFAULT_THRESHOLDS)
    assert result["passed"] is False
    assert result["checks"]["max_rmse_m"]["passed"] is False
    assert result["checks"]["min_settled_waypoints"]["passed"] is False
    assert result["checks"]["max_crash_rate"]["passed"] is True
    assert "max_height_error_m" not in result["checks"]


def load_tests(_loader, _tests, _pattern):
    suite = unittest.TestSuite()
    for name, value in sorted(globals().items()):
        if name.startswith("test_") and callable(value):
            suite.addTest(unittest.FunctionTestCase(value, description=name))
    return suite


if __name__ == "__main__":
    unittest.main()
