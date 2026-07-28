"""Visualize or reproducibly benchmark a waypoint-passing checkpoint.

With no ``--suite``/``--cases`` argument this retains the original interactive
viewer behaviour.  Benchmark mode is headless and evaluates completed episodes
against fixed physics cases, the training distribution, and held-out stress.
"""

import argparse
import copy
import csv
import gc
import hashlib
import json
import math
import pickle
import re
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import torch
import yaml

from utils.policy_contract import validate_policy_contract

DEFAULT_THRESHOLDS = {
    "max_rmse_m": 0.65,
    "min_settled_waypoints": 3.00,
    "max_crash_rate": 0.05,
    "max_payload_speed_mps": 0.50,
    "max_cable_angle_deg": 15.0,
    "max_yaw_error_deg": 10.0,
    "max_hover_estimator_mae": 0.02,
    "max_height_error_m": None,
}

_CHECKPOINT_PATTERN = re.compile(r"^model_(\d+)\.pt$")
_PHYSICS_TO_RANGE = {
    "vehicle_mass": "vehicle_mass_range",
    "vehicle_inertia_scale": "vehicle_inertia_scale_range",
    "payload_mass": "payload_mass_range",
    "cable_length": "cable_length_range",
    "motor_strength": "motor_strength_range",
    "motor_time_constant": "motor_time_constant_range",
    "wheelbase": "wheelbase_range_m",
    "motor_kv": "motor_kv_range",
}


@dataclass(frozen=True)
class EvaluationCase:
    name: str
    description: str
    physics: dict = field(default_factory=dict)
    latency_steps: int = 0
    mass_step_kg: float = 0.0
    mass_step_time_s: float = 5.0
    randomized: bool = False
    held_out: bool = False
    motor_imbalance: tuple = ()
    initial_position_offset_m: tuple = ()
    initial_attitude_deg: tuple = ()
    observation_noise_scale: float = 0.0


def resolve_log_dir(exp_name, log_dir=None, logs_root="logs"):
    """Resolve a run directory without silently selecting a run lacking cfgs."""
    if log_dir is not None:
        result = Path(log_dir).expanduser().resolve()
        if not (result / "cfgs.pkl").is_file():
            raise FileNotFoundError(f"cfgs.pkl not found under {result}")
        return result

    candidates = [
        path
        for path in Path(logs_root).glob(f"{exp_name}*")
        if (path / "cfgs.pkl").is_file()
    ]
    if not candidates:
        raise FileNotFoundError(
            "no trained run found; pass --log_dir for a px4_attitude_v1 run"
        )
    return max(candidates, key=lambda path: path.stat().st_mtime).resolve()


def resolve_checkpoint(log_dir, checkpoint=-1):
    """Resolve a numeric iteration or an explicit managed checkpoint path."""
    log_dir = Path(log_dir)
    if isinstance(checkpoint, str):
        try:
            checkpoint = int(checkpoint)
        except ValueError:
            path = Path(checkpoint).expanduser()
            if not path.is_absolute():
                path = log_dir / path
            if not path.is_file() or path.suffix != ".pt":
                raise FileNotFoundError(f"checkpoint not found: {path}")
            match = _CHECKPOINT_PATTERN.match(path.name)
            if match:
                label = int(match.group(1))
            else:
                label = (
                    path.stem[len("model_") :]
                    if path.stem.startswith("model_")
                    else path.stem
                )
            return path.resolve(), label
    if checkpoint >= 0:
        path = log_dir / f"model_{checkpoint}.pt"
        if not path.is_file():
            raise FileNotFoundError(f"checkpoint not found: {path}")
        return path.resolve(), int(checkpoint)

    choices = []
    for path in log_dir.glob("model_*.pt"):
        match = _CHECKPOINT_PATTERN.match(path.name)
        if match:
            choices.append((int(match.group(1)), path))
    if not choices:
        raise FileNotFoundError(f"no model_*.pt checkpoint found under {log_dir}")
    iteration, path = max(choices, key=lambda item: item[0])
    return path.resolve(), iteration


def load_config_bundle(log_dir):
    cfg_path = Path(log_dir) / "cfgs.pkl"
    with cfg_path.open("rb") as stream:
        bundle = pickle.load(stream)
    if not isinstance(bundle, (tuple, list)) or len(bundle) != 5:
        raise ValueError(f"{cfg_path} must contain five configuration dictionaries")
    env_cfg, obs_cfg, reward_cfg, command_cfg, train_cfg = bundle
    validate_policy_contract(env_cfg, obs_cfg)
    return tuple(copy.deepcopy(value) for value in bundle)


def load_current_training_configs(project_root=None):
    """Load the checked-in schema used to benchmark the teacher before training."""
    root = Path(project_root or Path(__file__).resolve().parent)
    with (root / "config/envs/s1_env_config.yaml").open(
        "r", encoding="utf-8"
    ) as stream:
        environment_bundle = yaml.safe_load(stream)
    with (root / "config/train/s1_train_config.yaml").open(
        "r", encoding="utf-8"
    ) as stream:
        train_cfg = yaml.safe_load(stream)
    env_cfg = environment_bundle["env_cfg"]
    obs_cfg = environment_bundle["obs_cfg"]
    reward_cfg = environment_bundle["reward_cfg"]
    command_cfg = environment_bundle["command_cfg"]
    validate_policy_contract(env_cfg, obs_cfg)
    return tuple(
        copy.deepcopy(value)
        for value in (env_cfg, obs_cfg, reward_cfg, command_cfg, train_cfg)
    )


def _ordered_range(domain_cfg, key, default=None):
    values = domain_cfg.get(key, default)
    if not isinstance(values, (tuple, list)) or len(values) != 2:
        raise ValueError(f"domain_randomization.{key} must contain [min, max]")
    lower, upper = float(values[0]), float(values[1])
    if not math.isfinite(lower) or not math.isfinite(upper) or upper < lower:
        raise ValueError(f"domain_randomization.{key} must be finite and ordered")
    return lower, upper


def build_evaluation_cases(env_cfg, suite="core"):
    """Build the documented fixed-domain and held-out evaluation matrix."""
    if suite not in ("core", "recommended", "generalization", "all"):
        raise ValueError(f"unknown evaluation suite: {suite}")
    domain = env_cfg.get("domain_randomization", {})
    vehicle = _ordered_range(domain, "vehicle_mass_range")
    inertia = (
        _ordered_range(domain, "vehicle_inertia_scale_range")
        if domain.get("vehicle_inertia_scale_range") is not None
        else (1.0, 1.0)
    )
    payload = _ordered_range(domain, "payload_mass_range")
    cable = _ordered_range(domain, "cable_length_range")
    motor = _ordered_range(domain, "motor_strength_range")
    motor_tau = _ordered_range(domain, "motor_time_constant_range")
    wheelbase = _ordered_range(
        domain,
        "wheelbase_range_m",
        default=(float(domain.get("nominal_wheelbase_m", 0.22627417)),) * 2,
    )
    motor_kv = _ordered_range(
        domain,
        "motor_kv_range",
        default=(float(domain.get("nominal_motor_kv", 1700.0)),) * 2,
    )
    motor_imbalance = _ordered_range(domain, "per_motor_strength_range")
    latency = _ordered_range(domain, "action_latency_steps_range")
    latency_min, latency_max = int(latency[0]), int(latency[1])
    if latency_min < 0 or latency_max != latency[1]:
        raise ValueError("action latency bounds must be non-negative integers")
    initial_state = domain.get("initial_state_randomization", {})
    initial_position_max = tuple(
        float(value)
        for value in initial_state.get("position_offset_max_m", [0.0, 0.0, 0.0])
    )
    initial_attitude_max = tuple(
        float(value)
        for value in initial_state.get("attitude_max_deg", [0.0, 0.0, 0.0])
    )
    if len(initial_position_max) != 3 or len(initial_attitude_max) != 3:
        raise ValueError("initial-state evaluation bounds must have three axes")

    mass_change_cfg = domain.get("inflight_payload_mass_change", {})
    step_range = mass_change_cfg.get("step_range_kg", [0.015, 0.040])
    if not isinstance(step_range, (tuple, list)) or len(step_range) != 2:
        raise ValueError("inflight mass step range must contain [min, max]")
    mass_step = float(step_range[1])
    first_event_range = mass_change_cfg.get("first_event_time_range_s", [3.0, 8.0])
    event_time = 0.5 * (float(first_event_range[0]) + float(first_event_range[1]))

    cases = {
        "nominal": EvaluationCase(
            "nominal",
            "nominal physics, zero latency, no in-flight mass change",
        ),
        "mass_min": EvaluationCase(
            "mass_min",
            "minimum training vehicle and payload masses",
            {"vehicle_mass": vehicle[0], "payload_mass": payload[0]},
        ),
        "mass_max": EvaluationCase(
            "mass_max",
            "maximum training vehicle and payload masses",
            {"vehicle_mass": vehicle[1], "payload_mass": payload[1]},
        ),
        "inertia_min": EvaluationCase(
            "inertia_min",
            "minimum training vehicle rotational-inertia scale",
            {"vehicle_inertia_scale": inertia[0]},
        ),
        "inertia_max": EvaluationCase(
            "inertia_max",
            "maximum training vehicle rotational-inertia scale",
            {"vehicle_inertia_scale": inertia[1]},
        ),
        "motor_min": EvaluationCase(
            "motor_min",
            "minimum training motor strength",
            {"motor_strength": motor[0]},
        ),
        "cable_max": EvaluationCase(
            "cable_max",
            "maximum training cable length",
            {"cable_length": cable[1]},
        ),
        "wheelbase_max": EvaluationCase(
            "wheelbase_max",
            "maximum training Quad-X wheelbase",
            {"wheelbase": wheelbase[1]},
        ),
        "motor_kv_min": EvaluationCase(
            "motor_kv_min",
            "minimum training motor KV with matched propulsion",
            {"motor_kv": motor_kv[0]},
        ),
        "motor_kv_max": EvaluationCase(
            "motor_kv_max",
            "maximum training motor KV with matched propulsion",
            {"motor_kv": motor_kv[1]},
        ),
        "latency_max": EvaluationCase(
            "latency_max",
            "maximum training action latency",
            latency_steps=latency_max,
        ),
        "actuator_worst": EvaluationCase(
            "actuator_worst",
            "maximum actuator lag with alternating rotor-strength imbalance",
            {"motor_time_constant": motor_tau[1]},
            motor_imbalance=(
                motor_imbalance[0],
                motor_imbalance[1],
                motor_imbalance[0],
                motor_imbalance[1],
            ),
        ),
        "initial_recovery": EvaluationCase(
            "initial_recovery",
            "training-boundary position/attitude recovery with initial cable swing",
            initial_position_offset_m=(
                initial_position_max[0],
                -initial_position_max[1],
                initial_position_max[2],
            ),
            initial_attitude_deg=(
                initial_attitude_max[0],
                -initial_attitude_max[1],
                initial_attitude_max[2],
            ),
        ),
        "sensor_noise": EvaluationCase(
            "sensor_noise",
            "nominal dynamics with the complete training observation-noise model",
            observation_noise_scale=1.0,
        ),
        "mass_step_up": EvaluationCase(
            "mass_step_up",
            f"deterministic +{mass_step:.3f} kg payload step",
            mass_step_kg=mass_step,
            mass_step_time_s=event_time,
        ),
        "mass_step_down": EvaluationCase(
            "mass_step_down",
            f"deterministic -{mass_step:.3f} kg payload step",
            mass_step_kg=-mass_step,
            mass_step_time_s=event_time,
        ),
        "combined_worst": EvaluationCase(
            "combined_worst",
            "in-domain heavy/long/weak/latent static corner",
            {
                "vehicle_mass": vehicle[1],
                "vehicle_inertia_scale": inertia[1],
                "payload_mass": payload[1],
                "cable_length": cable[1],
                "wheelbase": wheelbase[1],
                "motor_kv": motor_kv[0],
                "motor_strength": motor[0],
                "motor_time_constant": motor_tau[1],
            },
            latency_steps=latency_max,
            motor_imbalance=(
                motor_imbalance[0],
                motor_imbalance[1],
                motor_imbalance[0],
                motor_imbalance[1],
            ),
            initial_position_offset_m=(
                initial_position_max[0],
                -initial_position_max[1],
                initial_position_max[2],
            ),
            initial_attitude_deg=(
                initial_attitude_max[0],
                -initial_attitude_max[1],
                initial_attitude_max[2],
            ),
            observation_noise_scale=1.0,
        ),
        "full_domain": EvaluationCase(
            "full_domain",
            "random training domain including configured in-flight mass changes",
            randomized=True,
            observation_noise_scale=1.0,
        ),
        "held_out_worst": EvaluationCase(
            "held_out_worst",
            "25% beyond each training span at the heavy/long/weak corner",
            {
                "vehicle_mass": vehicle[1] + 0.25 * (vehicle[1] - vehicle[0]),
                "vehicle_inertia_scale": inertia[1]
                + 0.25 * (inertia[1] - inertia[0]),
                "payload_mass": payload[1] + 0.25 * (payload[1] - payload[0]),
                "cable_length": cable[1] + 0.25 * (cable[1] - cable[0]),
                "wheelbase": wheelbase[1]
                + 0.25 * (wheelbase[1] - wheelbase[0]),
                "motor_kv": max(100.0, motor_kv[0] - 0.25 * (motor_kv[1] - motor_kv[0])),
                "motor_strength": max(
                    0.05, motor[0] - 0.25 * (motor[1] - motor[0])
                ),
                "motor_time_constant": motor_tau[1]
                + 0.25 * (motor_tau[1] - motor_tau[0]),
            },
            latency_steps=latency_max + 1,
            held_out=True,
            motor_imbalance=(
                motor_imbalance[0]
                - 0.25 * (motor_imbalance[1] - motor_imbalance[0]),
                motor_imbalance[1]
                + 0.25 * (motor_imbalance[1] - motor_imbalance[0]),
                motor_imbalance[0]
                - 0.25 * (motor_imbalance[1] - motor_imbalance[0]),
                motor_imbalance[1]
                + 0.25 * (motor_imbalance[1] - motor_imbalance[0]),
            ),
            initial_position_offset_m=tuple(
                1.25 * value
                for value in (
                    initial_position_max[0],
                    -initial_position_max[1],
                    initial_position_max[2],
                )
            ),
            initial_attitude_deg=tuple(
                1.25 * value
                for value in (
                    initial_attitude_max[0],
                    -initial_attitude_max[1],
                    initial_attitude_max[2],
                )
            ),
            observation_noise_scale=1.25,
        ),
    }

    groups = {
        "core": [
            "nominal",
            "inertia_min",
            "inertia_max",
            "full_domain",
            "combined_worst",
        ],
        "recommended": [
            "nominal",
            "mass_min",
            "mass_max",
            "inertia_min",
            "inertia_max",
            "motor_min",
            "cable_max",
            "wheelbase_max",
            "motor_kv_min",
            "motor_kv_max",
            "latency_max",
            "actuator_worst",
            "initial_recovery",
            "sensor_noise",
            "mass_step_up",
            "mass_step_down",
            "combined_worst",
        ],
        "generalization": ["full_domain", "combined_worst", "held_out_worst"],
        "all": [
            "nominal",
            "mass_min",
            "mass_max",
            "inertia_min",
            "inertia_max",
            "motor_min",
            "cable_max",
            "wheelbase_max",
            "motor_kv_min",
            "motor_kv_max",
            "latency_max",
            "actuator_worst",
            "initial_recovery",
            "sensor_noise",
            "mass_step_up",
            "mass_step_down",
            "combined_worst",
            "full_domain",
            "held_out_worst",
        ],
    }
    return [cases[name] for name in groups[suite]]


def configure_env_for_case(base_env_cfg, case, visualize=False, record=False):
    """Return an isolated environment config for one evaluation case."""
    env_cfg = copy.deepcopy(base_env_cfg)
    env_cfg["visualize_target"] = bool(visualize)
    env_cfg["visualize_camera"] = bool(record)
    env_cfg["max_visualize_FPS"] = 60
    env_cfg["evaluate_observation_noise"] = case.observation_noise_scale > 0.0
    env_cfg.setdefault("curriculum", {})["enabled"] = False

    if case.randomized:
        # The saved cfgs.pkl is the source of truth for the training domain.
        env_cfg["domain_randomization"] = copy.deepcopy(
            base_env_cfg.get("domain_randomization", {})
        )
        env_cfg["domain_randomization"]["enabled"] = True
        return env_cfg

    base_domain = base_env_cfg.get("domain_randomization", {})
    estimator = copy.deepcopy(base_domain.get("hover_thrust_estimator", {}))
    # Fixed cases must not vary their initial estimator bias across physics
    # cases. Sensor noise remains active and reproducible under --seed.
    estimator["initial_error_range"] = [0.0, 0.0]
    fixed_domain = {
        # Keeping this true makes all fixed cases consume the same four random
        # draws before command generation, even when every range is degenerate.
        "enabled": True,
        "action_latency_steps_range": [case.latency_steps, case.latency_steps],
        "hover_thrust_estimator": estimator,
        "inflight_payload_mass_change": {"enabled": False},
    }
    for name, value in case.physics.items():
        fixed_domain[_PHYSICS_TO_RANGE[name]] = [float(value), float(value)]
    if case.motor_imbalance:
        fixed_domain["fixed_motor_imbalance"] = [
            float(value) for value in case.motor_imbalance
        ]
    if case.initial_position_offset_m or case.initial_attitude_deg:
        initial_cfg = copy.deepcopy(
            base_domain.get("initial_state_randomization", {})
        )
        if case.initial_position_offset_m:
            initial_cfg["fixed_position_offset_m"] = [
                float(value) for value in case.initial_position_offset_m
            ]
        if case.initial_attitude_deg:
            initial_cfg["fixed_attitude_deg"] = [
                float(value) for value in case.initial_attitude_deg
            ]
        fixed_domain["initial_state_randomization"] = initial_cfg
    env_cfg["domain_randomization"] = fixed_domain
    env_cfg["simulate_action_latency"] = True
    return env_cfg


def _observation_config_for_case(base_obs_cfg, case):
    """Apply a reproducible in-domain or held-out sensor-noise stress."""
    obs_cfg = copy.deepcopy(base_obs_cfg)
    scale = float(case.observation_noise_scale)
    if scale <= 0.0:
        return obs_cfg
    noise = obs_cfg.setdefault("observation_noise", {})
    noise["enabled"] = True
    for name, value in tuple(noise.items()):
        if name == "enabled" or isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            noise[name] = float(value) * scale
    return obs_cfg


def checkpoint_sha256(path, block_size=1024 * 1024):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while True:
            block = stream.read(block_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def load_inference_policy(checkpoint_path, obs_cfg, env_cfg, train_cfg, device):
    """Load only the network needed for inference (not PPO optimizer/storage)."""
    from rsl_rl.modules import ActorCritic

    num_obs = int(obs_cfg["num_obs"])
    num_critic_obs = int(obs_cfg.get("num_privileged_obs") or num_obs)
    num_actions = int(env_cfg["num_actions"])
    actor_critic = ActorCritic(
        num_obs,
        num_critic_obs,
        num_actions,
        **copy.deepcopy(train_cfg["policy"]),
    ).to(device)
    checkpoint = torch.load(
        checkpoint_path, map_location=device, weights_only=True
    )
    if "model_state_dict" not in checkpoint:
        raise ValueError(f"{checkpoint_path} has no model_state_dict")
    actor_critic.load_state_dict(checkpoint["model_state_dict"], strict=True)
    actor_critic.eval()
    return actor_critic, actor_critic.act_inference


class FixedMassStepController:
    """Inject an exact, non-oracle payload mass step during every episode."""

    def __init__(self, env, delta_kg, event_time_s):
        self.env = env
        self.delta_kg = float(delta_kg)
        self.event_step = max(int(round(float(event_time_s) / env.dt)), 1)
        self.applied = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def before_step(self):
        due = (~self.applied) & (self.env.episode_length_buf >= self.event_step)
        env_ids = due.nonzero(as_tuple=False).flatten()
        if len(env_ids) == 0:
            return
        old_mass = self.env.payload_mass[env_ids].clone()
        new_mass = old_mass + self.delta_kg
        if torch.any(new_mass <= 0.0):
            raise ValueError("fixed evaluation mass step produced non-positive mass")
        self.env.payload_mass[env_ids] = new_mass
        mass_shift = torch.stack(
            (
                self.env.vehicle_mass[env_ids] - self.env.nominal_vehicle_mass,
                new_mass - self.env.nominal_payload_mass,
            ),
            dim=1,
        )
        self.env.drone.set_mass_shift(
            mass_shift,
            links_idx_local=[
                self.env.base_link.idx_local,
                self.env.payload_link.idx_local,
            ],
            envs_idx=env_ids,
        )
        # Update the simulator truth used only for diagnostics. The policy-side
        # estimate is intentionally untouched and must identify the step online.
        self.env._calculate_true_hover_thrust(env_ids)
        self.env.episode_mass_change_count[env_ids] += 1
        if self.delta_kg > 0.0:
            self.env.episode_mass_increase_count[env_ids] += 1
        else:
            self.env.episode_mass_decrease_count[env_ids] += 1
        self.applied[env_ids] = True

    def after_step(self, dones):
        self.applied[dones.bool()] = False


def _percentile(values, quantile):
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    position = (len(ordered) - 1) * float(quantile)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


class EpisodeAccumulator:
    """Aggregate exact metrics only from episodes that actually completed."""

    def __init__(self, env):
        self.num_envs = env.num_envs
        self.device = env.device
        self.dt = float(env.dt)
        shape = (env.num_envs,)
        self.error_sq = torch.zeros(shape, device=env.device)
        self.payload_speed = torch.zeros(shape, device=env.device)
        self.cable_angle = torch.zeros(shape, device=env.device)
        self.yaw_error = torch.zeros(shape, device=env.device)
        self.desired_tilt = torch.zeros(shape, device=env.device)
        self.estimator_error = torch.zeros(shape, device=env.device)
        self.samples = torch.zeros(shape, dtype=torch.long, device=env.device)
        self.max_height_error = torch.zeros(shape, device=env.device)
        self.max_desired_tilt = torch.zeros(shape, device=env.device)
        self.episode_steps = torch.zeros(shape, dtype=torch.long, device=env.device)
        self.waypoint_steps = torch.zeros(shape, dtype=torch.long, device=env.device)

        self.episodes = 0
        self.crashes = 0
        self.timeouts = 0
        self.settled_events = 0
        self.total_error_sq = 0.0
        self.total_payload_speed = 0.0
        self.total_cable_angle = 0.0
        self.total_yaw_error = 0.0
        self.total_desired_tilt = 0.0
        self.total_estimator_error = 0.0
        self.total_samples = 0
        self.total_episode_steps = 0
        self.terminal_episode_count = 0
        self.total_episode_rmse = 0.0
        self.total_episode_mean_payload_speed = 0.0
        self.total_episode_mean_cable_angle = 0.0
        self.total_episode_mean_yaw_error = 0.0
        self.total_episode_mean_desired_tilt = 0.0
        self.total_episode_hover_mae = 0.0
        self.episode_max_height_errors = []
        self.episode_max_desired_tilts = []
        self.settle_times_s = []
        self.termination_counts = defaultdict(int)
        self.extra_weighted_sums = defaultdict(float)

    def observe(self, env):
        self.error_sq += torch.sum(torch.square(env.rel_pos_payload), dim=1)
        self.payload_speed += torch.linalg.vector_norm(env.payload_lin_vel, dim=1)
        cable_angle = torch.linalg.vector_norm(env.cable_angle, dim=1)
        self.cable_angle += cable_angle
        if hasattr(env, "command_yaw"):
            yaw_error = torch.atan2(
                torch.sin(env.command_yaw - env.base_euler[:, 2]),
                torch.cos(env.command_yaw - env.base_euler[:, 2]),
            )
            self.yaw_error += torch.abs(yaw_error)
        self.desired_tilt += env.desired_tilt
        if env.policy_hover_thrust is not None:
            self.estimator_error += torch.abs(
                env.policy_hover_thrust - env.true_hover_thrust
            )
        self.samples += 1
        self.episode_steps += 1
        self.waypoint_steps += 1
        self.max_height_error = torch.maximum(
            self.max_height_error, torch.abs(env.rel_pos_payload[:, 2])
        )
        self.max_desired_tilt = torch.maximum(
            self.max_desired_tilt, env.desired_tilt
        )

    def after_step(self, env, dones, infos):
        dones = dones.bool()
        has_terminal_contract = bool(
            getattr(env, "supports_terminal_evaluation_metrics", False)
        )
        reached = env.reached_target_mask.bool() & ~dones
        reached_ids = reached.nonzero(as_tuple=False).flatten()
        if len(reached_ids) > 0:
            if not has_terminal_contract:
                self.settled_events += len(reached_ids)
            self.settle_times_s.extend(
                (self.waypoint_steps[reached_ids].float() * self.dt).cpu().tolist()
            )
            self.waypoint_steps[reached_ids] = 0

        done_ids = dones.nonzero(as_tuple=False).flatten()
        count = len(done_ids)
        if count == 0:
            return
        terminal = infos.get("terminal_metrics") if has_terminal_contract else None
        if terminal is not None:
            terminal_ids = terminal.get("env_ids")
            if terminal_ids is None or not torch.equal(
                terminal_ids.to(done_ids.device), done_ids
            ):
                raise RuntimeError(
                    "terminal evaluation metrics do not match the done environments"
                )

            def terminal_sum(name):
                values = terminal.get(name)
                if values is None or int(values.numel()) != count:
                    raise RuntimeError(
                        f"terminal evaluation metrics are missing {name!r}"
                    )
                return float(values.sum().item())

            self.episodes += count
            self.terminal_episode_count += count
            self.crashes += int(terminal_sum("crash"))
            self.timeouts += int(terminal_sum("timeout"))
            self.settled_events += terminal_sum("settled_waypoints")
            self.total_episode_rmse += terminal_sum("position_rmse_m")
            self.total_episode_mean_payload_speed += terminal_sum(
                "mean_payload_speed_mps"
            )
            self.total_episode_mean_cable_angle += terminal_sum(
                "mean_cable_angle_rad"
            )
            yaw_values = terminal.get("mean_yaw_error_rad")
            if yaw_values is not None:
                self.total_episode_mean_yaw_error += float(yaw_values.sum().item())
            self.total_episode_mean_desired_tilt += terminal_sum(
                "mean_desired_tilt_rad"
            )
            self.total_episode_hover_mae += terminal_sum("hover_estimator_mae")
            self.total_episode_steps += int(terminal_sum("episode_length_steps"))
            self.total_samples += int(terminal_sum("episode_length_steps"))
            self.episode_max_height_errors.extend(
                terminal["max_height_error_m"].cpu().tolist()
            )
            self.episode_max_desired_tilts.extend(
                terminal["max_desired_tilt_rad"].cpu().tolist()
            )
            terminal_success = terminal["success_on_terminal_transition"].bool()
            if torch.any(terminal_success):
                success_ids = done_ids[terminal_success]
                self.settle_times_s.extend(
                    (self.waypoint_steps[success_ids].float() * self.dt)
                    .cpu()
                    .tolist()
                )
            for name in (
                "termination_tilt",
                "termination_position",
                "termination_ground",
                "termination_swing_count",
                "termination_cable_angle",
            ):
                self.termination_counts[name] += int(terminal_sum(name))
        else:
            time_outs = infos.get("time_outs")
            if time_outs is None:
                raise RuntimeError("environment did not return the time_outs contract")
            timeout_mask = time_outs[done_ids].bool()
            timeout_count = int(timeout_mask.sum().item())
            self.episodes += count
            self.timeouts += timeout_count
            self.crashes += count - timeout_count

            self.total_error_sq += float(self.error_sq[done_ids].sum().item())
            self.total_payload_speed += float(self.payload_speed[done_ids].sum().item())
            self.total_cable_angle += float(self.cable_angle[done_ids].sum().item())
            self.total_yaw_error += float(self.yaw_error[done_ids].sum().item())
            self.total_desired_tilt += float(self.desired_tilt[done_ids].sum().item())
            self.total_estimator_error += float(
                self.estimator_error[done_ids].sum().item()
            )
            self.total_samples += int(self.samples[done_ids].sum().item())
            self.total_episode_steps += int(self.episode_steps[done_ids].sum().item())
            self.episode_max_height_errors.extend(
                self.max_height_error[done_ids].cpu().tolist()
            )
            self.episode_max_desired_tilts.extend(
                self.max_desired_tilt[done_ids].cpu().tolist()
            )

            for name in (
                "termination_tilt",
                "termination_position",
                "termination_ground",
                "termination_swing_count",
                "termination_cable_angle",
            ):
                values = getattr(env, name)[done_ids].bool()
                self.termination_counts[name] += int(values.sum().item())

        episode_extras = infos.get("episode", {})
        for name, value in episode_extras.items():
            try:
                scalar = float(value)
            except (TypeError, ValueError):
                continue
            self.extra_weighted_sums[name] += scalar * count

        for buffer in (
            self.error_sq,
            self.payload_speed,
            self.cable_angle,
            self.yaw_error,
            self.desired_tilt,
            self.estimator_error,
            self.samples,
            self.max_height_error,
            self.max_desired_tilt,
            self.episode_steps,
            self.waypoint_steps,
        ):
            buffer[done_ids] = 0

    def metrics(self):
        if self.episodes <= 0 or self.total_samples <= 0:
            raise RuntimeError("evaluation ended without a completed episode")
        denominator = float(self.total_samples)
        exact_terminal_metrics = self.terminal_episode_count == self.episodes
        metrics = {
            "episodes": self.episodes,
            "position_rmse_m": (
                self.total_episode_rmse / self.episodes
                if exact_terminal_metrics
                else math.sqrt(self.total_error_sq / denominator)
            ),
            "settled_waypoints_per_episode": self.settled_events / self.episodes,
            "mean_payload_speed_mps": (
                self.total_episode_mean_payload_speed / self.episodes
                if exact_terminal_metrics
                else self.total_payload_speed / denominator
            ),
            "mean_cable_angle_deg": math.degrees(
                self.total_episode_mean_cable_angle / self.episodes
                if exact_terminal_metrics
                else self.total_cable_angle / denominator
            ),
            "mean_yaw_error_deg": math.degrees(
                self.total_episode_mean_yaw_error / self.episodes
                if exact_terminal_metrics
                else self.total_yaw_error / denominator
            ),
            "mean_desired_tilt_deg": math.degrees(
                self.total_episode_mean_desired_tilt / self.episodes
                if exact_terminal_metrics
                else self.total_desired_tilt / denominator
            ),
            "mean_max_desired_tilt_deg": math.degrees(
                sum(self.episode_max_desired_tilts) / self.episodes
            ),
            "hover_estimator_mae": (
                self.total_episode_hover_mae / self.episodes
                if exact_terminal_metrics
                else self.total_estimator_error / denominator
            ),
            "crash_rate": self.crashes / self.episodes,
            "timeout_rate": self.timeouts / self.episodes,
            "mean_episode_length_s": self.total_episode_steps * self.dt / self.episodes,
            "mean_max_height_error_m": sum(self.episode_max_height_errors)
            / self.episodes,
            "p95_max_height_error_m": _percentile(
                self.episode_max_height_errors, 0.95
            ),
            "worst_height_error_m": max(self.episode_max_height_errors),
            "mean_successful_settle_time_s": (
                sum(self.settle_times_s) / len(self.settle_times_s)
                if self.settle_times_s
                else None
            ),
            "p95_successful_settle_time_s": _percentile(
                self.settle_times_s, 0.95
            ),
        }
        for name, count in self.termination_counts.items():
            metrics[name + "_rate"] = count / self.episodes
        for name in (
            "domain_vehicle_mass",
            "domain_payload_mass",
            "domain_cable_length",
            "domain_motor_strength",
            "inflight_mass_changes",
        ):
            if name in self.extra_weighted_sums:
                metrics[name] = self.extra_weighted_sums[name] / self.episodes
        return metrics


def evaluate_acceptance(metrics, thresholds=None):
    thresholds = dict(DEFAULT_THRESHOLDS if thresholds is None else thresholds)
    specifications = {
        "max_rmse_m": ("position_rmse_m", lambda value, limit: value <= limit),
        "min_settled_waypoints": (
            "settled_waypoints_per_episode",
            lambda value, limit: value >= limit,
        ),
        "max_crash_rate": ("crash_rate", lambda value, limit: value <= limit),
        "max_payload_speed_mps": (
            "mean_payload_speed_mps",
            lambda value, limit: value <= limit,
        ),
        "max_cable_angle_deg": (
            "mean_cable_angle_deg",
            lambda value, limit: value <= limit,
        ),
        "max_yaw_error_deg": (
            "mean_yaw_error_deg",
            lambda value, limit: value <= limit,
        ),
        "max_hover_estimator_mae": (
            "hover_estimator_mae",
            lambda value, limit: value <= limit,
        ),
        "max_height_error_m": (
            "worst_height_error_m",
            lambda value, limit: value <= limit,
        ),
    }
    checks = {}
    for threshold_name, (metric_name, comparison) in specifications.items():
        limit = thresholds.get(threshold_name)
        if limit is None:
            continue
        value = metrics.get(metric_name)
        checks[threshold_name] = {
            "metric": metric_name,
            "value": value,
            "limit": float(limit),
            "passed": value is not None and comparison(float(value), float(limit)),
        }
    return {"passed": all(check["passed"] for check in checks.values()), "checks": checks}


def run_benchmark_case(
    case,
    base_env_cfg,
    obs_cfg,
    reward_cfg,
    command_cfg,
    policy,
    num_envs,
    target_episodes,
    seed,
    device,
    thresholds,
    teacher=False,
):
    from envs.scenario1_env import HoverEnv

    env_cfg = configure_env_for_case(base_env_cfg, case)
    eval_reward_cfg = copy.deepcopy(reward_cfg)
    eval_reward_cfg["reward_scales"] = {}
    env = HoverEnv(
        num_envs=num_envs,
        env_cfg=env_cfg,
        obs_cfg=_observation_config_for_case(obs_cfg, case),
        reward_cfg=eval_reward_cfg,
        command_cfg=copy.deepcopy(command_cfg),
        show_viewer=False,
        device=device,
        eval_mode=True,
    )

    # Resetting after the scene is built prevents simulator construction from
    # perturbing the reproducible command/domain sample stream.
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    obs, _ = env.reset()
    accumulator = EpisodeAccumulator(env)
    mass_controller = (
        FixedMassStepController(env, case.mass_step_kg, case.mass_step_time_s)
        if case.mass_step_kg != 0.0
        else None
    )
    maximum_steps = (
        math.ceil(target_episodes / num_envs) * (env.max_episode_length + 1) * 2
    )
    steps = 0
    teacher_action_fn = None
    if teacher:
        from waypoint_passing_train import _pd_teacher_from_observation

        teacher_action_fn = _pd_teacher_from_observation
    with torch.no_grad():
        while accumulator.episodes < target_episodes and steps < maximum_steps:
            if mass_controller is not None:
                mass_controller.before_step()
            accumulator.observe(env)
            if teacher:
                actions = teacher_action_fn(obs, env)
            else:
                actions = policy(obs)
            obs, _, _, dones, infos = env.step(actions)
            accumulator.after_step(env, dones, infos)
            if mass_controller is not None:
                mass_controller.after_step(dones)
            steps += 1
    if accumulator.episodes < target_episodes:
        raise RuntimeError(
            f"{case.name}: only {accumulator.episodes}/{target_episodes} episodes "
            f"completed after {steps} steps"
        )
    metrics = accumulator.metrics()
    result = {
        "name": case.name,
        "description": case.description,
        "case": asdict(case),
        "seed": int(seed),
        "vector_steps": steps,
        "metrics": metrics,
        "acceptance": evaluate_acceptance(metrics, thresholds),
    }
    del accumulator, mass_controller, env
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def _format_number(value, digits=3):
    if value is None:
        return "n/a"
    return f"{float(value):.{digits}f}"


def print_summary(report):
    print(
        f"checkpoint: {report['checkpoint']}  suite: {report['suite']}  "
        f"seed: {report['seed']}"
    )
    columns = [
        ("case", 18),
        ("episodes", 8),
        ("RMSE m", 8),
        ("WP/ep", 8),
        ("speed", 8),
        ("cable°", 8),
        ("yaw err°", 9),
        ("max |z|", 9),
        ("crash", 8),
        ("hover MAE", 10),
        ("gate", 6),
    ]
    print(" ".join(label.ljust(width) for label, width in columns))
    print(" ".join("-" * width for _, width in columns))
    for result in report["cases"]:
        metrics = result["metrics"]
        values = [
            result["name"],
            str(metrics["episodes"]),
            _format_number(metrics["position_rmse_m"]),
            _format_number(metrics["settled_waypoints_per_episode"]),
            _format_number(metrics["mean_payload_speed_mps"]),
            _format_number(metrics["mean_cable_angle_deg"], 2),
            _format_number(metrics["mean_yaw_error_deg"], 2),
            _format_number(metrics["worst_height_error_m"]),
            _format_number(metrics["crash_rate"]),
            _format_number(metrics["hover_estimator_mae"], 4),
            "PASS" if result["acceptance"]["passed"] else "FAIL",
        ]
        print(
            " ".join(
                value.ljust(width)[:width]
                for value, (_, width) in zip(values, columns)
            )
        )
    print(
        "acceptance: " + ("PASS" if report["passed"] else "FAIL")
        + " (use --strict to return a non-zero exit status on failure)"
    )
    if not report["passed"]:
        for result in report["cases"]:
            failed = [
                name
                for name, check in result["acceptance"]["checks"].items()
                if not check["passed"]
            ]
            if failed:
                print(f"  {result['name']}: " + ", ".join(failed))


def write_json_report(report, output_path):
    output_path = Path(output_path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return output_path


def write_csv_report(report, output_path):
    output_path = Path(output_path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metric_names = sorted(
        {name for case in report["cases"] for name in case["metrics"]}
    )
    with output_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["case", "passed", "seed", *metric_names]
        )
        writer.writeheader()
        for case in report["cases"]:
            row = {
                "case": case["name"],
                "passed": case["acceptance"]["passed"],
                "seed": case["seed"],
            }
            row.update(case["metrics"])
            writer.writerow(row)
    return output_path


def run_visual(
    env_cfg,
    obs_cfg,
    reward_cfg,
    command_cfg,
    policy,
    args,
    log_dir,
    runtime_device,
):
    from envs.scenario1_env import HoverEnv

    case = EvaluationCase("visual", "interactive full training domain", randomized=True)
    env_cfg = configure_env_for_case(
        env_cfg, case, visualize=True, record=args.record
    )
    eval_reward_cfg = copy.deepcopy(reward_cfg)
    eval_reward_cfg["reward_scales"] = {}
    env = HoverEnv(
        num_envs=1,
        env_cfg=env_cfg,
        obs_cfg=obs_cfg,
        reward_cfg=eval_reward_cfg,
        command_cfg=command_cfg,
        show_viewer=True,
        device=runtime_device,
        eval_mode=True,
    )
    torch.manual_seed(args.seed)
    obs, _ = env.reset()
    with torch.no_grad():
        if args.record:
            env.cam.start_recording()
        for _ in range(env.max_episode_length):
            actions = policy(obs)
            obs, _, _, _, _ = env.step(actions)
            if args.record:
                env.cam.render()
        if args.record:
            filename = str(Path(log_dir) / f"video_model_{args.resolved_ckpt}.mp4")
            env.cam.stop_recording(
                save_to_filename=filename, fps=env_cfg["max_visualize_FPS"]
            )
            print(f"video written to {filename}")


def build_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Visualize a policy, or run a reproducible fixed-domain/generalization "
            "benchmark when --suite or --cases is supplied."
        )
    )
    parser.add_argument(
        "-e", "--exp_name", type=str, default="s1_waypoint_passing"
    )
    parser.add_argument("--log_dir", type=str, default=None)
    parser.add_argument(
        "--teacher",
        action="store_true",
        help=(
            "evaluate the checked-in geometric teacher directly; no checkpoint "
            "or log directory is required"
        ),
    )
    parser.add_argument(
        "--ckpt",
        type=str,
        default="-1",
        help="checkpoint iteration, filename/path, or -1 for latest numeric checkpoint",
    )
    parser.add_argument("--record", action="store_true", default=False)
    parser.add_argument(
        "--suite",
        choices=("core", "recommended", "generalization", "all"),
        default=None,
        help="run a headless benchmark; omitted means legacy interactive viewer",
    )
    parser.add_argument(
        "--cases",
        type=str,
        default=None,
        help="comma-separated case names from the all suite",
    )
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--episodes", type=int, default=256)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--output", type=str, default=None, help="JSON report path")
    parser.add_argument("--csv", type=str, default=None, help="optional CSV report path")
    parser.add_argument(
        "--strict", action="store_true", help="exit 2 if any selected case fails"
    )
    parser.add_argument("--max-rmse-m", type=float, default=DEFAULT_THRESHOLDS["max_rmse_m"])
    parser.add_argument(
        "--min-settled-waypoints",
        type=float,
        default=DEFAULT_THRESHOLDS["min_settled_waypoints"],
    )
    parser.add_argument(
        "--max-crash-rate", type=float, default=DEFAULT_THRESHOLDS["max_crash_rate"]
    )
    parser.add_argument(
        "--max-payload-speed-mps",
        type=float,
        default=DEFAULT_THRESHOLDS["max_payload_speed_mps"],
    )
    parser.add_argument(
        "--max-cable-angle-deg",
        type=float,
        default=DEFAULT_THRESHOLDS["max_cable_angle_deg"],
    )
    parser.add_argument(
        "--max-yaw-error-deg",
        type=float,
        default=DEFAULT_THRESHOLDS["max_yaw_error_deg"],
    )
    parser.add_argument(
        "--max-hover-estimator-mae",
        type=float,
        default=DEFAULT_THRESHOLDS["max_hover_estimator_mae"],
    )
    parser.add_argument(
        "--max-height-error-m",
        type=float,
        default=None,
        help="optional gate on the worst absolute payload height error",
    )
    return parser


def _thresholds_from_args(args):
    return {
        "max_rmse_m": args.max_rmse_m,
        "min_settled_waypoints": args.min_settled_waypoints,
        "max_crash_rate": args.max_crash_rate,
        "max_payload_speed_mps": args.max_payload_speed_mps,
        "max_cable_angle_deg": args.max_cable_angle_deg,
        "max_yaw_error_deg": args.max_yaw_error_deg,
        "max_hover_estimator_mae": args.max_hover_estimator_mae,
        "max_height_error_m": args.max_height_error_m,
    }


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.num_envs <= 0 or args.episodes <= 0:
        raise ValueError("--num-envs and --episodes must be positive")
    benchmark_mode = args.teacher or args.suite is not None or args.cases is not None
    if benchmark_mode and args.record:
        raise ValueError("--record is only available in interactive viewer mode")

    if args.teacher:
        if args.log_dir is not None:
            raise ValueError("--teacher uses checked-in configs; do not pass --log_dir")
        if args.ckpt != "-1":
            raise ValueError("--teacher does not load a checkpoint; do not pass --ckpt")
        log_dir = Path(__file__).resolve().parent
        checkpoint_path = None
        checkpoint_iteration = "teacher"
        args.resolved_ckpt = "teacher"
        env_cfg, obs_cfg, reward_cfg, command_cfg, train_cfg = (
            load_current_training_configs(log_dir)
        )
    else:
        log_dir = resolve_log_dir(args.exp_name, args.log_dir)
        checkpoint_path, checkpoint_iteration = resolve_checkpoint(log_dir, args.ckpt)
        args.resolved_ckpt = checkpoint_iteration
        env_cfg, obs_cfg, reward_cfg, command_cfg, train_cfg = load_config_bundle(log_dir)

    import genesis as gs

    runtime_device = args.device
    if str(runtime_device).startswith("cuda") and not torch.cuda.is_available():
        print(
            f"CUDA device {runtime_device!r} is unavailable; falling back to CPU "
            "for this evaluation"
        )
        runtime_device = "cpu"
    if str(runtime_device).startswith("cuda"):
        torch.cuda.set_device(torch.device(runtime_device))
    genesis_backend = gs.cpu if str(runtime_device).startswith("cpu") else None
    init_kwargs = {"seed": args.seed, "logging_level": "error"}
    if genesis_backend is not None:
        init_kwargs["backend"] = genesis_backend
    gs.init(**init_kwargs)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    actor_critic = None
    policy = None
    if not args.teacher:
        actor_critic, policy = load_inference_policy(
            checkpoint_path, obs_cfg, env_cfg, train_cfg, runtime_device
        )

    if not benchmark_mode:
        run_visual(
            env_cfg,
            obs_cfg,
            reward_cfg,
            command_cfg,
            policy,
            args,
            log_dir,
            runtime_device,
        )
        return 0

    suite = args.suite or ("core" if args.teacher else "all")
    cases = build_evaluation_cases(env_cfg, suite)
    if args.cases:
        requested = [name.strip() for name in args.cases.split(",") if name.strip()]
        all_cases = {case.name: case for case in build_evaluation_cases(env_cfg, "all")}
        unknown = [name for name in requested if name not in all_cases]
        if unknown:
            raise ValueError("unknown evaluation case(s): " + ", ".join(unknown))
        cases = [all_cases[name] for name in requested]
        suite = "custom"
    if not cases:
        raise ValueError("no evaluation cases selected")

    thresholds = _thresholds_from_args(args)
    effective_num_envs = min(args.num_envs, args.episodes)
    case_results = []
    for index, case in enumerate(cases, start=1):
        print(f"[{index}/{len(cases)}] evaluating {case.name}: {case.description}")
        case_results.append(
            run_benchmark_case(
                case,
                env_cfg,
                obs_cfg,
                reward_cfg,
                command_cfg,
                policy,
                effective_num_envs,
                args.episodes,
                args.seed,
                runtime_device,
                thresholds,
                teacher=args.teacher,
            )
        )
    report = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "log_dir": str(log_dir),
        "cfg_path": (
            str(log_dir / "config/envs/s1_env_config.yaml")
            if args.teacher
            else str(log_dir / "cfgs.pkl")
        ),
        "controller": "geometric_teacher" if args.teacher else "actor",
        "checkpoint": "geometric_teacher" if args.teacher else str(checkpoint_path),
        "checkpoint_iteration": checkpoint_iteration,
        "checkpoint_sha256": (
            None if args.teacher else checkpoint_sha256(checkpoint_path)
        ),
        "suite": suite,
        "seed": args.seed,
        "requested_episodes_per_case": args.episodes,
        "num_envs": effective_num_envs,
        "thresholds": thresholds,
        "passed": all(result["acceptance"]["passed"] for result in case_results),
        "cases": case_results,
    }
    print_summary(report)
    if args.output:
        print(f"JSON report written to {write_json_report(report, args.output)}")
    if args.csv:
        print(f"CSV report written to {write_csv_report(report, args.csv)}")
    # Keep the network alive until all queued GPU work and report generation
    # have completed, then release it explicitly for programmatic callers.
    if actor_critic is not None:
        del actor_critic
    if args.strict and not report["passed"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
