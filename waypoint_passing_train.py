import argparse
import os
import pickle
import random
import shutil

import numpy as np
import torch

from envs.scenario1_env import HoverEnv

import genesis as gs
from datetime import datetime
from utils.config import process_config
from utils.managed_runner import ManagedOnPolicyRunner
from utils.performance_curriculum import PerformanceCurriculum
from utils.px4_control import _quat_from_two_vectors, quat_limit_tilt
from utils.safe_ppo import install_safe_ppo_update


COMMAND_GATE_MIGRATION = "command_scaled_rmse_v2"
INERTIA_FINETUNE = "vehicle_inertia_v1"
INTEGRATED_INERTIA_COURSE = "integrated_vehicle_inertia_v1"
GENERALIZATION_EXPANSION = "wide_airframe_generalization_v1"


def _apply_command_gate_migration(env_cfg, train_cfg):
    """Upgrade one pre-v2 saved run without changing its policy contract."""
    curriculum = env_cfg.setdefault("curriculum", {})
    runner_cfg = train_cfg.setdefault("runner", {})
    if curriculum.get("command_rmse_threshold_schedule") is not None:
        raise ValueError(
            "saved run already contains a command-scaled RMSE gate; "
            "do not pass --migrate-command-gate-v2 again"
        )
    curriculum.setdefault("advance_thresholds", {}).update(
        {
            "max_tracking_rmse_m": 0.65,
            "min_settled_waypoints": 3.0,
            "max_termination_rate": 0.03,
        }
    )
    curriculum["command_rmse_threshold_schedule"] = {
        "intercept_m": 0.25,
        "slope_m": 0.40,
        "minimum_m": 0.25,
        "maximum_m": 0.65,
    }
    curriculum.setdefault("rollback_thresholds", {}).update(
        {
            "max_tracking_rmse_m": 0.85,
            "min_settled_waypoints": 0.50,
            "max_termination_rate": 0.10,
        }
    )
    runner_cfg.setdefault("checkpoint_score", {}).update(
        {
            "min_curriculum_factor": 1.0,
            "target_rmse_m": 0.65,
            "target_settled_waypoints": 3.0,
            "max_termination_rate": 0.02,
            "consecutive_accepts": 3,
        }
    )
    runner_cfg["curriculum_migration"] = COMMAND_GATE_MIGRATION


def _persist_migrated_configs(log_dir, configs, *, backup_label="command_gate_v2"):
    """Atomically replace cfgs.pkl while retaining the exact pre-migration file."""
    config_path = os.path.join(log_dir, "cfgs.pkl")
    backup_path = os.path.join(log_dir, f"cfgs.pre_{backup_label}.pkl")
    if os.path.exists(backup_path):
        raise FileExistsError(
            f"migration backup already exists: {backup_path}; refusing to repeat migration"
        )
    temporary_path = config_path + f".migration-{os.getpid()}.tmp"
    shutil.copy2(config_path, backup_path)
    try:
        with open(temporary_path, "wb") as stream:
            pickle.dump(list(configs), stream)
        os.replace(temporary_path, config_path)
    finally:
        if os.path.exists(temporary_path):
            os.unlink(temporary_path)
    return backup_path


def _apply_integrated_inertia_course(env_cfg, train_cfg):
    """Append rotational inertia after mass change in an existing base course."""

    if int(env_cfg.get("policy_schema_version", 0)) != 4:
        raise ValueError("integrated inertia curriculum requires policy schema v4")
    curriculum = env_cfg.get("curriculum", {})
    stage_order = list(curriculum.get("stage_order", ()))
    if curriculum.get("stages") is not None:
        raise ValueError("cannot append inertia to an explicit-stage fine-tune course")
    if "inertia" in stage_order:
        raise ValueError(
            "saved run already contains the integrated inertia course; resume "
            "without --append-inertia-course-v1"
        )
    if not stage_order or stage_order[-1] != "mass_change":
        raise ValueError(
            "integrated inertia migration requires mass_change to be the final "
            "saved base-course factor"
        )

    curriculum["stage_order"] = [*stage_order, "inertia"]
    curriculum.setdefault("initial_factors", {})["inertia"] = 0.0
    curriculum["integration_contract"] = INTEGRATED_INERTIA_COURSE
    env_cfg.setdefault("domain_randomization", {})[
        "vehicle_inertia_scale_range"
    ] = [0.75, 1.30]

    runner_cfg = train_cfg.setdefault("runner", {})
    runner_cfg["max_iterations"] = max(
        int(runner_cfg.get("max_iterations", 1200)), 1600
    )
    runner_cfg["training_management"] = {
        **dict(runner_cfg.get("training_management", {})),
        "best_checkpoint_max_score": 0.65,
    }
    runner_cfg.setdefault("checkpoint_score", {})["target_rmse_m"] = 0.65
    runner_cfg["curriculum_integration"] = INTEGRATED_INERTIA_COURSE


def _apply_generalization_expansion(env_cfg, train_cfg):
    """Append a safe range-expansion course to a completed v4 base run."""
    if int(env_cfg.get("policy_schema_version", 0)) != 4:
        raise ValueError("wide generalization requires policy schema v4")
    curriculum = env_cfg.get("curriculum", {})
    stage_order = list(curriculum.get("stage_order", ()))
    if curriculum.get("stages") is not None:
        raise ValueError("wide generalization requires the integrated base curriculum")
    if "generalization" in stage_order:
        raise ValueError(
            "saved run already contains the wide generalization course; resume without "
            "--expand-generalization-v1"
        )
    if not stage_order or stage_order[-1] != "inertia":
        raise ValueError(
            "wide generalization migration requires inertia to be the final saved stage"
        )

    domain = env_cfg.setdefault("domain_randomization", {})
    baseline = {
        "vehicle_mass_range": list(domain.get("vehicle_mass_range", [0.25, 0.38])),
        "vehicle_inertia_scale_range": list(domain.get("vehicle_inertia_scale_range", [0.75, 1.30])),
        "payload_mass_range": list(domain.get("payload_mass_range", [0.045, 0.110])),
        "cable_length_range": list(domain.get("cable_length_range", [0.40, 0.56])),
        "motor_strength_range": list(domain.get("motor_strength_range", [0.90, 1.10])),
        "per_motor_strength_range": list(domain.get("per_motor_strength_range", [0.97, 1.03])),
        "motor_time_constant_range": list(domain.get("motor_time_constant_range", [0.0, 0.03])),
        "action_latency_steps_range": list(domain.get("action_latency_steps_range", [0, 2])),
        "wheelbase_range_m": [0.22627417, 0.22627417],
        "motor_kv_range": [1700.0, 1700.0],
    }
    domain.update(
        {
            "vehicle_mass_range": [0.20, 0.85],
            "vehicle_inertia_scale_range": [0.35, 5.00],
            "payload_mass_range": [0.05, 0.30],
            "cable_length_range": [0.20, 1.50],
            "wheelbase_range_m": [0.25, 0.55],
            "nominal_wheelbase_m": 0.22627417,
            "motor_kv_range": [960.0, 2550.0],
            "nominal_motor_kv": 1700.0,
            "motor_strength_range": [0.65, 1.70],
            "per_motor_strength_range": [0.85, 1.15],
            "motor_time_constant_range": [0.0, 0.06],
            "action_latency_steps_range": [0, 3],
            "maximum_hover_thrust": 0.70,
            "generalization_baseline_ranges": baseline,
        }
    )
    domain.setdefault("initial_state_randomization", {}).update(
        {
            "position_offset_max_m": [0.15, 0.15, 0.10],
            "attitude_max_deg": [10.0, 10.0, 20.0],
        }
    )
    domain.setdefault("inflight_payload_mass_change", {}).update(
        {"step_range_kg": [0.015, 0.080]}
    )
    env_cfg["termination_if_z_greater_than"] = max(
        float(env_cfg.get("termination_if_z_greater_than", 2.0)), 3.0
    )
    curriculum["stage_order"] = [*stage_order, "generalization"]
    curriculum.setdefault("initial_factors", {})["generalization"] = 0.0
    curriculum["generalization_contract"] = GENERALIZATION_EXPANSION

    runner_cfg = train_cfg.setdefault("runner", {})
    runner_cfg["max_iterations"] = max(
        int(runner_cfg.get("max_iterations", 1600)), 2400
    )
    runner_cfg["generalization_expansion"] = GENERALIZATION_EXPANSION


def _apply_inertia_finetune(env_cfg, train_cfg):
    """Create a full-domain rotational-inertia curriculum branch."""

    if int(env_cfg.get("policy_schema_version", 0)) != 4:
        raise ValueError("new inertia fine-tuning requires yaw-command policy schema v4")
    curriculum = env_cfg.get("curriculum", {})
    if curriculum.get("finetune_contract") == INERTIA_FINETUNE:
        raise ValueError(
            "checkpoint already belongs to an inertia run; resume without "
            "--inertia-finetune-v1"
        )

    fixed_factors = {
        "command": 1.0,
        "initial_state": 1.0,
        "vehicle_mass": 1.0,
        "payload_mass": 1.0,
        "motor_strength": 1.0,
        "cable_length": 1.0,
        "latency": 1.0,
        "mass_change": 1.0,
    }
    stages = []
    for inertia in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        stages.append(
            {
                "name": f"inertia_{inertia:.2f}",
                "factors": dict(fixed_factors, inertia=inertia),
                "criteria": {
                    "frontier_tracking_position_rmse_m": {"max": 0.65},
                    "frontier_settled_waypoints": {"min": 3.0},
                    "frontier_termination_rate": {"max": 0.02},
                    "frontier_mean_yaw_error_deg": {"max": 12.0},
                },
                "rollback_criteria": {
                    "frontier_tracking_position_rmse_m": {"max": 0.85},
                    "frontier_settled_waypoints": {"min": 0.5},
                    "frontier_termination_rate": {"max": 0.10},
                    "frontier_mean_yaw_error_deg": {"max": 25.0},
                },
                "minimum_episodes": 256,
                "window_episodes": 256,
                "minimum_window_episodes": 256,
                "evaluation_episodes": 256,
                "consecutive_passes": 2,
                "consecutive_failures": 3,
                "grace_evaluations": 0 if inertia == 0.0 else 1,
                "minimum_iterations": 0,
            }
        )
    env_cfg["curriculum"] = {
        "enabled": True,
        "mode": "performance",
        "stage_order": [*fixed_factors, "inertia"],
        "initial_factors": dict(fixed_factors, inertia=0.0),
        "episodes_per_evaluation": 256,
        "stages": stages,
        "finetune_contract": INERTIA_FINETUNE,
    }
    env_cfg.setdefault("domain_randomization", {})[
        "vehicle_inertia_scale_range"
    ] = [0.75, 1.30]

    train_cfg["algorithm"]["learning_rate"] = 5.0e-5
    runner_cfg = train_cfg["runner"]
    runner_cfg["teacher_aux_coefficient"] = 0.0
    runner_cfg["learning_rate_final"] = 2.0e-5
    runner_cfg["learning_rate_decay_iterations"] = 1600
    runner_cfg["training_management"] = {
        **dict(runner_cfg.get("training_management", {})),
        "best_checkpoint_max_score": 0.65,
    }
    runner_cfg["checkpoint_score"] = {
        "min_curriculum_factor": 1.0,
        "target_rmse_m": 0.65,
        "target_settled_waypoints": 3.0,
        "max_termination_rate": 0.02,
        "target_yaw_error_deg": 10.0,
        "consecutive_accepts": 3,
    }
    runner_cfg["finetune_contract"] = INERTIA_FINETUNE


def _pd_teacher_from_state(
    position_error,
    payload_velocity,
    env,
    calibrated_hover_thrust=None,
    cable_angle=None,
    cable_angle_velocity=None,
    cable_position=None,
    vehicle_velocity=None,
    desired_yaw=None,
):
    """Map payload state to a bounded geometric-cable PX4 attitude action.

    The outer loop remains a conservative, saturated position-to-velocity
    field.  Its desired specific force is augmented with coordinate-free
    cable-direction feedback and the cable centripetal term before being
    converted to a reduced-attitude quaternion.  Every input used here is
    available in the actor observation; the teacher therefore does not leak
    privileged domain parameters into behavior-cloning targets.
    """
    teacher_cfg = env.env_cfg.get("teacher_control", {})
    velocity_gain_xy = float(teacher_cfg.get("velocity_gain_xy", 1.2))
    max_velocity_xy = float(teacher_cfg.get("max_velocity_xy", 1.3))
    acceleration_gain_xy = float(teacher_cfg.get("acceleration_gain_xy", 1.2))
    max_acceleration_xy = float(teacher_cfg.get("max_acceleration_xy", 1.4))
    desired_velocity_xy = velocity_gain_xy * position_error[:, :2]
    desired_speed_xy = torch.linalg.vector_norm(
        desired_velocity_xy, dim=1, keepdim=True
    )
    desired_velocity_xy *= torch.clamp(
        max_velocity_xy / torch.clamp(desired_speed_xy, min=1e-6), max=1.0
    )
    commanded_acceleration_xy = acceleration_gain_xy * (
        desired_velocity_xy - payload_velocity[:, :2]
    )
    acceleration_norm_xy = torch.linalg.vector_norm(
        commanded_acceleration_xy, dim=1, keepdim=True
    )
    commanded_acceleration_xy *= torch.clamp(
        max_acceleration_xy / torch.clamp(acceleration_norm_xy, min=1e-6), max=1.0
    )
    commanded_acceleration_z = torch.clamp(
        0.8 * position_error[:, 2] - 1.5 * payload_velocity[:, 2], -1.0, 1.0
    )

    desired_specific_force = torch.cat(
        (
            commanded_acceleration_xy,
            (9.81 + commanded_acceleration_z).unsqueeze(1),
        ),
        dim=1,
    )

    cable_direction = None
    cable_direction_velocity = None
    cable_length = None
    if cable_position is not None:
        cable_length = torch.linalg.vector_norm(
            cable_position, dim=1, keepdim=True
        ).clamp_min(1e-4)
        cable_direction = cable_position / cable_length
        if vehicle_velocity is not None:
            relative_velocity = payload_velocity - vehicle_velocity
            radial_velocity = torch.sum(
                cable_direction * relative_velocity, dim=1, keepdim=True
            )
            cable_direction_velocity = (
                relative_velocity - radial_velocity * cable_direction
            ) / cable_length
    elif cable_angle is not None:
        # q=[tan(theta_x), tan(theta_y), -1] normalized exactly matches the
        # environment's atan2(cable_xy, -cable_z) angle convention.
        cable_coordinates = torch.cat(
            (
                torch.tan(cable_angle),
                -torch.ones_like(cable_angle[:, :1]),
            ),
            dim=1,
        )
        cable_length = torch.ones_like(cable_coordinates[:, :1])
        cable_coordinate_norm = torch.linalg.vector_norm(
            cable_coordinates, dim=1, keepdim=True
        ).clamp_min(1e-6)
        cable_direction = cable_coordinates / cable_coordinate_norm
        if cable_angle_velocity is not None:
            coordinate_velocity = torch.cat(
                (
                    cable_angle_velocity / torch.cos(cable_angle).square().clamp_min(1e-4),
                    torch.zeros_like(cable_angle_velocity[:, :1]),
                ),
                dim=1,
            )
            projected_velocity = coordinate_velocity - cable_direction * torch.sum(
                cable_direction * coordinate_velocity, dim=1, keepdim=True
            )
            cable_direction_velocity = projected_velocity / cable_coordinate_norm

    if cable_direction is not None:
        if cable_direction_velocity is None:
            cable_direction_velocity = torch.zeros_like(cable_direction)
        force_direction = desired_specific_force / torch.linalg.vector_norm(
            desired_specific_force, dim=1, keepdim=True
        ).clamp_min(1e-6)
        desired_cable_direction = -force_direction
        cable_error = cable_direction * torch.sum(
            cable_direction * desired_cable_direction, dim=1, keepdim=True
        ) - desired_cable_direction

        geometric_gain = float(teacher_cfg.get("geometric_cable_gain", 20.0))
        geometric_rate_gain = float(
            teacher_cfg.get("geometric_cable_rate_gain", 7.0)
        )
        vehicle_mass_fraction = float(
            teacher_cfg.get("nominal_vehicle_mass_fraction", 0.82)
        )
        centripetal_scale = float(
            teacher_cfg.get("centripetal_compensation_scale", 1.0)
        )
        centripetal_acceleration = (
            centripetal_scale
            * vehicle_mass_fraction
            * cable_length
            * torch.sum(cable_direction_velocity.square(), dim=1, keepdim=True)
            * cable_direction
        )
        desired_specific_force = (
            desired_specific_force
            + geometric_gain * cable_error
            + geometric_rate_gain * cable_direction_velocity
            + centripetal_acceleration
        )

    # Apply safety constraints after nonlinear compensation as well as before
    # it, so large cable errors cannot command an unsafe acceleration.
    compensated_acceleration_xy = desired_specific_force[:, :2]
    compensated_acceleration_norm_xy = torch.linalg.vector_norm(
        compensated_acceleration_xy, dim=1, keepdim=True
    )
    compensated_acceleration_xy = compensated_acceleration_xy * torch.clamp(
        max_acceleration_xy
        / torch.clamp(compensated_acceleration_norm_xy, min=1e-6),
        max=1.0,
    )
    compensated_acceleration_z = torch.clamp(
        desired_specific_force[:, 2] - 9.81, -1.0, 1.0
    )
    desired_specific_force = torch.cat(
        (
            compensated_acceleration_xy,
            (9.81 + compensated_acceleration_z).unsqueeze(1),
        ),
        dim=1,
    )

    collective_force_ratio = torch.linalg.vector_norm(
        desired_specific_force, dim=1
    ) / 9.81
    desired_body_z = desired_specific_force / torch.linalg.vector_norm(
        desired_specific_force, dim=1, keepdim=True
    ).clamp_min(1e-6)
    world_up = torch.zeros_like(desired_body_z)
    world_up[:, 2] = 1.0
    if desired_yaw is None:
        desired_quaternion = _quat_from_two_vectors(world_up, desired_body_z)
    else:
        desired_yaw = torch.as_tensor(
            desired_yaw,
            device=position_error.device,
            dtype=position_error.dtype,
        )
        sin_yaw = torch.sin(desired_yaw)
        cos_yaw = torch.cos(desired_yaw)
        # Solve the ZYX roll/pitch angles whose body-Z axis equals the desired
        # force direction while the complete attitude has commanded yaw.
        desired_roll = torch.asin(
            torch.clamp(
                sin_yaw * desired_body_z[:, 0]
                - cos_yaw * desired_body_z[:, 1],
                -1.0,
                1.0,
            )
        )
        desired_pitch = torch.atan2(
            cos_yaw * desired_body_z[:, 0]
            + sin_yaw * desired_body_z[:, 1],
            desired_body_z[:, 2],
        )
        half_roll = 0.5 * desired_roll
        half_pitch = 0.5 * desired_pitch
        half_yaw = 0.5 * desired_yaw
        cr, sr = torch.cos(half_roll), torch.sin(half_roll)
        cp, sp = torch.cos(half_pitch), torch.sin(half_pitch)
        cy, sy = torch.cos(half_yaw), torch.sin(half_yaw)
        desired_quaternion = torch.stack(
            (
                cr * cp * cy + sr * sp * sy,
                sr * cp * cy - cr * sp * sy,
                cr * sp * cy + sr * cp * sy,
                cr * cp * sy - sr * sp * cy,
            ),
            dim=1,
        )
    desired_quaternion = quat_limit_tilt(
        desired_quaternion, 0.9 * env.max_desired_tilt
    )

    if calibrated_hover_thrust is None:
        hover_thrust = torch.full_like(
            collective_force_ratio, env.hover_collective_thrust
        )
    else:
        hover_thrust = torch.as_tensor(
            calibrated_hover_thrust,
            device=position_error.device,
            dtype=position_error.dtype,
        )
    collective = hover_thrust * collective_force_ratio
    thrust_range = env.max_collective_thrust - env.min_collective_thrust
    central_slope = torch.minimum(
        torch.full_like(hover_thrust, 0.5 * thrust_range),
        torch.minimum(
            2.0 * (hover_thrust - env.min_collective_thrust),
            2.0 * (env.max_collective_thrust - hover_thrust),
        ),
    )
    raw_thrust = (collective - hover_thrust) / torch.clamp(
        central_slope, min=1e-6
    )

    action = torch.zeros(
        (position_error.shape[0], env.num_actions),
        device=position_error.device,
        dtype=position_error.dtype,
    )
    action[:, 0] = raw_thrust
    # decode_policy_action adds [1,0,0,0] before normalization. Subtracting
    # that identity bias here makes the decoded setpoint exactly q_d.
    action[:, 1:] = desired_quaternion
    action[:, 1] -= float(env.quaternion_identity_bias)
    return torch.clamp(action, -1.0, 1.0)


def _pd_teacher_action(env):
    """Return a conservative PX4-attitude action used only during training."""
    return _pd_teacher_from_state(
        env.rel_pos_payload,
        env.payload_lin_vel,
        env,
        calibrated_hover_thrust=env.policy_hover_thrust,
        cable_angle=env.cable_angle,
        cable_angle_velocity=env.cable_angle_vel,
        cable_position=env.cable_vector,
        vehicle_velocity=env.base_lin_vel,
        desired_yaw=env.command_yaw,
    )


def _pd_teacher_from_observation(observation, env):
    """Recover teacher targets from actor observations for PPO rehearsal."""
    position_error = observation[:, 0:3].clone()
    position_error[:, 0:2] /= float(env.obs_scales["rel_pos_xy"])
    position_error[:, 2] /= float(env.obs_scales["rel_pos_z"])
    payload_velocity = observation[:, 6:9].clone()
    payload_velocity[:, 0:2] /= float(env.obs_scales["lin_vel_xy"])
    payload_velocity[:, 2] /= float(env.obs_scales["lin_vel_z"])
    cable_angle = observation[:, 23:25].clone()
    cable_angle /= float(env.obs_scales.get("cable_angle", 1.0))
    cable_angle_velocity = observation[:, 25:27].clone()
    cable_angle_velocity /= float(env.obs_scales.get("cable_angle_vel", 0.1))
    cable_position = observation[:, 3:6].clone()
    cable_position /= float(env.obs_scales.get("cable_position", 1.0))
    vehicle_velocity = observation[:, 27:30].clone()
    vehicle_velocity /= float(env.obs_scales.get("vehicle_lin_vel", 1.0))
    calibrated_hover_thrust = observation[:, 33]
    if observation.shape[1] < 56:
        raise ValueError("yaw-command teacher requires schema-v4 observations")
    yaw_error = torch.atan2(observation[:, 34], observation[:, 35])
    current_yaw = torch.atan2(observation[:, 12], observation[:, 9])
    desired_yaw = torch.atan2(
        torch.sin(current_yaw + yaw_error),
        torch.cos(current_yaw + yaw_error),
    )
    return _pd_teacher_from_state(
        position_error,
        payload_velocity,
        env,
        calibrated_hover_thrust=calibrated_hover_thrust,
        cable_angle=cable_angle,
        cable_angle_velocity=cable_angle_velocity,
        cable_position=cable_position,
        vehicle_velocity=vehicle_velocity,
        desired_yaw=desired_yaw,
    )


def _pretrain_actor_from_teacher(runner, env, train_cfg):
    """Distil the stabilizing teacher into the actor, then discard the teacher."""
    steps = int(train_cfg["runner"].get("teacher_pretrain_steps", 0))
    if steps <= 0:
        env.reset()
        return

    actor = runner.alg.actor_critic.actor
    optimizer = torch.optim.Adam(
        actor.parameters(),
        lr=float(train_cfg["runner"].get("teacher_pretrain_learning_rate", 1e-3)),
    )
    obs, _ = env.reset()
    final_loss = float("nan")
    for step in range(steps):
        with torch.no_grad():
            teacher_action = _pd_teacher_action(env)
        predicted_action = actor(obs)
        loss = torch.mean(torch.square(predicted_action - teacher_action))
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
        optimizer.step()
        final_loss = loss.item()
        with torch.no_grad():
            # DAgger-style handover: collect later labels on states visited by
            # the actor itself, eliminating behavior-cloning covariate drift.
            actor_fraction = step / max(steps - 1, 1)
            executed_action = torch.lerp(
                teacher_action, predicted_action.detach(), actor_fraction
            )
            obs, _, _, _, _ = env.step(torch.clamp(executed_action, -1.0, 1.0))

    # Do not let teacher rollouts advance the task curriculum or leak episode
    # statistics into PPO logging.
    env.total_control_steps = 0
    env.reset()
    print(
        f"actor warm-started from PX4 PD teacher for {steps} steps "
        f"(final action MSE={final_loss:.6f})"
    )


def _seed_everything(seed):
    """Seed every RNG used before the managed checkpoint takes ownership."""
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_resume_configs(checkpoint_path):
    """Load the immutable policy/environment contract saved with a run."""
    checkpoint_path = os.path.abspath(os.path.expanduser(checkpoint_path))
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"resume checkpoint does not exist: {checkpoint_path}")
    log_dir = os.path.dirname(checkpoint_path)
    config_path = os.path.join(log_dir, "cfgs.pkl")
    if not os.path.isfile(config_path):
        raise FileNotFoundError(
            "managed resume requires cfgs.pkl beside the checkpoint; "
            f"missing {config_path}"
        )
    with open(config_path, "rb") as stream:
        configs = pickle.load(stream)
    if not isinstance(configs, (list, tuple)) or len(configs) != 5:
        raise ValueError(f"invalid saved training configuration: {config_path}")
    if not all(isinstance(config, dict) for config in configs):
        raise ValueError(f"saved training configuration must contain five mappings: {config_path}")
    return (*configs, log_dir, checkpoint_path)


def _set_initial_action_noise(runner, train_cfg):
    configured = train_cfg["runner"].get("initial_action_noise_std")
    if configured is None:
        return
    initial_std = torch.as_tensor(
        configured,
        device=runner.alg.actor_critic.std.device,
        dtype=runner.alg.actor_critic.std.dtype,
    )
    if initial_std.shape != runner.alg.actor_critic.std.shape:
        raise ValueError(
            "runner.initial_action_noise_std must have one value per policy action"
        )
    with torch.no_grad():
        runner.alg.actor_critic.std.copy_(initial_std)


def main():
    envkey = {
        "s1_waypoint_passing": "s1_env_config",
    }
    trainkey = {
        "s1_waypoint_passing": "s1_train_config",
    }

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-e",
        "--exp_name",
        type=str,
        choices=sorted(envkey),
        default="s1_waypoint_passing",
        help="configuration name; timestamped log directories are created automatically",
    )
    parser.add_argument("-v", "--vis", action="store_true", default=False)
    parser.add_argument("-B", "--num_envs", type=int, default=None)
    parser.add_argument(
        "--max_iterations",
        type=int,
        default=None,
        help=(
            "total completed PPO updates, including updates restored by --resume "
            "(default: saved target on resume, otherwise YAML value 1600)"
        ),
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="managed model_*.pt checkpoint; training continues in its run directory",
    )
    parser.add_argument(
        "--migrate-command-gate-v2",
        action="store_true",
        help=(
            "one-time migration for a pre-v2 managed run whose fixed RMSE "
            "gate stalled as command distance increased"
        ),
    )
    parser.add_argument(
        "--inertia-finetune-v1",
        action="store_true",
        help=(
            "branch a managed schema-v4 checkpoint into a new full-domain "
            "vehicle rotational-inertia curriculum"
        ),
    )
    parser.add_argument(
        "--append-inertia-course-v1",
        action="store_true",
        help=(
            "one-time in-place migration that appends vehicle-inertia stages "
            "after mass_change in a saved schema-v4 base run"
        ),
    )
    parser.add_argument(
        "--expand-generalization-v1",
        action="store_true",
        help=(
            "one-time in-place migration that appends a gradual wide-airframe "
            "generalization course"
        ),
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    current_dir = os.path.dirname(os.path.abspath(__file__))

    if args.resume:
        (
            env_cfg,
            obs_cfg,
            reward_cfg,
            command_cfg,
            train_cfg,
            log_dir,
            resume_path,
        ) = _load_resume_configs(args.resume)
        migration_pending = bool(args.migrate_command_gate_v2)
        inertia_finetune_pending = bool(args.inertia_finetune_v1)
        integrated_inertia_pending = bool(args.append_inertia_course_v1)
        generalization_pending = bool(args.expand_generalization_v1)
        if sum(
            (
                migration_pending,
                inertia_finetune_pending,
                integrated_inertia_pending,
                generalization_pending,
            )
        ) > 1:
            parser.error(
                "curriculum migration/fine-tune options are mutually exclusive"
            )
        if migration_pending:
            _apply_command_gate_migration(env_cfg, train_cfg)
        if inertia_finetune_pending:
            _apply_inertia_finetune(env_cfg, train_cfg)
            train_cfg["runner"]["finetune_source_checkpoint"] = resume_path
            timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")
            log_dir = os.path.join(
                current_dir, "logs", f"s1_waypoint_inertia_{timestamp}"
            )
            os.makedirs(log_dir, exist_ok=False)
        pre_inertia_stage_count = None
        pre_generalization_stage_count = None
        if integrated_inertia_pending:
            pre_inertia_stage_count = len(
                PerformanceCurriculum(env_cfg["curriculum"]).stages
            )
            _apply_integrated_inertia_course(env_cfg, train_cfg)
        if generalization_pending:
            pre_generalization_stage_count = len(
                PerformanceCurriculum(env_cfg["curriculum"]).stages
            )
            _apply_generalization_expansion(env_cfg, train_cfg)
        saved_num_envs = train_cfg.get("runner", {}).get("num_envs")
        if args.num_envs is None:
            args.num_envs = int(saved_num_envs or 512)
        if saved_num_envs is not None and int(saved_num_envs) != int(args.num_envs):
            raise ValueError(
                "resume must use the original vector-environment count "
                f"({saved_num_envs}); received {args.num_envs}"
            )
        saved_seed = int(train_cfg.get("seed", 1))
        if args.seed is not None and int(args.seed) != saved_seed:
            raise ValueError(
                f"resume must preserve the saved seed ({saved_seed}); "
                f"received {args.seed}"
            )
        if args.max_iterations is None:
            if inertia_finetune_pending:
                try:
                    checkpoint = torch.load(
                        resume_path, map_location="cpu", weights_only=False
                    )
                except TypeError:
                    checkpoint = torch.load(resume_path, map_location="cpu")
                args.max_iterations = int(checkpoint.get("iter", 0)) + 400
                del checkpoint
            else:
                args.max_iterations = int(
                    train_cfg.get("runner", {}).get("max_iterations", 1600)
                )
    else:
        if (
            args.migrate_command_gate_v2
            or args.inertia_finetune_v1
            or args.append_inertia_course_v1
            or args.expand_generalization_v1
        ):
            parser.error("migration/fine-tune options require --resume")
        migration_pending = False
        inertia_finetune_pending = False
        integrated_inertia_pending = False
        generalization_pending = False
        pre_inertia_stage_count = None
        pre_generalization_stage_count = None
        if args.num_envs is None:
            args.num_envs = 512
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")
        log_dir = os.path.join(
            current_dir, "logs", f"{args.exp_name}_{timestamp}"
        )
        os.makedirs(log_dir, exist_ok=False)
        env_cfg, obs_cfg, reward_cfg, command_cfg, train_cfg = process_config(
            args, current_dir, envkey, trainkey, save_dir=log_dir
        )
        if args.max_iterations is None:
            args.max_iterations = int(train_cfg["runner"].get("max_iterations", 1600))
        resume_path = None

    if args.max_iterations < 0:
        parser.error("--max_iterations cannot be negative")
    if args.num_envs <= 0:
        parser.error("--num_envs must be positive")
    train_cfg.setdefault("runner", {})["num_envs"] = int(args.num_envs)
    train_cfg["runner"]["max_iterations"] = int(args.max_iterations)
    seed = int(train_cfg.get("seed", 1) if args.seed is None else args.seed)
    train_cfg["seed"] = seed
    _seed_everything(seed)

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA training was requested but torch.cuda.is_available() is false"
        )
    if args.device.startswith("cuda"):
        torch.cuda.set_device(torch.device(args.device))
    gs.init(seed=seed, logging_level="error")

    if args.vis:
        env_cfg["visualize_target"] = True

    env = HoverEnv(
        num_envs=args.num_envs,
        env_cfg=env_cfg,
        obs_cfg=obs_cfg,
        reward_cfg=reward_cfg,
        command_cfg=command_cfg,
        show_viewer=args.vis,
        device=args.device,
    )

    curriculum = PerformanceCurriculum(env_cfg["curriculum"])
    runner = ManagedOnPolicyRunner(
        env,
        train_cfg,
        log_dir,
        device=args.device,
        performance_curriculum=curriculum,
    )

    install_safe_ppo_update(
        runner,
        train_cfg,
        teacher_action_fn=lambda observation: _pd_teacher_from_observation(
            observation, env
        ),
    )

    if resume_path is None and train_cfg["runner"].get(
        "zero_init_actor_output", False
    ):
        output_layer = next(
            module
            for module in reversed(list(runner.alg.actor_critic.actor.modules()))
            if isinstance(module, torch.nn.Linear)
        )
        torch.nn.init.zeros_(output_layer.weight)
        torch.nn.init.zeros_(output_layer.bias)
        print("actor output layer initialized to nominal hover/level action")

    if resume_path is None:
        _set_initial_action_noise(runner, train_cfg)
        _pretrain_actor_from_teacher(runner, env, train_cfg)
        with open(os.path.join(log_dir, "cfgs.pkl"), "wb") as stream:
            pickle.dump(
                [env_cfg, obs_cfg, reward_cfg, command_cfg, train_cfg], stream
            )
    elif inertia_finetune_pending:
        runner.load_for_finetune(resume_path, load_optimizer=True)
        env.reset()
        with open(os.path.join(log_dir, "cfgs.pkl"), "wb") as stream:
            pickle.dump(
                [env_cfg, obs_cfg, reward_cfg, command_cfg, train_cfg], stream
            )
        branch_checkpoint = os.path.join(
            log_dir,
            f"model_{runner.current_learning_iteration}_inertia_finetune_v1.pt",
        )
        runner.save(branch_checkpoint)
        print(
            f"branched inertia fine-tune from {resume_path} at completed "
            f"iteration {runner.current_learning_iteration}; clean checkpoint: "
            f"{branch_checkpoint}"
        )
    else:
        runner.load(
            resume_path,
            require_managed=True,
            strict_curriculum=not (
                integrated_inertia_pending or generalization_pending
            ),
        )
        if migration_pending:
            runner.performance_curriculum.reset_current_stage_evidence(
                next_iteration=runner.current_learning_iteration
            )
            runner.acceptance_streak = 0
            runner.accepted_iteration = None
            migration_checkpoint = os.path.join(
                log_dir,
                f"model_{runner.current_learning_iteration}_command_gate_v2.pt",
            )
            runner.save(migration_checkpoint)
            backup_path = _persist_migrated_configs(
                log_dir,
                (env_cfg, obs_cfg, reward_cfg, command_cfg, train_cfg),
            )
            print(
                f"migrated curriculum gate at iteration "
                f"{runner.current_learning_iteration}; old cfg saved as {backup_path}; "
                f"clean migration checkpoint: {migration_checkpoint}"
            )
        if integrated_inertia_pending:
            controller = runner.performance_curriculum
            if controller.completed:
                expected_old_final = int(pre_inertia_stage_count) - 1
                if controller.stage_index != expected_old_final:
                    raise ValueError(
                        "completed saved curriculum is not positioned at its "
                        "final mass_change stage"
                    )
                controller.stage_index += 1
                controller.reset_current_stage_evidence(
                    next_iteration=runner.current_learning_iteration
                )
            else:
                # Appending stages does not invalidate evidence for the unchanged
                # current base stage. Only final-domain acceptance must restart.
                controller.completed = False
                controller.completion_iteration = None
            runner.acceptance_streak = 0
            runner.accepted_iteration = None
            runner._apply_curriculum_to_env()
            migration_checkpoint = os.path.join(
                log_dir,
                f"model_{runner.current_learning_iteration}_integrated_inertia_v1.pt",
            )
            runner.save(migration_checkpoint)
            backup_path = _persist_migrated_configs(
                log_dir,
                (env_cfg, obs_cfg, reward_cfg, command_cfg, train_cfg),
                backup_label="integrated_inertia_v1",
            )
            print(
                f"appended inertia curriculum in place at iteration "
                f"{runner.current_learning_iteration}; old cfg saved as "
                f"{backup_path}; clean migration checkpoint: "
                f"{migration_checkpoint}"
            )
        if generalization_pending:
            controller = runner.performance_curriculum
            if controller.completed:
                expected_old_final = int(pre_generalization_stage_count) - 1
                if controller.stage_index != expected_old_final:
                    raise ValueError(
                        "completed saved curriculum is not positioned at its "
                        "final inertia stage"
                    )
                controller.stage_index += 1
                controller.reset_current_stage_evidence(
                    next_iteration=runner.current_learning_iteration
                )
            else:
                controller.completed = False
                controller.completion_iteration = None
            runner.acceptance_streak = 0
            runner.accepted_iteration = None
            runner._apply_curriculum_to_env()
            migration_checkpoint = os.path.join(
                log_dir,
                f"model_{runner.current_learning_iteration}_wide_generalization_v1.pt",
            )
            runner.save(migration_checkpoint)
            backup_path = _persist_migrated_configs(
                log_dir,
                (env_cfg, obs_cfg, reward_cfg, command_cfg, train_cfg),
                backup_label="wide_generalization_v1",
            )
            print(
                f"appended wide generalization curriculum at iteration "
                f"{runner.current_learning_iteration}; old cfg saved as "
                f"{backup_path}; clean migration checkpoint: "
                f"{migration_checkpoint}"
            )
        # Physics state is deliberately not serialized. Start every restored
        # session at a clean episode boundary *after* curriculum and RNG state
        # have been restored, so no pre-load easy-domain episode leaks in.
        env.reset()
        print(
            f"restored managed checkpoint {resume_path} at completed iteration "
            f"{runner.current_learning_iteration}; environments restarted at "
            "a clean episode boundary"
        )

    remaining_iterations = max(
        int(args.max_iterations) - int(runner.current_learning_iteration), 0
    )
    if remaining_iterations == 0:
        print(
            f"training target {args.max_iterations} is already satisfied; "
            "no PPO update was run"
        )
    else:
        runner.learn(
            num_learning_iterations=remaining_iterations,
            init_at_random_ep_len=resume_path is None,
        )

    final_model = os.path.join(
        log_dir, f"model_{runner.current_learning_iteration}.pt"
    )
    print(f"training finished at iteration {runner.current_learning_iteration}")
    print(f"final checkpoint: {final_model}")
    print(f"best validated checkpoint: {os.path.join(log_dir, 'model_best.pt')}")

if __name__ == "__main__":
    main()
