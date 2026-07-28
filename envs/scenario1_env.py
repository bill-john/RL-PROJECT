import torch
import math
import genesis as gs
import taichi as ti
from genesis.utils.geom import quat_to_xyz, inv_quat, transform_quat_by_quat, quat_to_R
from utils.px4_control import (
    PX4AttitudeRateController,
    decode_policy_action,
    quat_rotate,
    quat_rotate_inverse,
)
from utils.hover_thrust_estimator import update_hover_thrust_torch
from utils.policy_contract import validate_policy_contract


def gs_rand_float(lower, upper, shape, device):
    return (upper - lower) * torch.rand(size=shape, device=device) + lower


def _wrap_angle(angle):
    """Wrap Torch angles to [-pi, pi] without a branch at the boundary."""
    return torch.atan2(torch.sin(angle), torch.cos(angle))


@ti.kernel
def _set_batched_link_inertia(
    links_info: ti.template(),
    inertia: ti.types.ndarray(),
    link_idx: ti.i32,
    envs_idx: ti.types.ndarray(),
):
    """Set a full per-environment inertia tensor in Genesis batched link info."""
    for i_b_, i, j in ti.ndrange(envs_idx.shape[0], 3, 3):
        links_info[link_idx, envs_idx[i_b_]].inertial_i[i, j] = inertia[i_b_, i, j]


def _quat_multiply_wxyz(first, second):
    """Hamilton product for batched body-to-world wxyz quaternions."""
    w1, x1, y1, z1 = first.unbind(dim=-1)
    w2, x2, y2, z2 = second.unbind(dim=-1)
    return torch.stack(
        (
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ),
        dim=-1,
    )


class HoverEnv:
    def __init__(
        self,
        num_envs,
        env_cfg,
        obs_cfg,
        reward_cfg,
        command_cfg,
        show_viewer=False,
        device="cuda",
        eval_mode=False,
    ):
        self.device = torch.device(device)
        self.eval_mode = bool(eval_mode)
        self.total_control_steps = 0

        self.num_envs = num_envs
        self.num_obs = int(obs_cfg["num_obs"])
        self.num_privileged_obs = obs_cfg.get("num_privileged_obs")
        self.num_actions = int(env_cfg["num_actions"])
        self.num_commands = command_cfg["num_commands"]

        # Validate the complete semantic contract before constructing the
        # expensive Genesis scene. Shape-compatible but semantically different
        # policies must never reach evaluation or deployment.
        validate_policy_contract(env_cfg, obs_cfg)

        self.simulate_action_latency = env_cfg["simulate_action_latency"]
        self.policy_control_rate_hz = float(
            env_cfg.get("policy_control_rate_hz", 100.0)
        )
        if self.policy_control_rate_hz <= 0.0:
            raise ValueError("policy_control_rate_hz must be positive")
        self.dt = 1.0 / self.policy_control_rate_hz
        self.max_episode_length = math.ceil(env_cfg["episode_length_s"] / self.dt)
        self.supports_terminal_evaluation_metrics = True

        self.env_cfg = env_cfg
        self.obs_cfg = obs_cfg
        self.reward_cfg = reward_cfg
        self.command_cfg = command_cfg

        self.obs_scales = obs_cfg["obs_scales"]
        self.reward_scales = dict(reward_cfg["reward_scales"])
        self.min_collective_thrust = float(env_cfg.get("min_collective_thrust", 0.0))
        self.max_collective_thrust = float(env_cfg.get("max_collective_thrust", 1.0))
        self.thrust_action_mapping = env_cfg.get("thrust_action_mapping", "linear")
        self.quaternion_identity_bias = float(env_cfg.get("quaternion_identity_bias", 1.0))
        self.max_desired_tilt = math.radians(float(env_cfg.get("max_desired_tilt_deg", 35.0)))
        self.domain_rand_cfg = env_cfg.get("domain_randomization", {})
        self.randomize_vehicle_inertia = (
            self.domain_rand_cfg.get("vehicle_inertia_scale_range") is not None
        )
        self.hover_estimator_cfg = self.domain_rand_cfg.get("hover_thrust_estimator", {})
        self.inflight_mass_cfg = self.domain_rand_cfg.get("inflight_payload_mass_change", {})
        self.curriculum_cfg = env_cfg.get("curriculum", {})
        self.observation_noise_cfg = obs_cfg.get("observation_noise", {})
        self.curriculum_mode = str(self.curriculum_cfg.get("mode", "time")).lower()
        initial_factors = self.curriculum_cfg.get("initial_factors", {})
        self.adaptive_curriculum_factors = {
            name: float(initial_factors.get(name, 0.0))
            for name in self.curriculum_cfg.get(
                "stage_order", ("command", "domain", "mass_change")
            )
        }
        if not (0.0 <= self.min_collective_thrust < self.max_collective_thrust <= 1.0):
            raise ValueError("PX4 normalized collective thrust limits must satisfy 0 <= min < max <= 1")
        if self.quaternion_identity_bias <= 0.0:
            raise ValueError("quaternion_identity_bias must be positive")
        if self.thrust_action_mapping not in ("linear", "hover_centered"):
            raise ValueError("thrust_action_mapping must be linear or hover_centered")
        if not (0.0 < self.max_desired_tilt < math.pi / 2.0):
            raise ValueError("max_desired_tilt_deg must be between 0 and 90 degrees")

        # create scene
        self.scene = gs.Scene(
            # DroneEntity applies rotor forces once and Genesis clears them
            # after every rigid substep. With substeps > 1 this turns constant
            # thrust into an impulse followed by free fall, producing a
            # systematic position drift even when the net velocity is zero.
            sim_options=gs.options.SimOptions(dt=self.dt, substeps=1),
            viewer_options=gs.options.ViewerOptions(
                max_FPS=env_cfg["max_visualize_FPS"],
                camera_pos=(0.0, 7.0, 3.0),
                camera_lookat=(0.0, 0.0, 2.0),
                camera_fov=40,
            ),
            vis_options=gs.options.VisOptions(rendered_envs_idx=list(range(1)),
                                              background_color=(0.9, 0.9, 0.9)),
            rigid_options=gs.options.RigidOptions(
                dt=self.dt,
                constraint_solver=gs.constraint_solver.Newton,
                enable_collision=False,
                enable_joint_limit=False,
                batch_links_info=self.randomize_vehicle_inertia,
            ),
            show_viewer=show_viewer,
        )

        # add plane
        self.scene.add_entity(
            morph=gs.morphs.Plane(),
            surface=gs.surfaces.Default(
                diffuse_texture=gs.textures.ImageTexture(
                    image_path="urdf/plane/checker_blue.png"
                ),
            ),
        )

        # add target
        if self.env_cfg["visualize_target"]:
            self.target = self.scene.add_entity(
                morph=gs.morphs.Mesh(
                    file="meshes/sphere.obj",
                    scale=0.07,
                    fixed=False,
                    collision=False,
                ),
                surface=gs.surfaces.Rough(
                    diffuse_texture=gs.textures.ColorTexture(
                        color=(0.3, 0.3, 0.9),
                    ),
                ),
            )
        else:
            self.target = None

        if self.env_cfg["visualize_camera"]:
            self.cam = self.scene.add_camera(
                res=(1920, 1080),
                pos=(0.0, 10.0, 3.0),
                lookat=(0.0, 0.0, 1.5),
                fov=30,
                GUI=True,
            )

        self.base_init_pos = torch.tensor(self.env_cfg["base_init_pos"], device=self.device, dtype=gs.tc_float)
        self.base_init_quat = torch.tensor(self.env_cfg["base_init_quat"], device=self.device, dtype=gs.tc_float)
        self.nominal_cable_length = float(self.env_cfg["cable_length"])
        self.nominal_wheelbase = float(
            self.domain_rand_cfg.get("nominal_wheelbase_m", 0.22627417)
        )
        self.nominal_motor_kv = float(
            self.domain_rand_cfg.get("nominal_motor_kv", 1700.0)
        )
        if self.nominal_wheelbase <= 0.0 or self.nominal_motor_kv <= 0.0:
            raise ValueError("nominal wheelbase and motor KV must be positive")
        self.inv_base_init_quat = inv_quat(self.base_init_quat)
        self.default_dofs_pos = torch.zeros((self.num_envs, self.env_cfg['num_of_dofs']), device=self.device, dtype=gs.tc_float)

        self.drone = self.scene.add_entity(
            morph=gs.morphs.Drone(file="assets/suspended_system/real_sus_exp.urdf"),
            surface=gs.surfaces.Rough(
                diffuse_texture=gs.textures.ColorTexture(
                    color=(1.0, 0.2, 0.2),
                ),
            ),
        )

        # build scene
        self.scene.build(n_envs=num_envs)

        self.base_link = self.drone.get_link(name="base_link")
        self.payload_link = self.drone.get_link(name="end_sphere")
        self.nominal_vehicle_mass = float(self.base_link.get_mass())
        self.nominal_payload_mass = float(self.payload_link.get_mass())
        self.nominal_system_mass = float(self.drone.get_mass())
        self.nominal_vehicle_inertia = torch.as_tensor(
            self.base_link.inertial_i,
            device=self.device,
            dtype=gs.tc_float,
        ).clone()

        # A PX4 collective-thrust value is a normalized force demand.  Genesis
        # consumes RPM, so only this final actuator boundary uses sqrt(force).
        twr_max = float(self.env_cfg["TWR_max"])
        self.twr_max = twr_max
        if twr_max <= 1.0:
            raise ValueError("TWR_max must be greater than one for sustained flight")
        # This calibration makes u=1 correspond to TWR_max and u=1/TWR_max
        # to nominal hover. The scene intentionally uses one substep (above),
        # which is required by Genesis DroneEntity's one-force-call API.
        self.max_propeller_rpm = math.sqrt(
            twr_max
            * self.nominal_system_mass
            * 9.81
            / (self.drone.n_propellers * self.drone.KF)
        )

        px4_cfg = self.env_cfg["px4_control"]
        self.attitude_controller = PX4AttitudeRateController(
            num_envs=self.num_envs,
            device=self.device,
            attitude_p=px4_cfg["attitude_p"],
            yaw_weight=px4_cfg["yaw_weight"],
            rate_limit=torch.deg2rad(
                torch.tensor(px4_cfg["rate_limits_deg_s"], device=self.device, dtype=gs.tc_float)
            ),
            rate_p=px4_cfg["rate_p"],
            rate_i=px4_cfg["rate_i"],
            rate_d=px4_cfg["rate_d"],
            rate_ff=px4_cfg["rate_ff"],
            integrator_limit=px4_cfg["integrator_limits"],
        )

        # Continuous reward densities are integrated over time. Sparse event
        # rewards are already per occurrence and must not be multiplied by dt:
        # doing so silently turned crash=-20 into -0.2 and waypoint=50 into 0.5.
        self.reward_functions, self.episode_sums = dict(), dict()
        event_reward_names = {"waypoint", "crash"}
        for name in self.reward_scales.keys():
            if name not in event_reward_names:
                self.reward_scales[name] *= self.dt
            self.reward_functions[name] = getattr(self, "_reward_" + name)
            self.episode_sums[name] = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)

        # initialize buffers
        self.obs_buf = torch.zeros((self.num_envs, self.num_obs), device=self.device, dtype=gs.tc_float)
        self.privileged_obs_buf = (
            torch.zeros((self.num_envs, self.num_privileged_obs), device=self.device, dtype=gs.tc_float)
            if self.num_privileged_obs is not None else None
        )
        self.rew_buf = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)
        self.reset_buf = torch.ones((self.num_envs,), device=self.device, dtype=gs.tc_int)
        self.episode_length_buf = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_int)

        # Episode dynamics. Mass and payload COM shifts are applied to the
        # simulator in reset_idx(); these values remain hidden from Actor and
        # are exposed only to the asymmetric Critic where configured.
        self.vehicle_mass = torch.full((self.num_envs,), self.nominal_vehicle_mass, device=self.device)
        self.vehicle_inertia_scale = torch.ones(
            (self.num_envs,), device=self.device, dtype=gs.tc_float
        )
        self.payload_mass = torch.full((self.num_envs,), self.nominal_payload_mass, device=self.device)
        self.cable_length = torch.full((self.num_envs,), self.nominal_cable_length, device=self.device)
        self.wheelbase = torch.full(
            (self.num_envs,), self.nominal_wheelbase, device=self.device
        )
        self.motor_kv = torch.full(
            (self.num_envs,), self.nominal_motor_kv, device=self.device
        )
        self.motor_strength = torch.ones((self.num_envs,), device=self.device)
        self.motor_imbalance = torch.ones(
            (self.num_envs, self.drone.n_propellers), device=self.device
        )
        self.motor_time_constant = torch.zeros((self.num_envs,), device=self.device)
        self.payload_com_offset_local = torch.zeros((self.num_envs, 3), device=self.device)
        self.payload_init_pos = self.base_init_pos.unsqueeze(0).repeat(self.num_envs, 1)
        self.payload_init_pos[:, 2] -= self.cable_length

        latency_range = self.domain_rand_cfg.get("action_latency_steps_range", [0, 1])
        if int(min(latency_range)) < 0:
            raise ValueError("action latency cannot be negative")
        self.max_action_latency = int(max(latency_range)) if self.simulate_action_latency else 0
        self.action_history_steps = int(
            self.env_cfg.get("policy_action_history_steps", self.max_action_latency + 1)
        )
        if self.action_history_steps < self.max_action_latency + 1:
            raise ValueError(
                "policy_action_history_steps must cover the maximum action latency"
            )
        self.action_latency_steps = torch.zeros((self.num_envs,), device=self.device, dtype=torch.long)

        # Commands are desired payload positions.  Start at the payload's
        # initial position so the first generated waypoint is never (0, 0, 0).
        self.commands = self.payload_init_pos.clone()
        self.next_commands = self.commands.clone()
        self.command_yaw = torch.zeros(
            (self.num_envs,), device=self.device, dtype=gs.tc_float
        )
        self.next_command_yaw = self.command_yaw.clone()
        self.reached_target_mask = torch.zeros(
            (self.num_envs,), device=self.device, dtype=gs.tc_float
        )
        self.episode_waypoints = torch.zeros(
            (self.num_envs,), device=self.device, dtype=gs.tc_float
        )
        self.episode_tracking_error_sq_sum = torch.zeros_like(self.episode_waypoints)
        self.episode_payload_speed_sum = torch.zeros_like(self.episode_waypoints)
        self.episode_tracking_sample_count = torch.zeros_like(self.episode_waypoints)
        self.episode_desired_tilt_sum = torch.zeros_like(self.episode_waypoints)
        self.episode_cable_angle_sum = torch.zeros_like(self.episode_waypoints)
        self.episode_yaw_error_sum = torch.zeros_like(self.episode_waypoints)
        self.episode_max_height_error = torch.zeros_like(self.episode_waypoints)
        self.episode_settle_condition_sum = torch.zeros_like(self.episode_waypoints)
        self.settle_counter = torch.zeros(
            (self.num_envs,), device=self.device, dtype=torch.long
        )
        self.settle_hold_steps = max(
            int(round(float(self.env_cfg.get("at_target_hold_time_s", 0.0)) / self.dt)),
            1,
        )

        # Episode profiles keep the on-policy distribution diverse throughout
        # training: easy replay, full-command nominal, uniform frontier and
        # explicit parameter boundaries. The profile is sampled once per reset.
        self.PROFILE_FRONTIER = 0
        self.PROFILE_EASY = 1
        self.PROFILE_NOMINAL = 2
        self.PROFILE_BOUNDARY = 3
        self.episode_profile = torch.full(
            (self.num_envs,), self.PROFILE_FRONTIER, device=self.device, dtype=torch.long
        )
        curriculum_names = set(self.adaptive_curriculum_factors)
        curriculum_names.update(
            {
                "command",
                "vehicle_mass",
                "payload_mass",
                "motor_strength",
                "cable_length",
                "latency",
                "mass_change",
                "inertia",
                "generalization",
            }
        )
        self.episode_curriculum_factors = {
            name: torch.zeros(
                (self.num_envs,), device=self.device, dtype=gs.tc_float
            )
            for name in curriculum_names
        }

        self.actions = torch.zeros((self.num_envs, self.num_actions), device=self.device, dtype=gs.tc_float)
        neutral_thrust = min(max(1.0 / twr_max, self.min_collective_thrust), self.max_collective_thrust)
        self.hover_collective_thrust = neutral_thrust
        self.policy_hover_thrust = (
            torch.full(
                (self.num_envs,), neutral_thrust, device=self.device, dtype=gs.tc_float
            )
            if self.thrust_action_mapping == "hover_centered"
            else None
        )
        self.true_hover_thrust = torch.full(
            (self.num_envs,), neutral_thrust, device=self.device, dtype=gs.tc_float
        )
        self.hover_vertical_acceleration = torch.zeros(
            (self.num_envs,), device=self.device, dtype=gs.tc_float
        )
        self.hover_estimator_abs_error_sum = torch.zeros_like(self.true_hover_thrust)
        self.hover_estimator_sample_count = torch.zeros_like(self.true_hover_thrust)
        self.next_mass_change_step = torch.full(
            (self.num_envs,), self.max_episode_length + 1, device=self.device, dtype=torch.long
        )
        self.episode_mass_change_count = torch.zeros(
            (self.num_envs,), device=self.device, dtype=gs.tc_int
        )
        self.episode_mass_increase_count = torch.zeros_like(self.episode_mass_change_count)
        self.episode_mass_decrease_count = torch.zeros_like(self.episode_mass_change_count)
        if self.policy_hover_thrust is None:
            neutral_raw_thrust = (
                2.0 * (neutral_thrust - self.min_collective_thrust)
                / max(self.max_collective_thrust - self.min_collective_thrust, 1e-6) - 1.0
            )
        else:
            neutral_raw_thrust = 0.0
        self.neutral_action = torch.zeros((self.num_actions,), device=self.device, dtype=gs.tc_float)
        self.neutral_action[0] = neutral_raw_thrust
        self.action_history = self.neutral_action.view(1, 1, -1).repeat(
            self.num_envs, self.action_history_steps, 1
        )
        self.collective_thrust = torch.full((self.num_envs,), neutral_thrust, device=self.device)
        self.motor_thrust = torch.full(
            (self.num_envs, self.drone.n_propellers), neutral_thrust, device=self.device
        )
        self.commanded_motor_thrust = self.motor_thrust.clone()
        self.motor_rpm = torch.zeros_like(self.motor_thrust)
        self.desired_quat = torch.zeros((self.num_envs, 4), device=self.device)
        self.desired_quat[:, 0] = 1.0
        self.desired_tilt = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)
        self.episode_max_desired_tilt = torch.zeros_like(self.desired_tilt)
        self.last_collective_thrust = self.collective_thrust.clone()
        self.last_desired_quat = self.desired_quat.clone()
        self.last_setpoint = torch.cat((self.collective_thrust[:, None], self.desired_quat), dim=1)

        # quadrotor related states
        self.base_pos = torch.zeros((self.num_envs, 3), device=self.device, dtype=gs.tc_float)
        self.base_quat = torch.zeros((self.num_envs, 4), device=self.device, dtype=gs.tc_float)
        self.base_euler = torch.zeros((self.num_envs, 3), device=self.device, dtype=gs.tc_float)
        self.base_lin_vel = torch.zeros((self.num_envs, 3), device=self.device, dtype=gs.tc_float)
        self.base_ang_vel = torch.zeros((self.num_envs, 3), device=self.device, dtype=gs.tc_float)
        self.last_body_rates = torch.zeros_like(self.base_ang_vel)
        self.last_base_pos = torch.zeros_like(self.base_pos)

        # payload related states
        self.payload_pos = torch.zeros((self.num_envs, 3), device=self.device, dtype=gs.tc_float)
        self.last_payload_pos = torch.zeros_like(self.payload_pos)
        self.payload_lin_vel = torch.zeros((self.num_envs, 3), device=self.device, dtype=gs.tc_float)
        self.cable_angle = torch.zeros((self.num_envs, 2), device=self.device, dtype=gs.tc_float)  # [pitch, roll] angles
        self.last_cable_angle = torch.zeros_like(self.cable_angle)
        self.cable_angle_vel = torch.zeros_like(self.cable_angle)
        self.cable_body_angle = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)
        self.cable_vector = torch.zeros((self.num_envs, 3), device=self.device, dtype=gs.tc_float)
        self.max_safe_cable_angle = math.radians(self.env_cfg.get("max_safe_cable_angle_deg", 80))
        self.safety_violation_count = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_int)
        self.max_safety_violations = self.env_cfg.get("max_safety_violations", 10)
        self.max_roll = math.radians(self.env_cfg["termination_if_roll_greater_than"])
        self.max_pitch = math.radians(self.env_cfg["termination_if_pitch_greater_than"])

        self.termination_tilt = torch.zeros((self.num_envs,), device=self.device, dtype=torch.bool)
        self.termination_position = torch.zeros_like(self.termination_tilt)
        self.termination_ground = torch.zeros_like(self.termination_tilt)
        self.termination_swing_count = torch.zeros_like(self.termination_tilt)
        self.termination_cable_angle = torch.zeros_like(self.termination_tilt)

        self.extras = dict()

    def _resample_commands(self, envs_idx):
        if len(envs_idx) == 0:
            return
        self.commands[envs_idx] = self.next_commands[envs_idx]
        self.command_yaw[envs_idx] = self.next_command_yaw[envs_idx]

        factor = self._curriculum_factor("command")
        initial_scale = float(self.curriculum_cfg.get("initial_command_scale", 1.0))
        episode_factor = self.episode_curriculum_factors.get("command")
        factors = (
            episode_factor[envs_idx]
            if episode_factor is not None
            else torch.full(
                (len(envs_idx),), factor, device=self.device, dtype=gs.tc_float
            )
        )
        command_scale = initial_scale + (1.0 - initial_scale) * factors
        easy = self.episode_profile[envs_idx] == self.PROFILE_EASY
        easy_factor = torch.clamp(
            factors,
            max=float(self.domain_rand_cfg.get("easy_command_factor", 0.25)),
        )
        command_scale[easy] = initial_scale + (1.0 - initial_scale) * easy_factor[easy]

        def scaled_range(key, center, axis, max_step):
            lower, upper = (float(value) for value in self.command_cfg[key])
            workspace_lower = center + (lower - center) * command_scale
            workspace_upper = center + (upper - center) * command_scale
            current = self.commands[envs_idx, axis]
            local_step = float(max_step) * command_scale
            return (
                torch.maximum(workspace_lower, current - local_step),
                torch.minimum(workspace_upper, current + local_step),
            )

        max_step_xy = float(self.command_cfg.get("max_waypoint_step_xy", 1.5))
        max_step_z = float(self.command_cfg.get("max_waypoint_step_z", 0.75))
        x_range = scaled_range(
            "pos_x_range", float(self.base_init_pos[0]), 0, max_step_xy
        )
        y_range = scaled_range(
            "pos_y_range", float(self.base_init_pos[1]), 1, max_step_xy
        )
        nominal_payload_z = float(self.base_init_pos[2]) - self.nominal_cable_length
        z_range = scaled_range("pos_z_range", nominal_payload_z, 2, max_step_z)
        self.next_commands[envs_idx, 0] = gs_rand_float(*x_range, (len(envs_idx),), self.device)
        self.next_commands[envs_idx, 1] = gs_rand_float(*y_range, (len(envs_idx),), self.device)
        self.next_commands[envs_idx, 2] = gs_rand_float(*z_range, (len(envs_idx),), self.device)
        yaw_range_deg = self.command_cfg.get("yaw_range_deg", [-180.0, 180.0])
        if len(yaw_range_deg) != 2:
            raise ValueError("command.yaw_range_deg must contain [min, max]")
        yaw_lower, yaw_upper = (math.radians(float(value)) for value in yaw_range_deg)
        if yaw_lower > yaw_upper or yaw_lower < -math.pi or yaw_upper > math.pi:
            raise ValueError("command yaw range must be ordered inside [-180, 180] deg")
        max_yaw_step = math.radians(
            float(self.command_cfg.get("max_waypoint_step_yaw_deg", 60.0))
        )
        yaw_delta = (
            2.0 * torch.rand(len(envs_idx), device=self.device) - 1.0
        ) * max_yaw_step * command_scale
        sampled_yaw = _wrap_angle(self.command_yaw[envs_idx] + yaw_delta)
        # For a restricted yaw workspace, reject wrapping outside that range by
        # projecting to its nearest valid boundary. The default full S1 range
        # remains continuous across +/-pi.
        if yaw_lower > -math.pi or yaw_upper < math.pi:
            sampled_yaw = torch.clamp(sampled_yaw, yaw_lower, yaw_upper)
        self.next_command_yaw[envs_idx] = sampled_yaw

    def _curriculum_factor(self, schedule=None):
        if self.eval_mode or not bool(self.curriculum_cfg.get("enabled", False)):
            return 1.0
        if getattr(self, "curriculum_mode", "time") == "performance":
            adaptive_factors = getattr(self, "adaptive_curriculum_factors", {})
            if schedule is None:
                values = tuple(adaptive_factors.values())
                return min(values) if values else 1.0
            if schedule == "domain":
                names = (
                    "vehicle_mass",
                    "payload_mass",
                    "cable_length",
                    "motor_strength",
                    "latency",
                )
                values = [adaptive_factors.get(name, 0.0) for name in names]
                return sum(values) / len(values)
            return min(max(adaptive_factors.get(schedule, 0.0), 0.0), 1.0)
        prefix = f"{schedule}_" if schedule else ""
        warmup = max(
            int(
                self.curriculum_cfg.get(
                    prefix + "warmup_steps",
                    self.curriculum_cfg.get("warmup_steps", 0),
                )
            ),
            0,
        )
        ramp = max(
            int(
                self.curriculum_cfg.get(
                    prefix + "ramp_steps",
                    self.curriculum_cfg.get("ramp_steps", 1),
                )
            ),
            1,
        )
        return min(max((self.total_control_steps - warmup) / ramp, 0.0), 1.0)

    def set_curriculum_factors(self, factors):
        """Install runner-managed factors without changing the policy contract."""
        for name in self.adaptive_curriculum_factors:
            if name in factors:
                self.adaptive_curriculum_factors[name] = min(
                    max(float(factors[name]), 0.0), 1.0
                )

    def get_curriculum_factors(self):
        return dict(self.adaptive_curriculum_factors)

    def _assign_episode_profiles(self, envs_idx):
        """Snapshot difficulty and sample replay/frontier profiles for a reset."""
        if len(envs_idx) == 0:
            return
        self.episode_profile[envs_idx] = self.PROFILE_FRONTIER
        if not self.eval_mode and bool(self.domain_rand_cfg.get("enabled", False)):
            easy_fraction = float(
                self.domain_rand_cfg.get("easy_episode_fraction", 0.0)
            )
            nominal_fraction = float(
                self.domain_rand_cfg.get("nominal_episode_fraction", 0.0)
            )
            boundary_fraction = float(
                self.domain_rand_cfg.get("boundary_episode_fraction", 0.0)
            )
            if min(easy_fraction, nominal_fraction, boundary_fraction) < 0.0 or (
                easy_fraction + nominal_fraction + boundary_fraction > 1.0
            ):
                raise ValueError("episode profile fractions must be non-negative and sum to <= 1")
            draw = torch.rand(len(envs_idx), device=self.device)
            self.episode_profile[envs_idx[draw < easy_fraction]] = self.PROFILE_EASY
            nominal_limit = easy_fraction + nominal_fraction
            nominal = (draw >= easy_fraction) & (draw < nominal_limit)
            self.episode_profile[envs_idx[nominal]] = self.PROFILE_NOMINAL
            boundary_limit = nominal_limit + boundary_fraction
            boundary = (draw >= nominal_limit) & (draw < boundary_limit)
            self.episode_profile[envs_idx[boundary]] = self.PROFILE_BOUNDARY

        for name, values in self.episode_curriculum_factors.items():
            values[envs_idx] = self._curriculum_factor(name)

    def _settle_conditions(self):
        """Return the per-axis physical conditions used by the success gate."""
        position_ok = torch.norm(self.rel_pos_payload, dim=1) < self.env_cfg["at_target_threshold"]
        velocity_ok = torch.norm(self.payload_lin_vel, dim=1) < self.env_cfg.get(
            "at_target_payload_speed_threshold", 0.15
        )
        swing_angle_ok = torch.norm(self.cable_angle, dim=1) < math.radians(
            self.env_cfg.get("at_target_swing_angle_deg", 5.0)
        )
        swing_rate_ok = torch.norm(self.cable_angle_vel, dim=1) < self.env_cfg.get(
            "at_target_swing_rate_threshold", 0.2
        )
        yaw_error = _wrap_angle(self.command_yaw - self.base_euler[:, 2])
        yaw_ok = torch.abs(yaw_error) < math.radians(
            float(self.env_cfg.get("at_target_yaw_error_deg", 8.0))
        )
        return position_ok, velocity_ok, swing_angle_ok, swing_rate_ok, yaw_ok

    def _at_target(self):
        """Require continuously settled state, matching Deployment semantics."""
        conditions = self._settle_conditions()
        settled = torch.stack(conditions, dim=1).all(dim=1)
        self.episode_settle_condition_sum += settled.float()
        self.settle_counter[:] = torch.where(
            settled, self.settle_counter + 1, torch.zeros_like(self.settle_counter)
        )
        return (self.settle_counter >= self.settle_hold_steps).nonzero(
            as_tuple=False
        ).flatten()

    def _select_delayed_action(self, actions):
        if self.action_history_steps > 1:
            self.action_history[:, 1:] = self.action_history[:, :-1].clone()
        self.action_history[:, 0] = actions
        env_ids = torch.arange(self.num_envs, device=self.device)
        return self.action_history[env_ids, self.action_latency_steps]

    def _update_state(self):
        self.last_base_pos[:] = self.base_pos
        self.base_pos[:] = self.drone.get_pos()
        self.base_quat[:] = self.drone.get_quat()
        self.base_euler = quat_to_xyz(
            transform_quat_by_quat(torch.ones_like(self.base_quat) * self.inv_base_init_quat, self.base_quat)
        )
        self.base_lin_vel[:] = self.drone.get_vel()
        base_ang_vel_world = self.drone.get_ang()
        self.base_ang_vel[:] = quat_rotate_inverse(self.base_quat, base_ang_vel_world)
        self.rel_pos = self.commands - self.base_pos
        self.last_rel_pos = self.commands - self.last_base_pos

        self.last_payload_pos[:] = self.payload_pos
        payload_link_pos = self.payload_link.get_pos()
        payload_link_quat = self.payload_link.get_quat()
        payload_offset_world = quat_rotate(payload_link_quat, self.payload_com_offset_local)
        payload_link_ang_world = self.payload_link.get_ang()
        self.payload_pos[:] = payload_link_pos + payload_offset_world
        self.payload_lin_vel[:] = (
            self.payload_link.get_vel()
            + torch.linalg.cross(payload_link_ang_world, payload_offset_world, dim=1)
        )
        self.rel_pos_payload = self.commands - self.payload_pos
        self.last_rel_pos_payload = self.commands - self.last_payload_pos
        self.next_rel_pos_payload = self.next_commands - self.payload_pos

    @staticmethod
    def _normalize_parameter(value, limits):
        lower, upper = float(limits[0]), float(limits[1])
        if upper <= lower:
            return torch.zeros_like(value)
        return torch.clamp(2.0 * (value - lower) / (upper - lower) - 1.0, -1.0, 1.0)

    def _compute_observations(self):
        rotmat_flat = quat_to_R(self.base_quat).reshape(self.num_envs, 9)
        rel_pos = self.rel_pos_payload.clone()
        cable_position = self.payload_pos - self.base_pos
        payload_velocity = self.payload_lin_vel.clone()
        previous_setpoint = self.last_setpoint.clone()
        cable_angle = self.cable_angle.clone()
        cable_angle_velocity = self.cable_angle_vel.clone()
        vehicle_velocity = self.base_lin_vel.clone()
        body_rates = self.base_ang_vel.clone()
        hover_center = (
            self.policy_hover_thrust.clone()
            if self.policy_hover_thrust is not None
            else torch.full_like(self.vehicle_mass, self.hover_collective_thrust)
        )
        yaw_error = _wrap_angle(self.command_yaw - self.base_euler[:, 2])

        noise_cfg = self.observation_noise_cfg
        if (
            (
                not self.eval_mode
                or bool(self.env_cfg.get("evaluate_observation_noise", False))
            )
            and bool(noise_cfg.get("enabled", False))
        ):
            rel_pos += float(noise_cfg.get("rel_pos_std_m", 0.0)) * torch.randn_like(rel_pos)
            cable_position += float(
                noise_cfg.get("cable_position_std_m", 0.0)
            ) * torch.randn_like(cable_position)
            payload_velocity += float(
                noise_cfg.get("payload_velocity_std_mps", 0.0)
            ) * torch.randn_like(payload_velocity)
            vehicle_velocity += float(
                noise_cfg.get("vehicle_velocity_std_mps", 0.0)
            ) * torch.randn_like(vehicle_velocity)
            body_rates += float(
                noise_cfg.get("body_rate_std_rps", 0.0)
            ) * torch.randn_like(body_rates)
            hover_center += float(
                noise_cfg.get("hover_thrust_std", 0.0)
            ) * torch.randn_like(hover_center)
            rotmat_flat += float(
                noise_cfg.get("attitude_matrix_std", 0.0)
            ) * torch.randn_like(rotmat_flat)
            previous_setpoint += float(
                noise_cfg.get("previous_setpoint_std", 0.0)
            ) * torch.randn_like(previous_setpoint)
            cable_angle += math.radians(
                float(noise_cfg.get("cable_angle_std_deg", 0.0))
            ) * torch.randn_like(cable_angle)
            cable_angle_velocity += float(
                noise_cfg.get("cable_angle_rate_std_rps", 0.0)
            ) * torch.randn_like(cable_angle_velocity)
            yaw_error = _wrap_angle(
                yaw_error
                + math.radians(float(noise_cfg.get("yaw_error_std_deg", 0.0)))
                * torch.randn_like(yaw_error)
            )

        self.obs_buf = torch.cat(
            [
                torch.clip(rel_pos[:, 0:2] * self.obs_scales["rel_pos_xy"], -1, 1),
                torch.clip(rel_pos[:, 2:3] * self.obs_scales["rel_pos_z"], -1, 1),
                torch.clip(
                    cable_position * self.obs_scales.get("cable_position", 1.0),
                    -1,
                    1,
                ),
                torch.clip(payload_velocity[:, 0:2] * self.obs_scales["lin_vel_xy"], -1, 1),
                torch.clip(payload_velocity[:, 2:3] * self.obs_scales["lin_vel_z"], -1, 1),
                rotmat_flat,
                previous_setpoint,
                torch.clip(cable_angle * self.obs_scales.get("cable_angle", 1.0), -1, 1),
                torch.clip(
                    cable_angle_velocity
                    * self.obs_scales.get("cable_angle_vel", 0.1),
                    -1,
                    1,
                ),
                torch.clip(
                    vehicle_velocity
                    * self.obs_scales.get("vehicle_lin_vel", 1.0),
                    -1,
                    1,
                ),
                torch.clip(
                    body_rates * self.obs_scales.get("body_rate", 1.0),
                    -1,
                    1,
                ),
                torch.clip(hover_center[:, None], 0.0, 1.0),
                torch.stack((torch.sin(yaw_error), torch.cos(yaw_error)), dim=1),
                self.action_history.reshape(self.num_envs, -1),
            ],
            dim=-1,
        )
        if self.obs_buf.shape[1] != self.num_obs:
            raise RuntimeError(f"observation schema produced {self.obs_buf.shape[1]} values, expected {self.num_obs}")

        if getattr(self, "privileged_obs_buf", None) is not None:
            cfg = self.domain_rand_cfg
            domain_parameters = torch.stack(
                (
                    self._normalize_parameter(
                        self.vehicle_mass, cfg.get("vehicle_mass_range", [self.nominal_vehicle_mass] * 2)
                    ),
                    self._normalize_parameter(
                        self.payload_mass, cfg.get("payload_mass_range", [self.nominal_payload_mass] * 2)
                    ),
                    self._normalize_parameter(
                        self.cable_length, cfg.get("cable_length_range", [self.nominal_cable_length] * 2)
                    ),
                    self._normalize_parameter(self.motor_strength, cfg.get("motor_strength_range", [1.0, 1.0])),
                    self._normalize_parameter(
                        self.action_latency_steps.float(),
                        cfg.get("action_latency_steps_range", [0, 0]),
                    ),
                    self._normalize_parameter(
                        self.policy_hover_thrust
                        if self.policy_hover_thrust is not None
                        else torch.full_like(
                            self.vehicle_mass, self.hover_collective_thrust
                        ),
                        [
                            float(
                                self.hover_estimator_cfg.get(
                                    "min", self.min_collective_thrust
                                )
                            ),
                            float(
                                self.hover_estimator_cfg.get(
                                    "max", self.max_collective_thrust
                                )
                            ),
                        ],
                    ),
                ),
                dim=1,
            )
            actuator_parameters = torch.cat(
                (
                    self._normalize_parameter(
                        self.motor_time_constant,
                        cfg.get("motor_time_constant_range", [0.0, 0.0]),
                    )[:, None],
                    self._normalize_parameter(
                        self.motor_imbalance,
                        cfg.get("per_motor_strength_range", [1.0, 1.0]),
                    ),
                ),
                dim=1,
            )
            domain_parameters = torch.cat(
                (domain_parameters, actuator_parameters), dim=1
            )
            self.privileged_obs_buf = torch.cat((self.obs_buf, domain_parameters), dim=1)

    def step(self, actions):
        # Episode summaries are events, not persistent state. Keeping the key
        # alive made the runner append the same reset batch on every following
        # step and distorted TensorBoard means.
        self.extras.pop("episode", None)
        self.extras.pop("terminal_metrics", None)
        self.total_control_steps += 1
        self._apply_inflight_mass_changes()
        self.actions = torch.clip(actions, -self.env_cfg["clip_actions"], self.env_cfg["clip_actions"])
        exec_actions = self._select_delayed_action(self.actions)

        current_quat = self.drone.get_quat()
        self.collective_thrust, self.desired_quat, self.thrust_body_z = decode_policy_action(
            exec_actions,
            thrust_min=self.min_collective_thrust,
            thrust_max=self.max_collective_thrust,
            hover_thrust=self.policy_hover_thrust,
            quaternion_identity_bias=self.quaternion_identity_bias,
            fallback_quat=current_quat,
            max_tilt_rad=self.max_desired_tilt,
        )
        desired_rotmat = quat_to_R(self.desired_quat)
        self.desired_tilt[:] = torch.acos(
            torch.clamp(desired_rotmat[:, 2, 2], -1.0, 1.0)
        )
        self.episode_max_desired_tilt[:] = torch.maximum(
            self.episode_max_desired_tilt, self.desired_tilt
        )

        angular_velocity_world = self.drone.get_ang()
        body_rates = quat_rotate_inverse(current_quat, angular_velocity_world)
        rate_setpoint = self.attitude_controller.attitude_control(current_quat, self.desired_quat)
        angular_accel = (body_rates - self.last_body_rates) / self.dt
        self.last_body_rates[:] = body_rates
        normalized_torque = self.attitude_controller.rate_control(
            body_rates, rate_setpoint, angular_accel, self.dt
        )
        self.commanded_motor_thrust[:] = self.attitude_controller.mix(
            self.collective_thrust, normalized_torque
        )
        motor_alpha = torch.where(
            self.motor_time_constant > 1e-6,
            1.0 - torch.exp(-self.dt / torch.clamp(self.motor_time_constant, min=1e-6)),
            torch.ones_like(self.motor_time_constant),
        )
        self.motor_thrust += motor_alpha[:, None] * (
            self.commanded_motor_thrust - self.motor_thrust
        )
        effective_motor_thrust = self._effective_motor_thrust(self.motor_thrust)
        self.motor_rpm[:] = self.max_propeller_rpm * torch.sqrt(
            torch.clamp(
                effective_motor_thrust
                * self.motor_strength[:, None]
                * self.motor_imbalance,
                min=0.0,
            )
        )
        self.drone.set_propellels_rpm(self.motor_rpm)

        # update target pos
        if self.target is not None:
            self.target.set_pos(self.commands, zero_velocity=True, envs_idx=list(range(self.num_envs)))
        previous_vertical_velocity = self.base_lin_vel[:, 2].clone()
        self.scene.step()

        # update buffers
        self.episode_length_buf += 1
        self._update_state()
        self._update_hover_thrust_estimator(previous_vertical_velocity)
        self.episode_tracking_error_sq_sum += torch.sum(
            torch.square(self.rel_pos_payload), dim=1
        )
        self.episode_payload_speed_sum += torch.linalg.vector_norm(
            self.payload_lin_vel, dim=1
        )
        self.episode_desired_tilt_sum += self.desired_tilt
        self.episode_max_height_error[:] = torch.maximum(
            self.episode_max_height_error, torch.abs(self.rel_pos_payload[:, 2])
        )
        self.episode_tracking_sample_count += 1.0

        # update safety-related states
        self._update_safety_states()
        self.episode_cable_angle_sum += torch.linalg.vector_norm(
            self.cable_angle, dim=1
        )
        self.episode_yaw_error_sum += torch.abs(
            _wrap_angle(self.command_yaw - self.base_euler[:, 2])
        )

        # Check termination. quat_to_xyz() returns radians while the YAML
        # safety limits are deliberately human-readable degrees.
        self.termination_tilt = (
            (torch.abs(self.base_euler[:, 1]) > self.max_pitch)
            | (torch.abs(self.base_euler[:, 0]) > self.max_roll)
        )
        self.termination_position = (
            (torch.abs(self.rel_pos_payload[:, 0]) > self.env_cfg["termination_if_x_greater_than"])
            | (torch.abs(self.rel_pos_payload[:, 1]) > self.env_cfg["termination_if_y_greater_than"])
            | (torch.abs(self.rel_pos_payload[:, 2]) > self.env_cfg["termination_if_z_greater_than"])
        )
        self.termination_ground = self.base_pos[:, 2] < self.env_cfg["termination_if_close_to_ground"]
        self.termination_swing_count = self.safety_violation_count > self.max_safety_violations
        self.termination_cable_angle = self.cable_body_angle > self.env_cfg.get(
            "termination_cable_angle_threshold", math.radians(90)
        )
        self.crash_condition = (
            self.termination_tilt
            | self.termination_position
            | self.termination_ground
            | self.termination_swing_count
            | self.termination_cable_angle
        )
        reached_target_idx = self._at_target()
        reached_target_idx = reached_target_idx[
            ~self.crash_condition[reached_target_idx]
        ]
        self.settle_counter[self.crash_condition] = 0
        self.reached_target_mask.zero_()
        self.reached_target_mask[reached_target_idx] = 1.0

        timeout_condition = self.episode_length_buf >= self.max_episode_length
        self.reset_buf = timeout_condition | self.crash_condition

        # A crash on the final time-limit step is a terminal failure, not a
        # truncation whose critic value should be bootstrapped by PPO.
        time_out_idx = (timeout_condition & ~self.crash_condition).nonzero(
            as_tuple=False
        ).flatten()
        self.extras["time_outs"] = torch.zeros_like(self.reset_buf, device=self.device, dtype=gs.tc_float)
        self.extras["time_outs"][time_out_idx] = 1.0

        # Rewards use the terminal state. Resetting first would accidentally
        # score a fresh vehicle state against the previous episode's action.
        self.rew_buf[:] = 0.0
        for name, reward_func in self.reward_functions.items():
            rew = reward_func() * self.reward_scales[name]
            self.rew_buf += rew
            self.episode_sums[name] += rew

        dones = self.reset_buf.clone()
        if len(reached_target_idx) > 0:
            self.episode_waypoints[reached_target_idx] += 1.0
            advance_idx = reached_target_idx[~dones[reached_target_idx].bool()]
            self._resample_commands(advance_idx)
            if len(advance_idx) > 0:
                self.settle_counter[advance_idx] = 0
                self.rel_pos_payload[advance_idx] = self.commands[advance_idx] - self.payload_pos[advance_idx]
                self.next_rel_pos_payload[advance_idx] = self.next_commands[advance_idx] - self.payload_pos[advance_idx]

        done_ids = dones.nonzero(as_tuple=False).flatten()
        if len(done_ids) > 0:
            samples = torch.clamp(
                self.episode_tracking_sample_count[done_ids], min=1.0
            )
            estimator_samples = torch.clamp(
                self.hover_estimator_sample_count[done_ids], min=1.0
            )
            self.extras["terminal_metrics"] = {
                "env_ids": done_ids.clone(),
                "position_rmse_m": torch.sqrt(
                    self.episode_tracking_error_sq_sum[done_ids] / samples
                ).clone(),
                "mean_payload_speed_mps": (
                    self.episode_payload_speed_sum[done_ids] / samples
                ).clone(),
                "mean_cable_angle_rad": (
                    self.episode_cable_angle_sum[done_ids] / samples
                ).clone(),
                "mean_yaw_error_rad": (
                    self.episode_yaw_error_sum[done_ids] / samples
                ).clone(),
                "mean_desired_tilt_rad": (
                    self.episode_desired_tilt_sum[done_ids] / samples
                ).clone(),
                "hover_estimator_mae": (
                    self.hover_estimator_abs_error_sum[done_ids]
                    / estimator_samples
                ).clone(),
                "settled_waypoints": self.episode_waypoints[done_ids].clone(),
                "success_on_terminal_transition": self.reached_target_mask[
                    done_ids
                ].clone(),
                "episode_length_steps": self.episode_length_buf[done_ids]
                .float()
                .clone(),
                "max_height_error_m": self.episode_max_height_error[
                    done_ids
                ].clone(),
                "max_desired_tilt_rad": self.episode_max_desired_tilt[
                    done_ids
                ].clone(),
                "crash": self.crash_condition[done_ids].float().clone(),
                "timeout": (
                    timeout_condition[done_ids] & ~self.crash_condition[done_ids]
                )
                .float()
                .clone(),
                "termination_tilt": self.termination_tilt[done_ids]
                .float()
                .clone(),
                "termination_position": self.termination_position[done_ids]
                .float()
                .clone(),
                "termination_ground": self.termination_ground[done_ids]
                .float()
                .clone(),
                "termination_swing_count": self.termination_swing_count[
                    done_ids
                ]
                .float()
                .clone(),
                "termination_cable_angle": self.termination_cable_angle[
                    done_ids
                ]
                .float()
                .clone(),
            }
        self.last_collective_thrust[:] = self.collective_thrust
        self.last_desired_quat[:] = self.desired_quat
        self.last_setpoint = torch.cat((self.collective_thrust[:, None], self.desired_quat), dim=1)
        self.reset_idx(dones.nonzero(as_tuple=False).flatten())
        self._compute_observations()

        return self.obs_buf, self.privileged_obs_buf, self.rew_buf, dones, self.extras

    def get_observations(self):
        return self.obs_buf

    def get_privileged_observations(self):
        return self.privileged_obs_buf

    def _sample_initial_pose(self, envs_idx):
        """Sample a bounded recovery pose without leaking it to the actor."""
        count = len(envs_idx)
        cfg = self.domain_rand_cfg.get("initial_state_randomization", {})
        state_dtype = getattr(gs, "tc_float", self.base_init_pos.dtype)
        position_max = torch.as_tensor(
            cfg.get("position_offset_max_m", [0.0, 0.0, 0.0]),
            device=self.device,
            dtype=state_dtype,
        )
        attitude_max_deg = torch.as_tensor(
            cfg.get("attitude_max_deg", [0.0, 0.0, 0.0]),
            device=self.device,
            dtype=state_dtype,
        )
        if position_max.shape != (3,) or attitude_max_deg.shape != (3,):
            raise ValueError(
                "initial-state position_offset_max_m and attitude_max_deg "
                "must each contain three values"
            )
        if torch.any(position_max < 0.0) or torch.any(attitude_max_deg < 0.0):
            raise ValueError("initial-state perturbation maxima cannot be negative")

        factor_buffer = getattr(self, "episode_curriculum_factors", {}).get(
            "initial_state"
        )
        if factor_buffer is None:
            factors = torch.full(
                (count,),
                self._curriculum_factor("initial_state"),
                device=self.device,
                dtype=state_dtype,
            )
        else:
            factors = factor_buffer[envs_idx].clone()
        profiles = getattr(self, "episode_profile", None)
        if profiles is not None:
            selected_profiles = profiles[envs_idx]
            replay = (selected_profiles == self.PROFILE_EASY) | (
                selected_profiles == self.PROFILE_NOMINAL
            )
            factors[replay] = 0.0
            boundary = selected_profiles == self.PROFILE_BOUNDARY
        else:
            boundary = torch.zeros(count, device=self.device, dtype=torch.bool)

        fixed_position = cfg.get("fixed_position_offset_m")
        fixed_attitude = cfg.get("fixed_attitude_deg")
        if fixed_position is None:
            position_unit = 2.0 * torch.rand(
                (count, 3), device=self.device, dtype=state_dtype
            ) - 1.0
        else:
            position_unit = torch.as_tensor(
                fixed_position, device=self.device, dtype=state_dtype
            ).view(1, 3).repeat(count, 1) / torch.clamp(
                position_max.view(1, 3), min=1e-6
            )
        if fixed_attitude is None:
            attitude_unit = 2.0 * torch.rand(
                (count, 3), device=self.device, dtype=state_dtype
            ) - 1.0
        else:
            attitude_unit = torch.as_tensor(
                fixed_attitude, device=self.device, dtype=state_dtype
            ).view(1, 3).repeat(count, 1) / torch.clamp(
                attitude_max_deg.view(1, 3), min=1e-6
            )
        if torch.any(boundary):
            position_unit[boundary] = torch.where(
                position_unit[boundary] >= 0.0,
                torch.ones_like(position_unit[boundary]),
                -torch.ones_like(position_unit[boundary]),
            )
            attitude_unit[boundary] = torch.where(
                attitude_unit[boundary] >= 0.0,
                torch.ones_like(attitude_unit[boundary]),
                -torch.ones_like(attitude_unit[boundary]),
            )
        position_offset = position_unit * position_max * factors[:, None]
        euler = torch.deg2rad(
            attitude_unit * attitude_max_deg * factors[:, None]
        )
        half_roll, half_pitch, half_yaw = (0.5 * euler).unbind(dim=1)
        cr, sr = torch.cos(half_roll), torch.sin(half_roll)
        cp, sp = torch.cos(half_pitch), torch.sin(half_pitch)
        cy, sy = torch.cos(half_yaw), torch.sin(half_yaw)
        perturbation = torch.stack(
            (
                cr * cp * cy + sr * sp * sy,
                sr * cp * cy - cr * sp * sy,
                cr * sp * cy + sr * cp * sy,
                cr * cp * sy - sr * sp * cy,
            ),
            dim=1,
        )
        initial_quat = _quat_multiply_wxyz(
            self.base_init_quat.view(1, 4).repeat(count, 1), perturbation
        )
        initial_quat /= torch.clamp(
            torch.linalg.vector_norm(initial_quat, dim=1, keepdim=True), min=1e-6
        )
        return self.base_init_pos.view(1, 3) + position_offset, initial_quat

    def _generalization_factor(self, envs_idx, selected_profiles):
        """Return the expansion factor while retaining easy/nominal replay."""
        factors = getattr(self, "episode_curriculum_factors", {}).get(
            "generalization"
        )
        if factors is None:
            value = self._curriculum_factor("generalization")
            result = torch.full(
                (len(envs_idx),), value, device=self.device, dtype=gs.tc_float
            )
        else:
            result = factors[envs_idx].clone()
        replay = (selected_profiles == self.PROFILE_EASY) | (
            selected_profiles == self.PROFILE_NOMINAL
        )
        result[replay] = 0.0
        return result

    def _effective_domain_limits(self, key, nominal, envs_idx, selected_profiles):
        """Interpolate established ranges into the expanded generalization domain."""
        limits = self.domain_rand_cfg.get(key, [nominal, nominal])
        lower, upper = float(limits[0]), float(limits[1])
        if upper < lower:
            raise ValueError(f"domain_randomization.{key} must be ordered [min, max]")
        baseline = self.domain_rand_cfg.get("generalization_baseline_ranges", {}).get(
            key, [lower, upper]
        )
        base_lower, base_upper = float(baseline[0]), float(baseline[1])
        if base_upper < base_lower:
            raise ValueError(
                f"domain_randomization.generalization_baseline_ranges.{key} "
                "must be ordered [min, max]"
            )
        expansion = self._generalization_factor(envs_idx, selected_profiles)
        return (
            base_lower + expansion * (lower - base_lower),
            base_upper + expansion * (upper - base_upper),
        )

    def _sample_domain_parameter(self, key, nominal, envs_idx, factor_name):
        """Sample uniform/frontier boundaries, then apply per-episode difficulty."""
        count = len(envs_idx)
        profiles = getattr(self, "episode_profile", None)
        if profiles is None:
            selected_profiles = torch.zeros(
                (count,), device=self.device, dtype=torch.long
            )
            boundary_id = 3
            easy_id = 1
            nominal_id = 2
        else:
            selected_profiles = profiles[envs_idx]
            boundary_id = self.PROFILE_BOUNDARY
            easy_id = self.PROFILE_EASY
            nominal_id = self.PROFILE_NOMINAL
        lower, upper = self._effective_domain_limits(
            key, nominal, envs_idx, selected_profiles
        )
        sampled = lower + torch.rand(count, device=self.device) * (upper - lower)
        boundary = selected_profiles == boundary_id
        if torch.any(boundary):
            endpoint = torch.where(
                torch.rand(int(boundary.sum().item()), device=self.device) < 0.5,
                lower[boundary],
                upper[boundary],
            )
            sampled[boundary] = endpoint
        factor_buffers = getattr(self, "episode_curriculum_factors", {})
        if factor_name in factor_buffers:
            factors = factor_buffers[factor_name][envs_idx].clone()
        else:
            factors = torch.full(
                (count,), self._curriculum_factor("domain"), device=self.device
            )
        replay = (selected_profiles == easy_id) | (selected_profiles == nominal_id)
        factors[replay] = 0.0
        # Expanded limits are already interpolated by generalization. Applying
        # the same factor twice would make new domains advance quadratically.
        if factor_name == "generalization":
            return sampled
        return nominal + factors * (sampled - nominal)

    def _effective_motor_thrust(self, motor_thrust, envs_idx=None):
        """Apply the sampled frame lever arm to differential rotor thrust.

        Genesis shares one batched URDF topology, so motor locations cannot be
        changed independently per environment. Scaling only the differential
        component preserves collective force while reproducing the roll/pitch
        and yaw authority change caused by a different Quad-X wheelbase.
        """
        collective = torch.mean(motor_thrust, dim=1, keepdim=True)
        wheelbase = (
            self.wheelbase
            if envs_idx is None
            else self.wheelbase[envs_idx]
        )
        if wheelbase.shape[0] != motor_thrust.shape[0]:
            raise ValueError("motor-thrust batch and wheelbase batch must match")
        lever_scale = (wheelbase / self.nominal_wheelbase).unsqueeze(1)
        return torch.clamp(collective + lever_scale * (motor_thrust - collective), 0.0, 1.0)

    def _calculate_true_hover_thrust(self, envs_idx):
        actual_system_mass = (
            self.nominal_system_mass
            + self.vehicle_mass[envs_idx]
            - self.nominal_vehicle_mass
            + self.payload_mass[envs_idx]
            - self.nominal_payload_mass
        )
        hover = actual_system_mass / (
            self.nominal_system_mass * self.twr_max * self.motor_strength[envs_idx]
        )
        if torch.any(hover >= self.max_collective_thrust):
            raise ValueError("sampled mass/propulsion combination cannot hover")
        self.true_hover_thrust[envs_idx] = torch.clamp(
            hover, self.min_collective_thrust + 1e-4, self.max_collective_thrust - 1e-4
        )

    def _reset_hover_thrust_estimator(self, envs_idx):
        self._calculate_true_hover_thrust(envs_idx)
        if self.policy_hover_thrust is not None:
            error_range = self.hover_estimator_cfg.get("initial_error_range", [-0.02, 0.02])
            if len(error_range) != 2 or float(error_range[1]) < float(error_range[0]):
                raise ValueError("hover_thrust_estimator.initial_error_range must be ordered")
            error = gs_rand_float(
                float(error_range[0]), float(error_range[1]), (len(envs_idx),), self.device
            )
            self.policy_hover_thrust[envs_idx] = torch.clamp(
                self.true_hover_thrust[envs_idx] + error,
                float(self.hover_estimator_cfg.get("min", self.min_collective_thrust + 1e-4)),
                float(self.hover_estimator_cfg.get("max", self.max_collective_thrust - 1e-4)),
            )
        self.hover_vertical_acceleration[envs_idx] = 0.0

    def _schedule_inflight_mass_change(self, envs_idx, initial):
        if len(envs_idx) == 0:
            return
        cfg = self.inflight_mass_cfg
        disabled_step = self.max_episode_length + 1
        self.next_mass_change_step[envs_idx] = disabled_step
        if not bool(self.domain_rand_cfg.get("enabled", False)) or not bool(cfg.get("enabled", False)):
            return
        factor_buffers = getattr(self, "episode_curriculum_factors", {})
        episode_factor = factor_buffers.get("mass_change")
        factors = (
            episode_factor[envs_idx]
            if episode_factor is not None
            else torch.full(
                (len(envs_idx),),
                self._curriculum_factor("mass_change"),
                device=self.device,
            )
        )
        profile_buffer = getattr(self, "episode_profile", None)
        if profile_buffer is None:
            replay = torch.zeros(len(envs_idx), device=self.device, dtype=torch.bool)
        else:
            profiles = profile_buffer[envs_idx]
            replay = (profiles == self.PROFILE_EASY) | (
                profiles == self.PROFILE_NOMINAL
            )
        factors = factors.clone()
        factors[replay] = 0.0
        probability = float(cfg.get("episode_probability", 0.8)) * factors
        selected = (
            envs_idx[torch.rand(len(envs_idx), device=self.device) < probability]
            if initial
            else envs_idx[factors > 0.0]
        )
        if len(selected) == 0:
            return
        seconds_range = cfg.get(
            "first_event_time_range_s" if initial else "event_interval_range_s",
            [3.0, 8.0] if initial else [3.0, 6.0],
        )
        lower_step = max(int(math.ceil(float(seconds_range[0]) / self.dt)), 1)
        upper_step = max(int(math.floor(float(seconds_range[1]) / self.dt)), lower_step)
        delay = torch.randint(lower_step, upper_step + 1, (len(selected),), device=self.device)
        base = torch.zeros_like(delay) if initial else self.episode_length_buf[selected].long()
        scheduled = base + delay
        valid = scheduled <= self.max_episode_length
        self.next_mass_change_step[selected[valid]] = scheduled[valid]

    def _apply_inflight_mass_changes(self):
        cfg = self.inflight_mass_cfg
        if not bool(cfg.get("enabled", False)):
            return
        due = (self.episode_length_buf >= self.next_mass_change_step).nonzero(
            as_tuple=False
        ).flatten()
        if len(due) == 0:
            return
        limits = self.domain_rand_cfg.get(
            "payload_mass_range", [self.nominal_payload_mass, self.nominal_payload_mass]
        )
        step_range = cfg.get("step_range_kg", [0.015, 0.040])
        min_step, max_step = float(step_range[0]), float(step_range[1])
        if min_step <= 0.0 or max_step < min_step:
            raise ValueError("inflight_payload_mass_change.step_range_kg must be positive and ordered")
        magnitude = gs_rand_float(min_step, max_step, (len(due),), self.device)
        episode_factor = getattr(self, "episode_curriculum_factors", {}).get(
            "mass_change"
        )
        if episode_factor is not None:
            magnitude *= episode_factor[due]
        direction = torch.where(
            torch.rand(len(due), device=self.device) < 0.5,
            -torch.ones(len(due), device=self.device),
            torch.ones(len(due), device=self.device),
        )
        old_mass = self.payload_mass[due].clone()
        new_mass = torch.clamp(old_mass + direction * magnitude, float(limits[0]), float(limits[1]))
        blocked = torch.abs(new_mass - old_mass) < 0.5 * magnitude
        new_mass[blocked] = torch.clamp(
            old_mass[blocked] - direction[blocked] * magnitude[blocked],
            float(limits[0]),
            float(limits[1]),
        )
        self.payload_mass[due] = new_mass
        mass_shift = torch.stack(
            (
                self.vehicle_mass[due] - self.nominal_vehicle_mass,
                new_mass - self.nominal_payload_mass,
            ),
            dim=1,
        )
        self.drone.set_mass_shift(
            mass_shift,
            links_idx_local=[self.base_link.idx_local, self.payload_link.idx_local],
            envs_idx=due,
        )
        self._calculate_true_hover_thrust(due)
        increased = new_mass > old_mass
        self.episode_mass_change_count[due] += 1
        count_dtype = self.episode_mass_change_count.dtype
        self.episode_mass_increase_count[due] += increased.to(dtype=count_dtype)
        self.episode_mass_decrease_count[due] += (~increased).to(dtype=count_dtype)
        configured_max_events = max(int(cfg.get("max_events_per_episode", 2)), 1)
        if episode_factor is None:
            effective_max_events = torch.full_like(
                self.episode_mass_change_count[due], configured_max_events
            )
        else:
            effective_max_events = torch.clamp(
                torch.ceil(episode_factor[due] * configured_max_events).long(),
                min=1,
                max=configured_max_events,
            )
        continuing = due[
            self.episode_mass_change_count[due] < effective_max_events
        ]
        self.next_mass_change_step[due] = self.max_episode_length + 1
        self._schedule_inflight_mass_change(continuing, initial=False)

    def _update_hover_thrust_estimator(self, previous_vertical_velocity):
        if self.policy_hover_thrust is None or not bool(
            self.hover_estimator_cfg.get("enabled", True)
        ):
            return
        raw_acceleration = (self.base_lin_vel[:, 2] - previous_vertical_velocity) / self.dt
        accel_tau = max(float(self.hover_estimator_cfg.get("accel_time_constant", 0.25)), 1e-4)
        accel_alpha = 1.0 - math.exp(-self.dt / accel_tau)
        self.hover_vertical_acceleration += accel_alpha * (
            raw_acceleration - self.hover_vertical_acceleration
        )
        noise_std = float(self.hover_estimator_cfg.get("accel_noise_std", 0.15))
        measured_acceleration = self.hover_vertical_acceleration + noise_std * torch.randn_like(
            self.hover_vertical_acceleration
        )
        tilt_cosine = quat_to_R(self.base_quat)[:, 2, 2]
        valid = (
            (torch.abs(self.base_lin_vel[:, 2]) <= float(self.hover_estimator_cfg.get("max_vertical_speed", 3.0)))
            & (torch.abs(measured_acceleration) <= float(self.hover_estimator_cfg.get("max_vertical_acceleration", 8.0)))
            & (self.collective_thrust >= float(self.hover_estimator_cfg.get("min_update_thrust", 0.12)))
            & (self.collective_thrust <= float(self.hover_estimator_cfg.get("max_update_thrust", 0.75)))
        )
        self.policy_hover_thrust[:] = update_hover_thrust_torch(
            self.policy_hover_thrust,
            self.collective_thrust,
            tilt_cosine,
            measured_acceleration,
            self.dt,
            time_constant=float(self.hover_estimator_cfg.get("time_constant", 1.0)),
            max_rate=float(self.hover_estimator_cfg.get("max_rate", 0.10)),
            innovation_limit=float(self.hover_estimator_cfg.get("innovation_limit", 0.15)),
            minimum=float(self.hover_estimator_cfg.get("min", self.min_collective_thrust + 1e-4)),
            maximum=float(self.hover_estimator_cfg.get("max", self.max_collective_thrust - 1e-4)),
            valid=valid,
        )
        self.hover_estimator_abs_error_sum += torch.abs(
            self.policy_hover_thrust - self.true_hover_thrust
        )
        self.hover_estimator_sample_count += 1.0

    def _randomize_physics(self, envs_idx):
        count = len(envs_idx)
        randomize_vehicle_inertia = bool(
            getattr(self, "randomize_vehicle_inertia", False)
        )
        if not hasattr(self, "vehicle_inertia_scale"):
            self.vehicle_inertia_scale = torch.ones(
                (self.num_envs,), device=self.device
            )
        enabled = bool(self.domain_rand_cfg.get("enabled", False))
        if enabled:
            vehicle_mass = self._sample_domain_parameter(
                "vehicle_mass_range",
                self.nominal_vehicle_mass,
                envs_idx,
                "vehicle_mass",
            )
            payload_mass = self._sample_domain_parameter(
                "payload_mass_range",
                self.nominal_payload_mass,
                envs_idx,
                "payload_mass",
            )
            cable_length = self._sample_domain_parameter(
                "cable_length_range",
                self.nominal_cable_length,
                envs_idx,
                "cable_length",
            )
            motor_strength = self._sample_domain_parameter(
                "motor_strength_range", 1.0, envs_idx, "motor_strength"
            )
            motor_time_constant = self._sample_domain_parameter(
                "motor_time_constant_range", 0.0, envs_idx, "motor_strength"
            )
            wheelbase = self._sample_domain_parameter(
                "wheelbase_range_m",
                self.nominal_wheelbase,
                envs_idx,
                "generalization",
            )
            motor_kv = self._sample_domain_parameter(
                "motor_kv_range",
                self.nominal_motor_kv,
                envs_idx,
                "generalization",
            )
            # KV primarily changes motor electrical response. Static thrust is
            # intentionally controlled by motor_strength because KV alone is
            # insufficient without a propeller, battery voltage and ESC model.
            motor_time_constant *= torch.sqrt(
                self.nominal_motor_kv / torch.clamp(motor_kv, min=1e-6)
            )
            if randomize_vehicle_inertia:
                vehicle_inertia_scale = self._sample_domain_parameter(
                    "vehicle_inertia_scale_range", 1.0, envs_idx, "inertia"
                )
            else:
                vehicle_inertia_scale = torch.ones((count,), device=self.device)
            profile_slice = self.episode_profile[envs_idx]
            imbalance_lower, imbalance_upper = self._effective_domain_limits(
                "per_motor_strength_range", 1.0, envs_idx, profile_slice
            )
            if torch.any(imbalance_upper < imbalance_lower) or torch.any(
                imbalance_lower <= 0.0
            ):
                raise ValueError(
                    "domain_randomization.per_motor_strength_range must be positive and ordered"
                )
            fixed_imbalance = self.domain_rand_cfg.get("fixed_motor_imbalance")
            if fixed_imbalance is not None:
                if len(fixed_imbalance) != self.drone.n_propellers:
                    raise ValueError(
                        "domain_randomization.fixed_motor_imbalance must have "
                        "one positive value per propeller"
                    )
                sampled_imbalance = torch.as_tensor(
                    fixed_imbalance, device=self.device, dtype=gs.tc_float
                ).view(1, -1).repeat(count, 1)
                if torch.any(sampled_imbalance <= 0.0):
                    raise ValueError("fixed motor imbalance values must be positive")
            else:
                sampled_imbalance = imbalance_lower[:, None] + torch.rand(
                    (count, self.drone.n_propellers), device=self.device
                ) * (
                    imbalance_upper - imbalance_lower
                )[:, None]
            boundary_profile = (
                self.episode_profile[envs_idx] == self.PROFILE_BOUNDARY
            )
            if fixed_imbalance is None and torch.any(boundary_profile):
                boundary_count = int(boundary_profile.sum().item())
                endpoint_choice = torch.rand(
                    (boundary_count, self.drone.n_propellers), device=self.device
                ) < 0.5
                sampled_imbalance[boundary_profile] = torch.where(
                    endpoint_choice,
                    imbalance_lower[boundary_profile, None].expand_as(endpoint_choice),
                    imbalance_upper[boundary_profile, None].expand_as(endpoint_choice),
                )
            sampled_imbalance /= torch.clamp(
                torch.mean(sampled_imbalance, dim=1, keepdim=True), min=1e-6
            )
            motor_factor = self.episode_curriculum_factors["motor_strength"][
                envs_idx
            ].clone()
            replay = (self.episode_profile[envs_idx] == self.PROFILE_EASY) | (
                self.episode_profile[envs_idx] == self.PROFILE_NOMINAL
            )
            motor_factor[replay] = 0.0
            motor_imbalance = 1.0 + motor_factor[:, None] * (
                sampled_imbalance - 1.0
            )
        else:
            vehicle_mass = torch.full((count,), self.nominal_vehicle_mass, device=self.device)
            payload_mass = torch.full((count,), self.nominal_payload_mass, device=self.device)
            cable_length = torch.full((count,), self.nominal_cable_length, device=self.device)
            wheelbase = torch.full((count,), self.nominal_wheelbase, device=self.device)
            motor_kv = torch.full((count,), self.nominal_motor_kv, device=self.device)
            motor_strength = torch.ones((count,), device=self.device)
            motor_time_constant = torch.zeros((count,), device=self.device)
            vehicle_inertia_scale = torch.ones((count,), device=self.device)
            motor_imbalance = torch.ones(
                (count, self.drone.n_propellers), device=self.device
            )

        if (
            torch.any(vehicle_mass <= 0)
            or torch.any(payload_mass <= 0)
            or torch.any(cable_length <= 0)
            or torch.any(motor_strength <= 0)
            or torch.any(vehicle_inertia_scale <= 0)
            or torch.any(wheelbase <= 0)
            or torch.any(motor_kv <= 0)
        ):
            raise ValueError("sampled mass, geometry and propulsion values must remain positive")

        # Pair high-mass aircraft with sufficient propulsion to retain a
        # controllable hover reserve; otherwise the requested wide domain
        # contains samples no controller could fly.
        actual_system_mass = (
            self.nominal_system_mass
            + vehicle_mass
            - self.nominal_vehicle_mass
            + payload_mass
            - self.nominal_payload_mass
        )
        max_hover = float(self.domain_rand_cfg.get("maximum_hover_thrust", 0.70))
        if not (0.0 < max_hover < self.max_collective_thrust):
            raise ValueError("domain_randomization.maximum_hover_thrust must lie in (0, 1)")
        required_strength = actual_system_mass / (
            self.nominal_system_mass * self.twr_max * max_hover
        )
        strength_limits = self.domain_rand_cfg.get("motor_strength_range", [1.0, 1.0])
        if torch.any(required_strength > float(strength_limits[1]) + 1e-6):
            raise ValueError(
                "domain_randomization motor_strength_range cannot provide the "
                "configured hover reserve for the mass range"
            )
        motor_strength = torch.maximum(motor_strength, required_strength)

        self.vehicle_mass[envs_idx] = vehicle_mass
        self.vehicle_inertia_scale[envs_idx] = vehicle_inertia_scale
        self.payload_mass[envs_idx] = payload_mass
        self.cable_length[envs_idx] = cable_length
        self.wheelbase[envs_idx] = wheelbase
        self.motor_kv[envs_idx] = motor_kv
        self.motor_strength[envs_idx] = motor_strength
        self.motor_time_constant[envs_idx] = motor_time_constant
        self.motor_imbalance[envs_idx] = motor_imbalance
        self._calculate_true_hover_thrust(envs_idx)
        # Genesis stores mass_shift per environment. These are absolute shifts
        # from URDF inertial masses, so repeated resets do not accumulate error.
        mass_shift = torch.stack(
            (
                vehicle_mass - self.nominal_vehicle_mass,
                payload_mass - self.nominal_payload_mass,
            ),
            dim=1,
        )
        self.drone.set_mass_shift(
            mass_shift,
            links_idx_local=[self.base_link.idx_local, self.payload_link.idx_local],
            envs_idx=envs_idx,
        )

        # Batched Genesis entities have one shared joint topology, so their
        # joint origins cannot differ per environment. Shifting the suspended
        # point-mass COM along the terminal cable axis changes the actual
        # gravitational/inertial lever arm per environment while preserving a
        # single batched topology. All payload state below is measured at this
        # physical COM, not at the unchanged visual-link origin.
        self.payload_com_offset_local[envs_idx] = 0.0
        self.payload_com_offset_local[envs_idx, 2] = -(cable_length - self.nominal_cable_length)
        self.drone.set_COM_shift(
            self.payload_com_offset_local[envs_idx, None, :],
            links_idx_local=[self.payload_link.idx_local],
            envs_idx=envs_idx,
        )
        if randomize_vehicle_inertia:
            inertia = (
                self.nominal_vehicle_inertia.view(1, 3, 3)
                * vehicle_inertia_scale.view(-1, 1, 1)
            ).contiguous()
            _set_batched_link_inertia(
                self.drone._solver.links_info,
                inertia,
                int(self.base_link.idx),
                envs_idx,
            )
        # Keep the payload's reset altitude fixed while raising the vehicle
        # reference for longer cables. This supports 1.5 m cables without
        # spawning the payload below the workspace/ground plane.
        self.payload_init_pos[envs_idx] = self.base_init_pos
        self.payload_init_pos[envs_idx, 2] -= self.nominal_cable_length

        if self.simulate_action_latency and enabled:
            profiles = self.episode_profile[envs_idx]
            latency_lower, latency_upper = self._effective_domain_limits(
                "action_latency_steps_range", 0.0, envs_idx, profiles
            )
            latency_min = torch.round(latency_lower).long().clamp_min(0)
            latency_max = torch.round(latency_upper).long()
            if torch.any(latency_max < latency_min) or torch.any(
                latency_max > self.max_action_latency
            ):
                raise ValueError("invalid domain_randomization.action_latency_steps_range")
            factor_buffers = getattr(self, "episode_curriculum_factors", {})
            if "latency" in factor_buffers:
                latency_factor = factor_buffers["latency"][envs_idx]
            else:
                latency_factor = torch.full(
                    (count,), self._curriculum_factor("domain"), device=self.device
                )
            profile_buffer = getattr(self, "episode_profile", None)
            if profile_buffer is None:
                profiles = torch.zeros((count,), device=self.device, dtype=torch.long)
                replay = torch.zeros((count,), device=self.device, dtype=torch.bool)
                boundary = torch.zeros((count,), device=self.device, dtype=torch.bool)
            else:
                profiles = profile_buffer[envs_idx]
                replay = (profiles == self.PROFILE_EASY) | (
                    profiles == self.PROFILE_NOMINAL
                )
                boundary = profiles == self.PROFILE_BOUNDARY
            latency_factor = latency_factor.clone()
            latency_factor[replay] = 0.0
            effective_latency_max = latency_min + torch.round(
                (latency_max - latency_min) * latency_factor
            ).long()
            sampled_latency = torch.zeros((count,), device=self.device, dtype=torch.long)
            sampled_latency = latency_min + torch.floor(
                torch.rand(count, device=self.device)
                * (effective_latency_max - latency_min + 1).float()
            ).long()
            sampled_latency[boundary] = effective_latency_max[boundary]
            self.action_latency_steps[envs_idx] = sampled_latency
        else:
            self.action_latency_steps[envs_idx] = 0

    def _record_episode_statistics(self, envs_idx):
        """Log completed episodes before sampling their replacements."""
        completed = envs_idx[self.episode_tracking_sample_count[envs_idx] > 0]
        if len(completed) == 0:
            return
        episode = {"episode_count": float(len(completed))}
        for key in self.episode_sums:
            episode["rew_" + key] = (
                torch.mean(self.episode_sums[key][completed]).item()
                / self.env_cfg["episode_length_s"]
            )

        episode["domain_vehicle_mass"] = torch.mean(
            self.vehicle_mass[completed]
        ).item()
        episode["domain_vehicle_inertia_scale"] = torch.mean(
            self.vehicle_inertia_scale[completed]
        ).item()
        episode["domain_payload_mass"] = torch.mean(
            self.payload_mass[completed]
        ).item()
        episode["domain_cable_length"] = torch.mean(
            self.cable_length[completed]
        ).item()
        episode["domain_wheelbase_m"] = torch.mean(
            self.wheelbase[completed]
        ).item()
        episode["domain_motor_kv"] = torch.mean(self.motor_kv[completed]).item()
        episode["domain_motor_strength"] = torch.mean(
            self.motor_strength[completed]
        ).item()
        episode["domain_motor_time_constant_ms"] = 1000.0 * torch.mean(
            self.motor_time_constant[completed]
        ).item()
        episode["domain_motor_imbalance_abs"] = torch.mean(
            torch.abs(self.motor_imbalance[completed] - 1.0)
        ).item()
        episode["domain_hover_thrust"] = (
            torch.mean(self.policy_hover_thrust[completed]).item()
            if self.policy_hover_thrust is not None
            else self.hover_collective_thrust
        )
        episode["domain_true_hover_thrust"] = torch.mean(
            self.true_hover_thrust[completed]
        ).item()
        estimator_mae = self.hover_estimator_abs_error_sum[completed] / torch.clamp(
            self.hover_estimator_sample_count[completed], min=1.0
        )
        episode["hover_estimator_mae"] = torch.mean(estimator_mae).item()
        episode["inflight_mass_changes"] = torch.mean(
            self.episode_mass_change_count[completed].float()
        ).item()
        episode["inflight_mass_increases"] = torch.mean(
            self.episode_mass_increase_count[completed].float()
        ).item()
        episode["inflight_mass_decreases"] = torch.mean(
            self.episode_mass_decrease_count[completed].float()
        ).item()

        factor_means = {
            name: torch.mean(values[completed]).item()
            for name, values in self.episode_curriculum_factors.items()
        }
        episode["command_curriculum_factor"] = factor_means.get("command", 1.0)
        domain_names = (
            "vehicle_mass",
            "payload_mass",
            "motor_strength",
            "cable_length",
            "latency",
            "inertia",
            "generalization",
        )
        episode["domain_curriculum_factor"] = sum(
            factor_means.get(name, 1.0) for name in domain_names
        ) / len(domain_names)
        episode["mass_change_curriculum_factor"] = factor_means.get(
            "mass_change", 1.0
        )
        episode["curriculum_factor"] = min(factor_means.values()) if factor_means else 1.0
        for name, value in factor_means.items():
            episode[f"curriculum_{name}_factor"] = value

        samples = torch.clamp(
            self.episode_tracking_sample_count[completed], min=1.0
        )
        per_episode_rmse = torch.sqrt(
            self.episode_tracking_error_sq_sum[completed] / samples
        )
        per_episode_speed = self.episode_payload_speed_sum[completed] / samples
        per_episode_tilt = self.episode_desired_tilt_sum[completed] / samples
        per_episode_cable = self.episode_cable_angle_sum[completed] / samples
        per_episode_yaw_error = self.episode_yaw_error_sum[completed] / samples
        episode["max_desired_tilt_deg"] = math.degrees(
            torch.mean(self.episode_max_desired_tilt[completed]).item()
        )
        episode["settled_waypoints"] = torch.mean(
            self.episode_waypoints[completed]
        ).item()
        episode["tracking_position_rmse_m"] = torch.mean(per_episode_rmse).item()
        episode["mean_payload_speed_mps"] = torch.mean(per_episode_speed).item()
        episode["mean_desired_tilt_deg"] = math.degrees(
            torch.mean(per_episode_tilt).item()
        )
        episode["mean_cable_angle_deg"] = math.degrees(
            torch.mean(per_episode_cable).item()
        )
        episode["mean_yaw_error_deg"] = math.degrees(
            torch.mean(per_episode_yaw_error).item()
        )
        episode["max_height_error_m"] = torch.mean(
            self.episode_max_height_error[completed]
        ).item()
        episode["settle_condition_fraction"] = torch.mean(
            self.episode_settle_condition_sum[completed] / samples
        ).item()

        termination_tensors = {
            "tilt": self.termination_tilt,
            "position": self.termination_position,
            "ground": self.termination_ground,
            "swing_count": self.termination_swing_count,
            "cable_angle": self.termination_cable_angle,
        }
        for name, values in termination_tensors.items():
            episode[f"termination_{name}"] = torch.mean(
                values[completed].float()
            ).item()
        termination = (
            self.termination_tilt[completed]
            | self.termination_position[completed]
            | self.termination_ground[completed]
            | self.termination_swing_count[completed]
            | self.termination_cable_angle[completed]
        )
        episode["termination_rate"] = torch.mean(termination.float()).item()

        profiles = self.episode_profile[completed]
        challenge = (profiles == self.PROFILE_FRONTIER) | (
            profiles == self.PROFILE_BOUNDARY
        )
        challenge_count = int(challenge.sum().item())
        episode["frontier_episode_count"] = float(challenge_count)
        if challenge_count:
            episode["frontier_tracking_position_rmse_m"] = torch.mean(
                per_episode_rmse[challenge]
            ).item()
            episode["frontier_settled_waypoints"] = torch.mean(
                self.episode_waypoints[completed][challenge]
            ).item()
            episode["frontier_termination_rate"] = torch.mean(
                termination[challenge].float()
            ).item()
            episode["frontier_mean_yaw_error_deg"] = math.degrees(
                torch.mean(per_episode_yaw_error[challenge]).item()
            )
        else:
            episode["frontier_tracking_position_rmse_m"] = 0.0
            episode["frontier_settled_waypoints"] = 0.0
            episode["frontier_termination_rate"] = 0.0
            episode["frontier_mean_yaw_error_deg"] = 0.0
        for profile_id, name in (
            (self.PROFILE_EASY, "easy"),
            (self.PROFILE_NOMINAL, "nominal"),
            (self.PROFILE_FRONTIER, "frontier"),
            (self.PROFILE_BOUNDARY, "boundary"),
        ):
            episode[f"profile_{name}_fraction"] = torch.mean(
                (profiles == profile_id).float()
            ).item()
        self.extras["episode"] = episode

    def _clear_episode_statistics(self, envs_idx):
        for values in self.episode_sums.values():
            values[envs_idx] = 0.0
        self.episode_max_desired_tilt[envs_idx] = 0.0
        self.episode_waypoints[envs_idx] = 0.0
        self.episode_tracking_error_sq_sum[envs_idx] = 0.0
        self.episode_payload_speed_sum[envs_idx] = 0.0
        self.episode_tracking_sample_count[envs_idx] = 0.0
        self.episode_desired_tilt_sum[envs_idx] = 0.0
        self.episode_cable_angle_sum[envs_idx] = 0.0
        self.episode_yaw_error_sum[envs_idx] = 0.0
        self.episode_max_height_error[envs_idx] = 0.0
        self.episode_settle_condition_sum[envs_idx] = 0.0
        self.reached_target_mask[envs_idx] = 0.0
        self.settle_counter[envs_idx] = 0
        self.hover_estimator_abs_error_sum[envs_idx] = 0.0
        self.hover_estimator_sample_count[envs_idx] = 0.0
        self.episode_mass_change_count[envs_idx] = 0
        self.episode_mass_increase_count[envs_idx] = 0
        self.episode_mass_decrease_count[envs_idx] = 0

    def reset_idx(self, envs_idx):
        if len(envs_idx) == 0:
            return

        self._record_episode_statistics(envs_idx)
        self._clear_episode_statistics(envs_idx)
        self._assign_episode_profiles(envs_idx)
        self._randomize_physics(envs_idx)
        self._reset_hover_thrust_estimator(envs_idx)

        # reset cable and payload
        self.payload_pos[envs_idx] = self.payload_init_pos[envs_idx]
        self.last_payload_pos[envs_idx] = self.payload_init_pos[envs_idx]
        self.rel_pos_payload = self.commands - self.payload_pos
        self.last_rel_pos_payload = self.commands - self.last_payload_pos
        self.next_rel_pos_payload = self.next_commands - self.payload_pos
        self.payload_lin_vel[envs_idx] = 0

        cable_joint_dofs = []
        for i in range(1, int((len(self.default_dofs_pos[0])+1)/2)):
            sphere_joint_name = f"segment_{i}_sphere_to_cylinder"
            cylinder_joint_name = f"segment_{i-1}_cylinder_to_segment_{i}_sphere" if i > 1 else "center_of_mass_link_to_segment_1_sphere"

            cylinder_joint = self.drone.get_joint(name=cylinder_joint_name)
            cable_joint_dofs.append(cylinder_joint.dofs_idx_local)
            sphere_joint = self.drone.get_joint(name=sphere_joint_name)
            cable_joint_dofs.append(sphere_joint.dofs_idx_local)

        end_joint = self.drone.get_joint(name="joint_end_sphere")
        cable_joint_dofs.append(end_joint.dofs_idx_local)

        cable_joint_dofs_flat = []
        for dof_idx in cable_joint_dofs:
            if isinstance(dof_idx, (list, tuple)):
                cable_joint_dofs_flat.extend(dof_idx)
            else:
                cable_joint_dofs_flat.append(dof_idx)

        cable_dofs_positions = torch.zeros((len(envs_idx), len(cable_joint_dofs_flat)), device=self.device, dtype=gs.tc_float)

        self.drone.set_dofs_position(
            position=cable_dofs_positions,
            dofs_idx_local=cable_joint_dofs_flat,
            zero_velocity=True,
            envs_idx=envs_idx)

        # reset base
        initial_base_pos, initial_base_quat = self._sample_initial_pose(envs_idx)
        initial_base_pos[:, 2] += (
            self.cable_length[envs_idx] - self.nominal_cable_length
        )
        self.base_pos[envs_idx] = initial_base_pos
        self.last_base_pos[envs_idx] = initial_base_pos
        self.rel_pos = self.commands - self.base_pos
        self.last_rel_pos = self.commands - self.last_base_pos
        self.base_quat[envs_idx] = initial_base_quat
        self.base_euler[envs_idx] = quat_to_xyz(
            transform_quat_by_quat(
                torch.ones_like(initial_base_quat) * self.inv_base_init_quat,
                initial_base_quat,
            )
        )
        self.drone.set_pos(self.base_pos[envs_idx], zero_velocity=True, envs_idx=envs_idx)
        self.drone.set_quat(self.base_quat[envs_idx], zero_velocity=True, envs_idx=envs_idx)
        self.base_lin_vel[envs_idx] = 0
        self.base_ang_vel[envs_idx] = 0
        self.last_body_rates[envs_idx] = 0
        self.drone.zero_all_dofs_velocity(envs_idx)

        # reset buffers
        self.actions[envs_idx] = self.neutral_action
        self.action_history[envs_idx] = self.neutral_action
        neutral_thrust, neutral_quat, _ = decode_policy_action(
            self.neutral_action.unsqueeze(0).repeat(len(envs_idx), 1),
            thrust_min=self.min_collective_thrust,
            thrust_max=self.max_collective_thrust,
            hover_thrust=(
                self.policy_hover_thrust[envs_idx]
                if self.policy_hover_thrust is not None
                else None
            ),
            quaternion_identity_bias=self.quaternion_identity_bias,
            fallback_quat=self.base_init_quat.unsqueeze(0).repeat(len(envs_idx), 1),
            max_tilt_rad=self.max_desired_tilt,
        )
        self.collective_thrust[envs_idx] = neutral_thrust
        self.motor_thrust[envs_idx] = neutral_thrust[:, None]
        self.commanded_motor_thrust[envs_idx] = neutral_thrust[:, None]
        effective_motor_thrust = self._effective_motor_thrust(
            self.motor_thrust[envs_idx], envs_idx
        )
        self.motor_rpm[envs_idx] = self.max_propeller_rpm * torch.sqrt(
            torch.clamp(
                effective_motor_thrust
                * self.motor_strength[envs_idx, None]
                * self.motor_imbalance[envs_idx],
                min=0.0,
            )
        )
        self.desired_quat[envs_idx] = neutral_quat
        self.last_collective_thrust[envs_idx] = neutral_thrust
        self.last_desired_quat[envs_idx] = neutral_quat
        self.desired_tilt[envs_idx] = 0.0
        self.last_setpoint[envs_idx] = torch.cat((neutral_thrust[:, None], neutral_quat), dim=1)
        self.attitude_controller.reset(envs_idx)
        self.episode_length_buf[envs_idx] = 0
        self.reset_buf[envs_idx] = True

        # reset safety states
        self.cable_angle[envs_idx] = 0.0
        self.last_cable_angle[envs_idx] = 0.0
        self.cable_angle_vel[envs_idx] = 0.0
        self.cable_body_angle[envs_idx] = 0.0
        self.safety_violation_count[envs_idx] = 0

        # set_pos/set_quat moves the complete articulation. Synchronize the
        # measurable payload/cable state before the first policy observation,
        # including the swing induced by a tilted recovery pose.
        payload_link_pos = self.payload_link.get_pos()[envs_idx]
        payload_link_quat = self.payload_link.get_quat()[envs_idx]
        payload_offset_world = quat_rotate(
            payload_link_quat, self.payload_com_offset_local[envs_idx]
        )
        self.payload_pos[envs_idx] = payload_link_pos + payload_offset_world
        self.last_payload_pos[envs_idx] = self.payload_pos[envs_idx]
        cable_vector = self.payload_pos[envs_idx] - self.base_pos[envs_idx]
        self.cable_vector[envs_idx] = cable_vector
        self.cable_angle[envs_idx, 0] = torch.atan2(
            cable_vector[:, 0], -cable_vector[:, 2]
        )
        self.cable_angle[envs_idx, 1] = torch.atan2(
            cable_vector[:, 1], -cable_vector[:, 2]
        )
        cable_direction = cable_vector / torch.clamp(
            torch.linalg.vector_norm(cable_vector, dim=1, keepdim=True), min=1e-6
        )
        body_down = -quat_to_R(self.base_quat[envs_idx])[:, :, 2]
        self.cable_body_angle[envs_idx] = torch.acos(
            torch.clamp(torch.sum(cable_direction * body_down, dim=1), -1.0, 1.0)
        )

        self._schedule_inflight_mass_change(envs_idx, initial=True)

        # Generate a fresh current target and the environment's internal next
        # target. Schema v4 deliberately does not expose the latter to Actor.
        self.commands[envs_idx] = self.payload_init_pos[envs_idx]
        self.next_commands[envs_idx] = self.payload_init_pos[envs_idx]
        self.command_yaw[envs_idx] = 0.0
        self.next_command_yaw[envs_idx] = 0.0
        self._resample_commands(envs_idx)
        self._resample_commands(envs_idx)
        self.rel_pos = self.commands - self.base_pos
        self.last_rel_pos = self.commands - self.last_base_pos
        self.rel_pos_payload = self.commands - self.payload_pos
        self.last_rel_pos_payload = self.commands - self.last_payload_pos
        self.next_rel_pos_payload = self.next_commands - self.payload_pos

    def reset(self):
        self.reset_buf[:] = True
        self.reset_idx(torch.arange(self.num_envs, device=self.device))
        self._compute_observations()
        return self.obs_buf, self.privileged_obs_buf

    # ------------ reward functions ----------------
    def _reward_target(self):
        """Dense position reward; settling quality is scored separately."""
        position_error_sq = torch.sum(torch.square(self.rel_pos_payload), dim=1)
        position_error = torch.sqrt(position_error_sq + 1e-8)
        return torch.exp(
            -self.reward_cfg.get("target_pos_lambda", 2.0) * position_error
        )

    def _reward_settle(self):
        """Reward physically scaled braking and swing damping near a waypoint."""
        position_error_sq = torch.sum(torch.square(self.rel_pos_payload), dim=1)
        settle_radius = max(float(self.reward_cfg.get("settle_radius", 0.5)), 1e-4)
        near_target = torch.exp(-position_error_sq / (settle_radius * settle_radius))
        velocity_scale = max(
            float(self.reward_cfg.get("settling_velocity_scale", 0.30)), 1e-4
        )
        angle_scale = max(
            math.radians(float(self.reward_cfg.get("settling_angle_scale_deg", 10.0))),
            1e-4,
        )
        rate_scale = max(
            float(self.reward_cfg.get("settling_rate_scale", 0.40)), 1e-4
        )
        normalized_error = (
            torch.sum(torch.square(self.payload_lin_vel), dim=1) / velocity_scale**2
            + torch.sum(torch.square(self.cable_angle), dim=1) / angle_scale**2
            + torch.sum(torch.square(self.cable_angle_vel), dim=1) / rate_scale**2
        )
        quality = torch.exp(-normalized_error / 3.0)
        hold_progress = torch.clamp(
            self.settle_counter.float() / float(self.settle_hold_steps), 0.0, 1.0
        )
        return near_target * (quality + 0.5 * hold_progress)

    def _reward_braking(self):
        """Penalize fly-through speed only where the vehicle should be braking."""
        distance = torch.linalg.vector_norm(self.rel_pos_payload, dim=1)
        radius = max(float(self.reward_cfg.get("braking_radius", 0.75)), 1e-4)
        near_target = torch.exp(-torch.square(distance / radius))
        settle_speed = float(
            self.env_cfg.get("at_target_payload_speed_threshold", 0.15)
        )
        permitted_speed = torch.maximum(
            torch.full_like(distance, settle_speed),
            float(self.reward_cfg.get("target_velocity_gain", 0.9)) * distance,
        )
        speed = torch.linalg.vector_norm(self.payload_lin_vel, dim=1)
        scale = max(float(self.reward_cfg.get("braking_speed_scale", 0.35)), 1e-4)
        return near_target * torch.square(torch.relu(speed - permitted_speed) / scale)

    def _reward_progress(self):
        """Reward closing distance to the payload waypoint at any range."""
        previous_distance = torch.linalg.vector_norm(self.last_rel_pos_payload, dim=1)
        current_distance = torch.linalg.vector_norm(self.rel_pos_payload, dim=1)
        progress_velocity = (previous_distance - current_distance) / self.dt
        limit = float(self.reward_cfg.get("progress_velocity_clip", 2.0))
        return torch.clamp(progress_velocity, -limit, limit)

    def _reward_velocity_tracking(self):
        """Reward a bounded velocity field that points toward the waypoint.

        Unlike scalar distance progress, this exposes the desired direction on
        every axis and naturally requests zero velocity at the target.
        """
        desired_velocity = (
            float(self.reward_cfg.get("target_velocity_gain", 1.0))
            * self.rel_pos_payload
        )
        max_speed = float(self.reward_cfg.get("target_velocity_max", 1.0))
        desired_speed = torch.linalg.vector_norm(desired_velocity, dim=1, keepdim=True)
        desired_velocity = desired_velocity * torch.clamp(
            max_speed / torch.clamp(desired_speed, min=1e-6), max=1.0
        )
        velocity_error_sq = torch.sum(
            torch.square(self.payload_lin_vel - desired_velocity), dim=1
        )
        far_lambda = float(self.reward_cfg.get("velocity_tracking_lambda", 1.0))
        near_lambda = float(
            self.reward_cfg.get("near_velocity_tracking_lambda", far_lambda)
        )
        settle_radius = max(float(self.reward_cfg.get("settle_radius", 0.5)), 1e-4)
        near_target = torch.exp(
            -torch.sum(torch.square(self.rel_pos_payload), dim=1)
            / (settle_radius * settle_radius)
        )
        tracking_lambda = far_lambda + (near_lambda - far_lambda) * near_target
        return torch.exp(-tracking_lambda * velocity_error_sq)

    def _reward_waypoint(self):
        """Sparse bonus only when position, speed, swing and swing-rate all settle."""
        return self.reached_target_mask

    def _reward_swing(self):
        """Penalize cable displacement and angular velocity throughout flight."""
        return (
            torch.sum(torch.square(self.cable_angle), dim=1)
            + self.reward_cfg.get("global_swing_rate_weight", 0.1)
            * torch.sum(torch.square(self.cable_angle_vel), dim=1)
        )

    def _reward_smooth(self):
        thrust_delta = torch.square(self.collective_thrust - self.last_collective_thrust)
        # q and -q describe the same attitude. Squared inner product gives a
        # smooth, sign-invariant chordal proxy for quaternion geodesic distance.
        quat_dot = torch.sum(self.desired_quat * self.last_desired_quat, dim=1).abs()
        quat_delta = 1.0 - torch.clamp(quat_dot, 0.0, 1.0).square()
        return thrust_delta + self.reward_cfg.get("smooth_quaternion_weight", 1.0) * quat_delta

    def _reward_desired_tilt(self):
        """Continuously penalize the absolute commanded attitude tilt."""
        reference = math.radians(
            self.reward_cfg.get("desired_tilt_reference_deg", 20.0)
        )
        return torch.square(self.desired_tilt / max(reference, 1e-6))

    def _reward_unsafe_desired_tilt(self):
        """Strongly penalize commands near the hard tilt-cone boundary."""
        safe_tilt = math.radians(
            self.reward_cfg.get("safe_desired_tilt_deg", 25.0)
        )
        normalization = math.radians(
            self.reward_cfg.get("unsafe_tilt_normalization_deg", 10.0)
        )
        excess = torch.relu(self.desired_tilt - safe_tilt)
        return torch.square(excess / max(normalization, 1e-6))

    def _reward_thrust_saturation(self):
        """Penalize relying on the nonlinear ends of normalized thrust."""
        safe_min = float(self.reward_cfg.get("safe_collective_thrust_min", 0.15))
        safe_max = float(self.reward_cfg.get("safe_collective_thrust_max", 0.70))
        if not (0.0 < safe_min < safe_max < 1.0):
            raise ValueError(
                "safe collective thrust limits must satisfy 0 < min < max < 1"
            )
        lower_cost = torch.square(
            torch.relu(safe_min - self.collective_thrust) / safe_min
        )
        upper_cost = torch.square(
            torch.relu(self.collective_thrust - safe_max) / (1.0 - safe_max)
        )
        return lower_cost + upper_cost

    def _reward_yaw(self):
        yaw_error = _wrap_angle(self.command_yaw - self.base_euler[:, 2])
        yaw_rew = torch.exp(
            self.reward_cfg["yaw_lambda"] * torch.abs(yaw_error)
        )
        return yaw_rew

    def _reward_angular(self):
        angular_rew = torch.norm(self.base_ang_vel / 3.14159, dim=1)
        return angular_rew

    def _reward_crash(self):
        crash_rew = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)
        crash_rew[self.crash_condition] = 1
        return crash_rew

    def _reward_cable_angle_safety(self):
        """Cable swing angle safety reward: only penalize at extreme angles."""
        cable_body_angle = self.cable_body_angle
        angle_safety_reward = torch.zeros_like(cable_body_angle)
        unsafe_mask = cable_body_angle > self.max_safe_cable_angle
        angle_safety_reward[unsafe_mask] = -self.reward_cfg.get("unsafe_angle_penalty", 0.001)
        return angle_safety_reward

    def _update_safety_states(self):
        """Update safety-related state variables."""
        self.last_cable_angle[:] = self.cable_angle[:]

        cable_vector = self.payload_pos - self.base_pos
        self.cable_vector[:] = cable_vector

        self.cable_angle[:, 0] = torch.atan2(cable_vector[:, 0], -cable_vector[:, 2])
        self.cable_angle[:, 1] = torch.atan2(cable_vector[:, 1], -cable_vector[:, 2])

        self.cable_angle_vel[:] = (self.cable_angle - self.last_cable_angle) / self.dt

        cable_vector_normalized = cable_vector / torch.clamp(
            torch.norm(cable_vector, dim=1, keepdim=True), min=1e-6
        )
        rotmat = quat_to_R(self.base_quat)
        body_z_axis = -rotmat[:, :, 2]

        dot_product = torch.sum(cable_vector_normalized * body_z_axis, dim=1)
        dot_product = torch.clamp(dot_product, -1.0, 1.0)
        self.cable_body_angle = torch.acos(dot_product)

        extreme_angle_violation = self.cable_body_angle > self.max_safe_cable_angle
        self.safety_violation_count += extreme_angle_violation.int()
