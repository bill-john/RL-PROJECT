from types import SimpleNamespace
import math
import unittest

import torch

from utils.px4_control import decode_policy_action, quat_rotate
from waypoint_passing_train import (
    _pd_teacher_from_observation,
    _pd_teacher_from_state,
)


def _teacher_env():
    return SimpleNamespace(
        env_cfg={
            "teacher_control": {
                "velocity_gain_xy": 1.0,
                "max_velocity_xy": 1.3,
                "acceleration_gain_xy": 1.2,
                "max_acceleration_xy": 1.4,
                "geometric_cable_gain": 20.0,
                "geometric_cable_rate_gain": 7.0,
                "centripetal_compensation_scale": 1.0,
                "nominal_vehicle_mass_fraction": 0.82,
            },
            "TWR_max": 3.5,
        },
        obs_scales={
            "rel_pos_xy": 0.5,
            "rel_pos_z": 1.0,
            "cable_position": 1.5,
            "lin_vel_xy": 0.75,
            "lin_vel_z": 0.75,
            "cable_angle": 2.0,
            "cable_angle_vel": 0.5,
            "vehicle_lin_vel": 0.5,
        },
        num_actions=5,
        max_desired_tilt=torch.tensor(0.4363323129985824),
        hover_collective_thrust=0.3,
        min_collective_thrust=0.0,
        max_collective_thrust=1.0,
        quaternion_identity_bias=1.0,
    )


def _decode(action, env):
    return decode_policy_action(
        action,
        thrust_min=env.min_collective_thrust,
        thrust_max=env.max_collective_thrust,
        hover_thrust=torch.tensor([0.3]),
        quaternion_identity_bias=env.quaternion_identity_bias,
        max_tilt_rad=env.max_desired_tilt,
    )


class GeometricTeacherTests(unittest.TestCase):
    def test_hover_outputs_identity_quaternion(self):
        env = _teacher_env()
        action = _pd_teacher_from_state(
            torch.zeros((1, 3)),
            torch.zeros((1, 3)),
            env,
            calibrated_hover_thrust=torch.tensor([0.3]),
            cable_position=torch.tensor([[0.0, 0.0, -0.48]]),
            vehicle_velocity=torch.zeros((1, 3)),
            desired_yaw=torch.zeros(1),
        )

        decoded = _decode(action, env)
        torch.testing.assert_close(action, torch.zeros_like(action), atol=1e-6, rtol=0.0)
        torch.testing.assert_close(
            decoded.q_d,
            torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
            atol=1e-6,
            rtol=0.0,
        )
        torch.testing.assert_close(decoded.collective_thrust, torch.tensor([0.3]))

    def test_outputs_quaternion_tilt_toward_target(self):
        env = _teacher_env()
        action = _pd_teacher_from_state(
            torch.tensor([[2.0, 0.0, 0.0]]),
            torch.zeros((1, 3)),
            env,
            calibrated_hover_thrust=torch.tensor([0.3]),
            cable_position=torch.tensor([[0.0, 0.0, -0.48]]),
            vehicle_velocity=torch.zeros((1, 3)),
            desired_yaw=torch.tensor([math.pi / 4.0]),
        )

        decoded = _decode(action, env)
        body_z = quat_rotate(decoded.q_d, torch.tensor([[0.0, 0.0, 1.0]]))
        self.assertGreater(body_z[0, 0].item(), 0.0)
        self.assertGreater(body_z[0, 2].item(), 0.0)
        torch.testing.assert_close(
            torch.linalg.vector_norm(decoded.q_d, dim=1),
            torch.ones(1),
            atol=1e-6,
            rtol=0.0,
        )
        body_x = quat_rotate(decoded.q_d, torch.tensor([[1.0, 0.0, 0.0]]))
        decoded_yaw = torch.atan2(body_x[:, 1], body_x[:, 0])
        torch.testing.assert_close(
            decoded_yaw, torch.tensor([math.pi / 4.0]), atol=1e-6, rtol=0.0
        )

    def test_observation_matches_visible_state_teacher(self):
        env = _teacher_env()
        position_error = torch.tensor([[0.4, -0.2, 0.1]])
        payload_velocity = torch.tensor([[0.15, -0.05, 0.02]])
        cable_position = torch.tensor([[0.04, -0.03, -0.475]])
        vehicle_velocity = torch.tensor([[0.08, -0.02, 0.01]])
        hover = torch.tensor([0.31])

        desired_yaw = torch.tensor([0.7])
        observation = torch.zeros((1, 56))
        observation[:, 0:2] = position_error[:, 0:2] * env.obs_scales["rel_pos_xy"]
        observation[:, 2:3] = position_error[:, 2:3] * env.obs_scales["rel_pos_z"]
        observation[:, 3:6] = cable_position * env.obs_scales["cable_position"]
        observation[:, 6:8] = payload_velocity[:, 0:2] * env.obs_scales["lin_vel_xy"]
        observation[:, 8:9] = payload_velocity[:, 2:3] * env.obs_scales["lin_vel_z"]
        observation[:, 27:30] = vehicle_velocity * env.obs_scales["vehicle_lin_vel"]
        observation[:, 33] = hover
        observation[:, 9] = 1.0
        observation[:, 13] = 1.0
        observation[:, 17] = 1.0
        observation[:, 34] = torch.sin(desired_yaw)
        observation[:, 35] = torch.cos(desired_yaw)

        state_action = _pd_teacher_from_state(
            position_error,
            payload_velocity,
            env,
            calibrated_hover_thrust=hover,
            cable_position=cable_position,
            vehicle_velocity=vehicle_velocity,
            desired_yaw=desired_yaw,
        )
        observation_action = _pd_teacher_from_observation(observation, env)
        torch.testing.assert_close(
            observation_action, state_action, atol=1e-6, rtol=1e-6
        )


if __name__ == "__main__":
    unittest.main()
