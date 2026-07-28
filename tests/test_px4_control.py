import math
import unittest

import torch

from utils.px4_control import (
    PX4AttitudeRateController,
    decode_policy_action,
    quat_canonical,
    quat_conjugate,
    quat_mul,
    quat_limit_tilt,
    quat_normalize,
    quat_rotate,
    quat_rotate_inverse,
)


DTYPE = torch.float64


def test_quaternion_identity_antipodal_and_rotation_cpu():
    identity = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=DTYPE)
    q = quat_normalize(torch.tensor([0.8, -0.2, 0.3, -0.4], dtype=DTYPE))

    assert torch.allclose(quat_mul(identity, q), q)
    assert torch.allclose(quat_mul(q, quat_conjugate(q)), identity, atol=1e-12)
    assert torch.equal(quat_canonical(q), quat_canonical(-q))

    half_angle = math.pi / 4.0
    q_roll_90 = torch.tensor(
        [math.cos(half_angle), math.sin(half_angle), 0.0, 0.0], dtype=DTYPE
    )
    y_axis = torch.tensor([0.0, 1.0, 0.0], dtype=DTYPE)
    assert torch.allclose(
        quat_rotate(q_roll_90, y_axis),
        torch.tensor([0.0, 0.0, 1.0], dtype=DTYPE),
        atol=1e-12,
    )
    assert torch.allclose(
        quat_rotate_inverse(
            q_roll_90, torch.tensor([0.0, 0.0, 1.0], dtype=DTYPE)
        ),
        y_axis,
        atol=1e-12,
    )


def test_decode_policy_action_thrust_endpoints_and_zero_raw_identity_cpu():
    raw = torch.zeros((3, 5), dtype=DTYPE)
    raw[:, 0] = torch.tensor([-1.0, 0.0, 1.0], dtype=DTYPE)

    collective, q_d, thrust_body_z = decode_policy_action(
        raw, thrust_min=0.15, thrust_max=0.85
    )

    assert torch.allclose(
        collective, torch.tensor([0.15, 0.50, 0.85], dtype=DTYPE)
    )
    assert torch.allclose(
        q_d,
        torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=DTYPE).expand(3, 4),
    )
    assert torch.equal(thrust_body_z, -collective)

    centered, _, _ = decode_policy_action(
        raw, thrust_min=0.15, thrust_max=0.85, hover_thrust=0.35
    )
    assert torch.allclose(
        centered, torch.tensor([0.15, 0.35, 0.85], dtype=DTYPE)
    )

    # Symmetric exploration inside the central linear region is exactly
    # unbiased in collective thrust.
    local = torch.zeros((2, 5), dtype=DTYPE)
    local[:, 0] = torch.tensor([-0.1, 0.1], dtype=DTYPE)
    local_thrust, _, _ = decode_policy_action(
        local, thrust_min=0.0, thrust_max=1.0, hover_thrust=2.0 / 7.0
    )
    assert abs(float(local_thrust.mean()) - 2.0 / 7.0) < 1e-12

    light_hover, _, _ = decode_policy_action(
        raw, thrust_min=0.0, thrust_max=1.0, hover_thrust=0.20
    )
    assert torch.allclose(
        light_hover, torch.tensor([0.0, 0.20, 1.0], dtype=DTYPE)
    )


def test_decode_policy_action_zero_norm_uses_canonical_fallback_cpu():
    # Bias cancellation makes the quaternion exactly zero.
    raw = torch.tensor([0.0, -1.0, 0.0, 0.0, 0.0], dtype=DTYPE)
    fallback = torch.tensor([-2.0, 0.0, 0.0, 0.0], dtype=DTYPE)
    _, q_d, _ = decode_policy_action(raw, fallback=fallback)
    assert torch.equal(q_d, torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=DTYPE))


def test_policy_quaternion_tilt_is_hard_limited_and_yaw_is_retained_cpu():
    q_yaw = torch.tensor(
        [math.cos(math.radians(30.0)), 0.0, 0.0, math.sin(math.radians(30.0))],
        dtype=DTYPE,
    )
    q_roll = torch.tensor(
        [math.sqrt(0.5), math.sqrt(0.5), 0.0, 0.0], dtype=DTYPE
    )
    desired = quat_mul(q_yaw, q_roll)
    limited = quat_limit_tilt(desired, math.radians(35.0))
    desired_z = quat_rotate(limited, torch.tensor([0.0, 0.0, 1.0], dtype=DTYPE))
    tilt = torch.acos(desired_z[2].clamp(-1.0, 1.0))

    assert abs(float(tilt) - math.radians(35.0)) < 1e-10
    assert abs(float(torch.linalg.vector_norm(limited)) - 1.0) < 1e-12
    yaw = lambda value: torch.atan2(
        2.0 * (value[0] * value[3] + value[1] * value[2]),
        1.0 - 2.0 * (value[2].square() + value[3].square()),
    )
    assert abs(float(yaw(limited) - yaw(desired))) < 1e-10

    raw = torch.cat(
        (torch.zeros(1, dtype=DTYPE), desired[:1] - 1.0, desired[1:])
    )
    _, decoded, _ = decode_policy_action(
        raw, max_tilt_rad=math.radians(35.0)
    )
    decoded_z = quat_rotate(decoded, torch.tensor([0.0, 0.0, 1.0], dtype=DTYPE))
    decoded_tilt = torch.acos(decoded_z[2].clamp(-1.0, 1.0))
    assert float(decoded_tilt) <= math.radians(35.0) + 1e-10


def test_attitude_controller_positive_90_degree_roll_sign_cpu():
    controller = PX4AttitudeRateController(
        attitude_p=(1.0, 1.0, 1.0),
        yaw_weight=1.0,
        rate_limit=(100.0, 100.0, 100.0),
        device="cpu",
        dtype=DTYPE,
    )
    q = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=DTYPE)
    q_d = torch.tensor(
        [math.sqrt(0.5), math.sqrt(0.5), 0.0, 0.0], dtype=DTYPE
    )
    for desired in (q_d, -q_d):
        rate_setpoint = controller.attitude_control(q, desired)
        assert rate_setpoint[0] > 0.0
        assert torch.allclose(
            rate_setpoint,
            torch.tensor([math.sqrt(2.0), 0.0, 0.0], dtype=DTYPE),
            atol=1e-12,
        )


def test_rate_limit_integral_clamp_and_selected_reset_cpu():
    controller = PX4AttitudeRateController(
        attitude_p=(10.0, 10.0, 10.0),
        rate_limit=(0.5, 0.4, 0.3),
        rate_p=(0.0, 0.0, 0.0),
        rate_i=(1.0, 1.0, 1.0),
        rate_d=(0.0, 0.0, 0.0),
        integrator_limit=(0.05, 0.05, 0.05),
        num_envs=3,
        device="cpu",
        dtype=DTYPE,
    )

    identity = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=DTYPE).expand(3, 4)
    q_d = torch.tensor([0.0, 1.0, 0.0, 0.0], dtype=DTYPE).expand(3, 4)
    limited_rate = controller.attitude_control(identity, q_d)
    assert torch.allclose(
        limited_rate.abs(),
        torch.tensor([0.5, 0.0, 0.0], dtype=DTYPE).expand(3, 3),
    )

    zeros = torch.zeros((3, 3), dtype=DTYPE)
    ones = torch.ones((3, 3), dtype=DTYPE)
    first_torque = controller.rate_control(zeros, ones, zeros, dt=1.0)
    # PX4 applies the previous integral to this cycle, then updates it.
    assert torch.equal(first_torque, zeros)
    assert torch.allclose(
        controller.rate_integral, torch.full((3, 3), 0.05, dtype=DTYPE)
    )

    controller.reset(torch.tensor([1]))
    assert torch.allclose(
        controller.rate_integral[0], torch.full((3,), 0.05, dtype=DTYPE)
    )
    assert torch.equal(controller.rate_integral[1], torch.zeros(3, dtype=DTYPE))
    assert torch.allclose(
        controller.rate_integral[2], torch.full((3,), 0.05, dtype=DTYPE)
    )


def test_rate_derivative_term_and_quad_x_mixer_are_batched_cpu():
    controller = PX4AttitudeRateController(
        rate_p=(0.0, 0.0, 0.0),
        rate_i=(0.0, 0.0, 0.0),
        rate_d=(1.0, 2.0, 3.0),
        device="cpu",
        dtype=DTYPE,
    )
    zeros = torch.zeros((2, 3), dtype=DTYPE)
    accel = torch.tensor([[1.0, -1.0, 0.5], [-2.0, 2.0, -0.5]], dtype=DTYPE)
    torque = controller.rate_control(zeros, zeros, accel, dt=0.01)
    assert torch.allclose(
        torque, -accel * torch.tensor([1.0, 2.0, 3.0], dtype=DTYPE)
    )

    motors = controller.mix(torch.tensor([0.5, 0.5], dtype=DTYPE), torque)
    assert motors.shape == (2, 4)
    assert bool(torch.all((motors >= 0.0) & (motors <= 1.0)))


def test_px4_reference_yaw_weight_scaling_cpu():
    yaw_gain = 2.8
    yaw_setpoint = 0.1
    controller = PX4AttitudeRateController(
        attitude_p=(6.5, 6.5, yaw_gain),
        yaw_weight=0.4,
        rate_limit=(1000.0, 1000.0, 1000.0),
        device="cpu",
        dtype=DTYPE,
    )
    identity = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=DTYPE)
    desired = torch.tensor(
        [math.cos(yaw_setpoint / 2.0), 0.0, 0.0, math.sin(yaw_setpoint / 2.0)],
        dtype=DTYPE,
    )
    rate = controller.attitude_control(identity, desired)
    assert torch.allclose(rate[:2], torch.zeros(2, dtype=DTYPE), atol=1e-12)
    assert abs(float(rate[2]) - yaw_setpoint * yaw_gain) < 1e-4

    controller.yaw_weight = torch.tensor(0.0, dtype=DTYPE)
    assert torch.allclose(
        controller.attitude_control(identity, desired),
        torch.zeros(3, dtype=DTYPE),
        atol=1e-12,
    )


def test_px4_reference_quaternion_grid_converges_without_unwinding_cpu():
    controller = PX4AttitudeRateController(
        attitude_p=(0.5, 0.6, 0.3),
        yaw_weight=0.4,
        rate_limit=(100.0, 100.0, 100.0),
        device="cpu",
        dtype=DTYPE,
    )
    quaternion_grid = quat_normalize(
        torch.tensor(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
                [0.698, 0.024, -0.681, -0.220],
                [-0.820, -0.313, 0.225, -0.423],
                [0.599, -0.172, 0.755, -0.204],
                [0.216, -0.662, 0.290, -0.656],
            ],
            dtype=DTYPE,
        )
    )

    def axis_angle_quaternion(rotation_vector):
        angle = torch.linalg.vector_norm(rotation_vector)
        if float(angle) < 1e-12:
            return torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=DTYPE)
        half = 0.5 * angle
        return torch.cat((torch.cos(half).reshape(1), rotation_vector / angle * torch.sin(half)))

    for initial in quaternion_grid:
        for goal in quaternion_grid:
            state = initial.clone()
            previous_norm = float("inf")
            for _ in range(100):
                if abs(float(torch.dot(state, goal))) > 1.0 - 2e-6:
                    break
                rate = controller.attitude_control(state, goal)
                current_norm = float(torch.linalg.vector_norm(rate))
                assert current_norm <= previous_norm + 1e-12
                previous_norm = current_norm
                state = -quat_mul(state, axis_angle_quaternion(rate))
            assert abs(float(torch.dot(quat_normalize(state), goal))) > 1.0 - 2e-6


def load_tests(_loader, _tests, _pattern):
    suite = unittest.TestSuite()
    for name, value in sorted(globals().items()):
        if name.startswith("test_") and callable(value):
            suite.addTest(unittest.FunctionTestCase(value, description=name))
    return suite


if __name__ == "__main__":
    unittest.main()
