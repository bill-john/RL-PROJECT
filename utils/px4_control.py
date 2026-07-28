"""Torch implementation of the PX4 multicopter attitude/rate controller.

The control law is a clean Torch port of the BSD-3-Clause PX4 Autopilot
``mc_att_control/AttitudeControl`` and ``lib/rate_control`` algorithms.

The quaternion convention in this module is Hamilton ``[w, x, y, z]``.  A
quaternion describes the active rotation from the body frame to the world
frame, matching the convention used by PX4's ``matrix::Quatf`` attitude
controller.  All public functions accept both single samples and arbitrary
leading batch dimensions.

The controller equations mirror PX4's ``AttitudeControl`` and ``RateControl``
implementations.  The final Quad-X mixer is deliberately small and explicit:
its outputs are per-rotor normalized thrust fractions, not RPM commands.
"""

from __future__ import annotations

import math
from typing import NamedTuple, Optional, Sequence, Union

import torch


TensorLike = Union[torch.Tensor, float, Sequence[float]]


class DecodedPolicyAction(NamedTuple):
    """PX4-aligned interpretation of one policy action."""

    collective_thrust: torch.Tensor
    q_d: torch.Tensor
    px4_thrust_body_z: torch.Tensor


class PX4ControlOutput(NamedTuple):
    """Outputs of one cascaded attitude/rate control update."""

    angular_rate_setpoint: torch.Tensor
    normalized_torque: torch.Tensor
    motor_thrust: torch.Tensor


def _check_last_dim(value: torch.Tensor, size: int, name: str) -> None:
    if value.ndim == 0 or value.shape[-1] != size:
        raise ValueError(
            f"{name} must have last dimension {size}, got shape {tuple(value.shape)}"
        )


def _identity_quaternion(reference: torch.Tensor) -> torch.Tensor:
    return torch.cat(
        (torch.ones_like(reference[..., :1]), torch.zeros_like(reference[..., 1:])),
        dim=-1,
    )


def quat_normalize(
    q: torch.Tensor,
    eps: Optional[float] = None,
    fallback: Optional[TensorLike] = None,
) -> torch.Tensor:
    """Safely normalize Hamilton quaternions.

    Zero-length or non-finite inputs are replaced by ``fallback``.  The
    fallback is itself safely normalized; if it is invalid, identity is used.
    ``fallback`` can be a single ``[4]`` quaternion or have batch dimensions
    broadcastable with ``q``.
    """

    if not isinstance(q, torch.Tensor):
        raise TypeError("q must be a torch.Tensor")
    _check_last_dim(q, 4, "q")
    if not q.is_floating_point():
        raise TypeError("quaternions must use a floating-point dtype")

    threshold = float(torch.finfo(q.dtype).eps if eps is None else eps)
    if threshold < 0.0:
        raise ValueError("eps must be non-negative")

    if fallback is None:
        fallback_tensor = _identity_quaternion(q)
    else:
        fallback_tensor = torch.as_tensor(fallback, dtype=q.dtype, device=q.device)
        _check_last_dim(fallback_tensor, 4, "fallback")
        q, fallback_tensor = torch.broadcast_tensors(q, fallback_tensor)

    identity = _identity_quaternion(q)

    fallback_finite = torch.isfinite(fallback_tensor).all(dim=-1, keepdim=True)
    fallback_clean = torch.where(
        torch.isfinite(fallback_tensor), fallback_tensor, torch.zeros_like(fallback_tensor)
    )
    fallback_norm = torch.linalg.vector_norm(fallback_clean, dim=-1, keepdim=True)
    fallback_valid = fallback_finite & (fallback_norm > threshold)
    fallback_unit = fallback_clean / fallback_norm.clamp_min(threshold)
    fallback_unit = torch.where(fallback_valid, fallback_unit, identity)

    q_finite = torch.isfinite(q).all(dim=-1, keepdim=True)
    q_clean = torch.where(torch.isfinite(q), q, torch.zeros_like(q))
    q_norm = torch.linalg.vector_norm(q_clean, dim=-1, keepdim=True)
    q_valid = q_finite & (q_norm > threshold)
    q_unit = q_clean / q_norm.clamp_min(threshold)
    return torch.where(q_valid, q_unit, fallback_unit)


def quat_canonical(q: torch.Tensor, eps: Optional[float] = None) -> torch.Tensor:
    """Return a deterministic representative of each antipodal quaternion.

    This follows PX4's canonicalization rule: the first component whose
    magnitude exceeds floating-point epsilon is made positive.  Unlike merely
    checking ``w``, this also gives deterministic behavior at exactly 180 deg.
    """

    _check_last_dim(q, 4, "q")
    if not q.is_floating_point():
        raise TypeError("quaternions must use a floating-point dtype")
    threshold = float(torch.finfo(q.dtype).eps if eps is None else eps)
    nonzero = q.abs() > threshold
    first_index = nonzero.to(torch.int64).argmax(dim=-1, keepdim=True)
    first_value = torch.gather(q, dim=-1, index=first_index)
    sign = torch.where(
        first_value < 0.0,
        -torch.ones_like(first_value),
        torch.ones_like(first_value),
    )
    return q * sign


def quat_mul(q_left: torch.Tensor, q_right: torch.Tensor) -> torch.Tensor:
    """Hamilton product ``q_left * q_right`` with batch broadcasting."""

    _check_last_dim(q_left, 4, "q_left")
    _check_last_dim(q_right, 4, "q_right")
    q_left, q_right = torch.broadcast_tensors(q_left, q_right)
    lw, lx, ly, lz = q_left.unbind(dim=-1)
    rw, rx, ry, rz = q_right.unbind(dim=-1)
    return torch.stack(
        (
            lw * rw - lx * rx - ly * ry - lz * rz,
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
        ),
        dim=-1,
    )


def quat_conjugate(q: torch.Tensor) -> torch.Tensor:
    """Quaternion conjugate in Hamilton ``[w, x, y, z]`` order."""

    _check_last_dim(q, 4, "q")
    return torch.cat((q[..., :1], -q[..., 1:]), dim=-1)


def quat_rotate(q: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    """Actively rotate 3-D ``vector`` by quaternion ``q``.

    ``q`` is safely normalized so a policy's slightly non-unit output cannot
    accidentally scale the vector.
    """

    _check_last_dim(q, 4, "q")
    _check_last_dim(vector, 3, "vector")
    q = quat_normalize(q)
    q_vector, vector = torch.broadcast_tensors(q[..., 1:], vector)
    q_scalar = torch.broadcast_tensors(q[..., :1], vector[..., :1])[0]
    uv = torch.linalg.cross(q_vector, vector, dim=-1)
    uuv = torch.linalg.cross(q_vector, uv, dim=-1)
    return vector + 2.0 * (q_scalar * uv + uuv)


def quat_rotate_inverse(q: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    """Rotate ``vector`` by the inverse of safely normalized quaternion ``q``."""

    return quat_rotate(quat_conjugate(quat_normalize(q)), vector)


# Clear aliases for callers that prefer verb-style names.
quat_canonicalize = quat_canonical
quat_multiply = quat_mul
quat_conj = quat_conjugate
normalize_quaternion = quat_normalize
canonicalize_quaternion = quat_canonical
quaternion_multiply = quat_mul
quaternion_conjugate = quat_conjugate
rotate_vector_by_quaternion = quat_rotate
inverse_rotate_vector_by_quaternion = quat_rotate_inverse


def decode_policy_action(
    raw_action: torch.Tensor,
    thrust_min: TensorLike = 0.0,
    thrust_max: TensorLike = 1.0,
    hover_thrust: Optional[TensorLike] = None,
    quaternion_identity_bias: TensorLike = 1.0,
    fallback_quat: Optional[TensorLike] = None,
    max_tilt_rad: Optional[TensorLike] = None,
    eps: Optional[float] = None,
    *,
    fallback: Optional[TensorLike] = None,
) -> DecodedPolicyAction:
    """Decode ``[..., 5]`` policy output into PX4 attitude/thrust semantics.

    The first action is clipped to ``[-1, 1]``. By default it maps linearly to
    ``[thrust_min, thrust_max]``. When ``hover_thrust`` is supplied, the central
    half of the raw-action range is linear and symmetric about hover; the two
    outer quarters connect monotonically to the endpoints. Thus Gaussian
    exploration near zero has no systematic vertical acceleration.
    The remaining four values are interpreted as
    a Hamilton ``wxyz`` desired attitude.  Before normalization,
    ``quaternion_identity_bias`` is added to its scalar component; the default
    makes a zero-initialized policy command identity rather than a random or
    undefined attitude.  When ``max_tilt_rad`` is provided, the desired body-z
    axis is projected onto that cone while preserving the desired yaw component.
    This makes the policy boundary safe even before a policy has converged.

    The third return value is the PX4 body-z thrust setpoint.  PX4 uses NED/FRD
    axes, so positive upward collective thrust is represented by a negative
    body-z value.
    """

    if not isinstance(raw_action, torch.Tensor):
        raise TypeError("raw_action must be a torch.Tensor")
    _check_last_dim(raw_action, 5, "raw_action")
    if not raw_action.is_floating_point():
        raise TypeError("raw_action must use a floating-point dtype")
    if fallback is not None and fallback_quat is not None:
        raise ValueError("pass only one of fallback or fallback_quat")
    quaternion_fallback = fallback if fallback is not None else fallback_quat

    thrust_lo = torch.as_tensor(thrust_min, dtype=raw_action.dtype, device=raw_action.device)
    thrust_hi = torch.as_tensor(thrust_max, dtype=raw_action.dtype, device=raw_action.device)
    if bool(torch.any(thrust_hi < thrust_lo)):
        raise ValueError("thrust_max must be greater than or equal to thrust_min")

    raw_thrust = raw_action[..., 0].clamp(-1.0, 1.0)
    if hover_thrust is None:
        normalized_thrust = 0.5 * (raw_thrust + 1.0)
        collective_thrust = thrust_lo + normalized_thrust * (thrust_hi - thrust_lo)
    else:
        hover = torch.as_tensor(
            hover_thrust, dtype=raw_action.dtype, device=raw_action.device
        )
        if bool(torch.any((hover < thrust_lo) | (hover > thrust_hi))):
            raise ValueError("hover_thrust must lie within [thrust_min, thrust_max]")
        thrust_range = thrust_hi - thrust_lo
        # Keep the mapping symmetric near raw=0 even when a calibrated hover
        # value lies outside the central half of the full actuator range.
        central_slope = torch.minimum(
            0.5 * thrust_range,
            torch.minimum(2.0 * (hover - thrust_lo), 2.0 * (thrust_hi - hover)),
        )
        knee = 0.5
        lower_knee_thrust = hover - knee * central_slope
        upper_knee_thrust = hover + knee * central_slope
        central_thrust = hover + central_slope * raw_thrust
        lower_thrust = thrust_lo + (raw_thrust + 1.0) / (1.0 - knee) * (
            lower_knee_thrust - thrust_lo
        )
        upper_thrust = upper_knee_thrust + (raw_thrust - knee) / (1.0 - knee) * (
            thrust_hi - upper_knee_thrust
        )
        collective_thrust = torch.where(
            raw_thrust < -knee,
            lower_thrust,
            torch.where(raw_thrust > knee, upper_thrust, central_thrust),
        )

    identity_bias = torch.as_tensor(
        quaternion_identity_bias, dtype=raw_action.dtype, device=raw_action.device
    )
    q_raw = raw_action[..., 1:]
    q_biased = torch.cat(
        (q_raw[..., :1] + identity_bias, q_raw[..., 1:]), dim=-1
    )
    q_d = quat_canonical(
        quat_normalize(q_biased, eps=eps, fallback=quaternion_fallback), eps=eps
    )
    if max_tilt_rad is not None:
        q_d = quat_limit_tilt(q_d, max_tilt_rad, eps=eps)
    px4_thrust_body_z = -collective_thrust
    return DecodedPolicyAction(collective_thrust, q_d, px4_thrust_body_z)


def _quat_from_two_vectors(
    source: torch.Tensor, destination: torch.Tensor, eps: float = 1e-5
) -> torch.Tensor:
    """Shortest-arc quaternion from ``source`` to ``destination``.

    This is the batched Torch equivalent of PX4's
    ``matrix::Quaternion(src, dst)`` constructor, including its antiparallel
    vector branch.
    """

    _check_last_dim(source, 3, "source")
    _check_last_dim(destination, 3, "destination")
    source, destination = torch.broadcast_tensors(source, destination)
    cross = torch.linalg.cross(source, destination, dim=-1)
    dot = (source * destination).sum(dim=-1, keepdim=True)
    norm_product = (
        (source * source).sum(dim=-1, keepdim=True)
        * (destination * destination).sum(dim=-1, keepdim=True)
    ).clamp_min(0.0)

    opposite = (
        torch.linalg.vector_norm(cross, dim=-1, keepdim=True) < eps
    ) & (dot < 0.0)
    least_aligned_axis = source.abs().argmin(dim=-1)
    basis = torch.nn.functional.one_hot(least_aligned_axis, num_classes=3).to(source.dtype)
    opposite_cross = torch.linalg.cross(source, basis, dim=-1)

    regular = torch.cat((dot + torch.sqrt(norm_product), cross), dim=-1)
    antiparallel = torch.cat((torch.zeros_like(dot), opposite_cross), dim=-1)
    return quat_normalize(torch.where(opposite.expand_as(regular), antiparallel, regular))


def quat_limit_tilt(
    q: torch.Tensor,
    max_tilt_rad: TensorLike,
    eps: Optional[float] = None,
) -> torch.Tensor:
    """Project ``q`` onto a world-z tilt cone while retaining its yaw.

    ``q`` actively rotates body FLU vectors into world ENU.  Tilt is therefore
    the angle between the desired body +Z axis and world +Z.  The reduced
    attitude is clamped to ``max_tilt_rad`` and the original residual rotation
    about body Z is then restored.
    """

    _check_last_dim(q, 4, "q")
    q = quat_canonical(quat_normalize(q, eps=eps), eps=eps)
    max_tilt = torch.as_tensor(max_tilt_rad, dtype=q.dtype, device=q.device)
    if bool(torch.any(~torch.isfinite(max_tilt))):
        raise ValueError("max_tilt_rad must be finite")
    if bool(torch.any((max_tilt < 0.0) | (max_tilt > math.pi))):
        raise ValueError("max_tilt_rad must be within [0, pi]")
    max_tilt = torch.broadcast_to(max_tilt, q.shape[:-1])

    body_z = torch.zeros_like(q[..., 1:])
    body_z[..., 2] = 1.0
    desired_z = quat_rotate(q, body_z)
    tilt = torch.acos(desired_z[..., 2].clamp(-1.0, 1.0))
    clamped_tilt = torch.minimum(tilt, max_tilt)

    threshold = float(torch.finfo(q.dtype).eps if eps is None else eps)
    horizontal = desired_z[..., :2]
    horizontal_norm = torch.linalg.vector_norm(horizontal, dim=-1, keepdim=True)
    fallback_direction = torch.zeros_like(horizontal)
    fallback_direction[..., 0] = 1.0
    horizontal_direction = torch.where(
        horizontal_norm > threshold,
        horizontal / horizontal_norm.clamp_min(threshold),
        fallback_direction,
    )
    safe_z = torch.cat(
        (
            horizontal_direction * torch.sin(clamped_tilt).unsqueeze(-1),
            torch.cos(clamped_tilt).unsqueeze(-1),
        ),
        dim=-1,
    )

    original_reduced = _quat_from_two_vectors(body_z, desired_z)
    yaw_mix = quat_canonical(quat_mul(quat_conjugate(original_reduced), q))
    yaw_wz = torch.stack((yaw_mix[..., 0], yaw_mix[..., 3]), dim=-1)
    yaw_norm = torch.linalg.vector_norm(yaw_wz, dim=-1, keepdim=True)
    yaw_identity = torch.zeros_like(yaw_wz)
    yaw_identity[..., 0] = 1.0
    yaw_wz = torch.where(
        yaw_norm > threshold,
        yaw_wz / yaw_norm.clamp_min(threshold),
        yaw_identity,
    )
    yaw_quat = torch.stack(
        (
            yaw_wz[..., 0],
            torch.zeros_like(yaw_wz[..., 0]),
            torch.zeros_like(yaw_wz[..., 0]),
            yaw_wz[..., 1],
        ),
        dim=-1,
    )
    safe_reduced = _quat_from_two_vectors(body_z, safe_z)
    limited = quat_canonical(
        quat_normalize(quat_mul(safe_reduced, yaw_quat), eps=eps), eps=eps
    )
    return torch.where((tilt > max_tilt).unsqueeze(-1), limited, q)


def _as_last_dim(
    value: TensorLike, reference: torch.Tensor, size: int, name: str
) -> torch.Tensor:
    tensor = torch.as_tensor(value, dtype=reference.dtype, device=reference.device)
    if tensor.ndim == 0:
        tensor = tensor.expand(size)
    _check_last_dim(tensor, size, name)
    return tensor


def _append_axis(value: TensorLike, reference: torch.Tensor) -> torch.Tensor:
    tensor = torch.as_tensor(value, dtype=reference.dtype, device=reference.device)
    while tensor.ndim < reference.ndim:
        tensor = tensor.unsqueeze(-1)
    return tensor


class PX4AttitudeRateController:
    """Batched PX4-style attitude controller, rate PID, and Quad-X mixer.

    Gains default to the PX4 multicopter defaults in the supplied PX4 source
    tree.  Rate limits are expressed in rad/s.  ``rate_integral`` stores the
    already gain-scaled I contribution, exactly as PX4 does.
    """

    # Rows are motors; columns are collective, roll, pitch, yaw.  This motor
    # Motor order follows the project's Quad-X actuator convention:
    # front-right CW, rear-right CCW, rear-left CW, front-left CCW.
    QUAD_X_MIXER = (
        (1.0, -1.0, -1.0, -1.0),
        (1.0, -1.0, 1.0, 1.0),
        (1.0, 1.0, 1.0, -1.0),
        (1.0, 1.0, -1.0, 1.0),
    )

    def __init__(
        self,
        attitude_p: TensorLike = (6.5, 6.5, 2.8),
        yaw_weight: TensorLike = 0.4,
        rate_limit: TensorLike = (
            math.radians(220.0),
            math.radians(220.0),
            math.radians(200.0),
        ),
        rate_p: TensorLike = (0.15, 0.15, 0.2),
        rate_i: TensorLike = (0.2, 0.2, 0.1),
        rate_d: TensorLike = (0.003, 0.003, 0.0),
        rate_ff: TensorLike = (0.0, 0.0, 0.0),
        integrator_limit: TensorLike = (0.3, 0.3, 0.3),
        num_envs: Optional[int] = None,
        device: Optional[Union[str, torch.device]] = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        if num_envs is not None and num_envs <= 0:
            raise ValueError("num_envs must be positive when provided")
        if not dtype.is_floating_point:
            raise TypeError("controller dtype must be floating point")

        self.attitude_p = torch.as_tensor(attitude_p, dtype=dtype, device=device)
        self.yaw_weight = torch.as_tensor(
            yaw_weight, dtype=dtype, device=device
        ).clamp(0.0, 1.0)
        self.rate_limit = torch.as_tensor(rate_limit, dtype=dtype, device=device)
        self.rate_p = torch.as_tensor(rate_p, dtype=dtype, device=device)
        self.rate_i = torch.as_tensor(rate_i, dtype=dtype, device=device)
        self.rate_d = torch.as_tensor(rate_d, dtype=dtype, device=device)
        self.rate_ff = torch.as_tensor(rate_ff, dtype=dtype, device=device)
        self.integrator_limit = torch.as_tensor(integrator_limit, dtype=dtype, device=device)

        for name in (
            "attitude_p",
            "rate_limit",
            "rate_p",
            "rate_i",
            "rate_d",
            "rate_ff",
            "integrator_limit",
        ):
            value = getattr(self, name)
            if value.ndim == 0:
                value = value.expand(3)
                setattr(self, name, value)
            _check_last_dim(value, 3, name)

        integral_shape = (3,) if num_envs is None else (num_envs, 3)
        self._rate_integral = torch.zeros(integral_shape, dtype=dtype, device=device)

    @property
    def rate_integral(self) -> torch.Tensor:
        """Current gain-scaled integral contribution for each environment."""

        return self._rate_integral

    def _ensure_integral_shape(self, reference: torch.Tensor) -> None:
        if (
            self._rate_integral.shape != reference.shape
            or self._rate_integral.device != reference.device
            or self._rate_integral.dtype != reference.dtype
        ):
            self._rate_integral = torch.zeros_like(reference)

    def reset(self, env_idx: Optional[TensorLike] = None) -> None:
        """Reset rate integrators for all or selected batched environments."""

        if env_idx is None:
            self._rate_integral = torch.zeros_like(self._rate_integral)
            return

        if self._rate_integral.ndim == 1:
            index = torch.as_tensor(env_idx, device=self._rate_integral.device)
            if index.dtype == torch.bool:
                selected = bool(index.any())
            else:
                selected = bool((index == 0).any())
            if selected:
                self._rate_integral = torch.zeros_like(self._rate_integral)
            return

        result = self._rate_integral.clone()
        index = torch.as_tensor(env_idx, device=result.device)
        if index.dtype != torch.bool:
            index = index.to(torch.long)
        result[index] = 0.0
        self._rate_integral = result

    def attitude_control(
        self,
        q: torch.Tensor,
        q_d: torch.Tensor,
        yaw_rate_feedforward: TensorLike = 0.0,
    ) -> torch.Tensor:
        """Convert desired attitude into a limited body-rate setpoint.

        The reduced-attitude construction first aligns body-z (thrust), then
        blends in yaw using ``yaw_weight``.  This is the algorithm from PX4's
        multicopter ``AttitudeControl::update``.
        """

        _check_last_dim(q, 4, "q")
        _check_last_dim(q_d, 4, "q_d")
        q, q_d = torch.broadcast_tensors(q, q_d)
        q = quat_normalize(q)
        q_d = quat_normalize(q_d)

        body_z = torch.zeros_like(q[..., 1:])
        body_z = torch.cat(
            (torch.zeros_like(body_z[..., :2]), torch.ones_like(body_z[..., 2:])),
            dim=-1,
        )
        e_z = quat_rotate(q, body_z)
        e_z_d = quat_rotate(q_d, body_z)
        q_d_reduced_delta = _quat_from_two_vectors(e_z, e_z_d)

        opposite_corner = (
            (q_d_reduced_delta[..., 1].abs() > (1.0 - 1e-5))
            | (q_d_reduced_delta[..., 2].abs() > (1.0 - 1e-5))
        ).unsqueeze(-1)
        q_d_reduced = torch.where(
            opposite_corner,
            q_d,
            quat_mul(q_d_reduced_delta, q),
        )

        q_mix = quat_canonical(quat_mul(quat_conjugate(q_d_reduced), q_d))
        mix_w = q_mix[..., 0].clamp(-1.0, 1.0)
        mix_z = q_mix[..., 3].clamp(-1.0, 1.0)
        yaw_weight = torch.as_tensor(
            self.yaw_weight, dtype=q.dtype, device=q.device
        ).clamp(0.0, 1.0)
        yaw_rotation = torch.stack(
            (
                torch.cos(yaw_weight * torch.acos(mix_w)),
                torch.zeros_like(mix_w),
                torch.zeros_like(mix_w),
                torch.sin(yaw_weight * torch.asin(mix_z)),
            ),
            dim=-1,
        )
        q_d_weighted = quat_mul(q_d_reduced, yaw_rotation)

        q_error = quat_canonical(quat_mul(quat_conjugate(q), q_d_weighted))
        attitude_error = 2.0 * q_error[..., 1:]
        proportional_gain = _as_last_dim(self.attitude_p, attitude_error, 3, "attitude_p")

        # PX4 divides the internal yaw gain by yaw_weight so small-angle pure
        # yaw response retains the configured MC_YAW_P gain.
        safe_yaw_weight = yaw_weight.clamp_min(1e-4)
        effective_yaw_gain = torch.where(
            yaw_weight > 1e-4,
            proportional_gain[..., 2] / safe_yaw_weight,
            proportional_gain[..., 2],
        )
        effective_gain = torch.cat(
            (proportional_gain[..., :2], effective_yaw_gain.unsqueeze(-1)), dim=-1
        )
        rate_setpoint = attitude_error * effective_gain

        # Desired yaw rate is around world-z and must be expressed in body axes.
        world_z_in_body = quat_rotate(quat_conjugate(q), body_z)
        yaw_ff = _append_axis(yaw_rate_feedforward, world_z_in_body)
        yaw_ff = torch.where(torch.isfinite(yaw_ff), yaw_ff, torch.zeros_like(yaw_ff))
        rate_setpoint = rate_setpoint + world_z_in_body * yaw_ff

        rate_limit = _as_last_dim(self.rate_limit, rate_setpoint, 3, "rate_limit").abs()
        return torch.maximum(torch.minimum(rate_setpoint, rate_limit), -rate_limit)

    def rate_control(
        self,
        angular_velocity: torch.Tensor,
        rate_setpoint: torch.Tensor,
        angular_accel: Optional[torch.Tensor] = None,
        dt: TensorLike = 0.01,
        landed: TensorLike = False,
        saturation_positive: Optional[torch.Tensor] = None,
        saturation_negative: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """PX4 rate PID returning normalized body torque ``[..., 3]``.

        The D term acts on measured angular acceleration (not an error finite
        difference), preventing derivative kick.  Integral anti-windup uses
        allocator saturation flags, PX4's 400 deg/s ``i_factor``, and per-axis
        contribution limits.
        """

        _check_last_dim(angular_velocity, 3, "angular_velocity")
        _check_last_dim(rate_setpoint, 3, "rate_setpoint")
        angular_velocity, rate_setpoint = torch.broadcast_tensors(
            angular_velocity, rate_setpoint
        )
        if angular_accel is None:
            angular_accel = torch.zeros_like(angular_velocity)
        else:
            _check_last_dim(angular_accel, 3, "angular_accel")
            angular_accel = torch.broadcast_tensors(angular_accel, angular_velocity)[0]

        self._ensure_integral_shape(angular_velocity)
        rate_error = rate_setpoint - angular_velocity
        gain_p = _as_last_dim(self.rate_p, rate_error, 3, "rate_p")
        gain_i = _as_last_dim(self.rate_i, rate_error, 3, "rate_i")
        gain_d = _as_last_dim(self.rate_d, rate_error, 3, "rate_d")
        gain_ff = _as_last_dim(self.rate_ff, rate_error, 3, "rate_ff")

        # PX4 computes torque using the previous integral, then updates state.
        torque = (
            gain_p * rate_error
            + self._rate_integral
            - gain_d * angular_accel
            + gain_ff * rate_setpoint
        )

        integration_error = rate_error
        if saturation_positive is not None:
            positive = torch.broadcast_tensors(
                saturation_positive.to(device=rate_error.device, dtype=torch.bool),
                rate_error,
            )[0]
            integration_error = torch.where(
                positive,
                torch.minimum(integration_error, torch.zeros_like(integration_error)),
                integration_error,
            )
        if saturation_negative is not None:
            negative = torch.broadcast_tensors(
                saturation_negative.to(device=rate_error.device, dtype=torch.bool),
                rate_error,
            )[0]
            integration_error = torch.where(
                negative,
                torch.maximum(integration_error, torch.zeros_like(integration_error)),
                integration_error,
            )

        i_factor = torch.clamp(
            1.0 - (integration_error / math.radians(400.0)).square(), min=0.0
        )
        dt_tensor = _append_axis(dt, integration_error)
        candidate = self._rate_integral + i_factor * gain_i * integration_error * dt_tensor
        integral_limit = _as_last_dim(
            self.integrator_limit, integration_error, 3, "integrator_limit"
        ).abs()
        candidate = torch.maximum(torch.minimum(candidate, integral_limit), -integral_limit)
        candidate = torch.where(torch.isfinite(candidate), candidate, self._rate_integral)

        landed_tensor = torch.as_tensor(landed, device=rate_error.device, dtype=torch.bool)
        while landed_tensor.ndim < rate_error.ndim:
            landed_tensor = landed_tensor.unsqueeze(-1)
        self._rate_integral = torch.where(landed_tensor, self._rate_integral, candidate)
        return torque

    def mix(
        self, collective_thrust: torch.Tensor, normalized_torque: torch.Tensor
    ) -> torch.Tensor:
        """Mix collective/torque into four Quad-X thrust fractions in ``[0, 1]``."""

        _check_last_dim(normalized_torque, 3, "normalized_torque")
        collective = torch.as_tensor(
            collective_thrust,
            dtype=normalized_torque.dtype,
            device=normalized_torque.device,
        )
        if collective.ndim == normalized_torque.ndim and collective.shape[-1] == 1:
            collective = collective.squeeze(-1)
        collective, _ = torch.broadcast_tensors(collective, normalized_torque[..., 0])
        controls = torch.cat((collective.unsqueeze(-1), normalized_torque), dim=-1)
        mixer = torch.as_tensor(
            self.QUAD_X_MIXER, dtype=controls.dtype, device=controls.device
        )
        return torch.matmul(controls, mixer.transpose(0, 1)).clamp(0.0, 1.0)

    # Descriptive aliases make individual cascade stages easy to discover.
    attitude_to_rate = attitude_control
    rate_pid = rate_control
    quad_x_mix = mix

    def update(
        self,
        q: torch.Tensor,
        q_d: torch.Tensor,
        angular_velocity: torch.Tensor,
        collective_thrust: torch.Tensor,
        dt: TensorLike,
        angular_accel: Optional[torch.Tensor] = None,
        yaw_rate_feedforward: TensorLike = 0.0,
        landed: TensorLike = False,
        saturation_positive: Optional[torch.Tensor] = None,
        saturation_negative: Optional[torch.Tensor] = None,
    ) -> PX4ControlOutput:
        """Run the full attitude -> rate PID -> Quad-X control cascade."""

        rate_setpoint = self.attitude_control(q, q_d, yaw_rate_feedforward)
        normalized_torque = self.rate_control(
            angular_velocity,
            rate_setpoint,
            angular_accel,
            dt,
            landed=landed,
            saturation_positive=saturation_positive,
            saturation_negative=saturation_negative,
        )
        motor_thrust = self.mix(collective_thrust, normalized_torque)
        return PX4ControlOutput(rate_setpoint, normalized_torque, motor_thrust)


__all__ = [
    "DecodedPolicyAction",
    "PX4ControlOutput",
    "PX4AttitudeRateController",
    "decode_policy_action",
    "quat_limit_tilt",
    "quat_normalize",
    "quat_canonical",
    "quat_canonicalize",
    "quat_mul",
    "quat_multiply",
    "quat_conjugate",
    "quat_conj",
    "quat_rotate",
    "quat_rotate_inverse",
    "normalize_quaternion",
    "canonicalize_quaternion",
    "quaternion_multiply",
    "quaternion_conjugate",
    "rotate_vector_by_quaternion",
    "inverse_rotate_vector_by_quaternion",
]
