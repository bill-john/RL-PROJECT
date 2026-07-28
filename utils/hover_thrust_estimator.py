"""Online effective hover-thrust estimation shared by training and deployment.

The estimator uses the vertical specific-force relation

    a_z + g = g * u * cos(tilt) / u_hover

where ``u`` is normalized collective thrust.  It deliberately estimates an
effective hover value: mass, propeller efficiency and battery/motor strength
are therefore handled by the same state.
"""

import math

import numpy as np
import torch


def update_hover_thrust_torch(
    estimate,
    commanded_thrust,
    tilt_cosine,
    vertical_acceleration,
    dt,
    *,
    time_constant,
    max_rate,
    innovation_limit,
    minimum,
    maximum,
    valid=None,
    gravity=9.81,
):
    """One guarded, rate-limited batched estimator update."""
    denominator = vertical_acceleration + gravity
    measurement = commanded_thrust * tilt_cosine * gravity / torch.clamp(
        denominator, min=0.25 * gravity
    )
    innovation = torch.clamp(
        measurement - estimate, -innovation_limit, innovation_limit
    )
    alpha = 1.0 - math.exp(-float(dt) / max(float(time_constant), 1e-4))
    delta = torch.clamp(
        alpha * innovation, -float(max_rate) * dt, float(max_rate) * dt
    )
    automatic_gate = (
        torch.isfinite(measurement)
        & torch.isfinite(vertical_acceleration)
        & (denominator > 0.25 * gravity)
        & (tilt_cosine > 0.5)
    )
    if valid is not None:
        automatic_gate &= valid
    return torch.where(
        automatic_gate,
        torch.clamp(estimate + delta, minimum, maximum),
        estimate,
    )


class OnlineHoverThrustEstimator:
    """Scalar estimator with velocity differentiation for ROS deployment."""

    def __init__(
        self,
        initial_hover_thrust,
        *,
        minimum=0.12,
        maximum=0.65,
        time_constant=1.0,
        acceleration_time_constant=0.25,
        max_rate=0.10,
        innovation_limit=0.15,
        max_tilt_deg=35.0,
        max_vertical_speed=3.0,
        max_vertical_acceleration=8.0,
        min_update_thrust=0.12,
        max_update_thrust=0.80,
        gravity=9.81,
    ):
        self.minimum = float(minimum)
        self.maximum = float(maximum)
        self.time_constant = float(time_constant)
        self.acceleration_time_constant = float(acceleration_time_constant)
        self.max_rate = float(max_rate)
        self.innovation_limit = float(innovation_limit)
        self.min_tilt_cosine = math.cos(math.radians(float(max_tilt_deg)))
        self.max_vertical_speed = float(max_vertical_speed)
        self.max_vertical_acceleration = float(max_vertical_acceleration)
        self.min_update_thrust = float(min_update_thrust)
        self.max_update_thrust = float(max_update_thrust)
        self.gravity = float(gravity)
        if not (0.0 < self.minimum < self.maximum <= 1.0):
            raise ValueError("hover estimator limits must satisfy 0 < min < max <= 1")
        self.estimate = float(np.clip(initial_hover_thrust, self.minimum, self.maximum))
        self.filtered_acceleration = 0.0
        self.previous_vertical_velocity = None
        self.last_measurement = self.estimate
        self.last_innovation = 0.0
        self.update_valid = False

    def reset_differentiator(self):
        self.previous_vertical_velocity = None
        self.filtered_acceleration = 0.0
        self.update_valid = False

    def update(self, vertical_velocity, dt, commanded_thrust, tilt_cosine, enabled=True):
        """Update from ENU upward velocity and the last applied command."""
        velocity = float(vertical_velocity)
        dt = float(dt)
        if not np.isfinite(velocity):
            self.reset_differentiator()
            return self.estimate
        if self.previous_vertical_velocity is None:
            self.previous_vertical_velocity = velocity
            self.update_valid = False
            return self.estimate
        if not (1e-4 < dt < 0.5):
            self.previous_vertical_velocity = velocity
            self.update_valid = False
            return self.estimate

        raw_acceleration = (velocity - self.previous_vertical_velocity) / dt
        self.previous_vertical_velocity = velocity
        accel_alpha = 1.0 - math.exp(
            -dt / max(self.acceleration_time_constant, 1e-4)
        )
        self.filtered_acceleration += accel_alpha * (
            raw_acceleration - self.filtered_acceleration
        )
        denominator = self.filtered_acceleration + self.gravity
        measurement = (
            float(commanded_thrust)
            * float(tilt_cosine)
            * self.gravity
            / max(denominator, 0.25 * self.gravity)
        )
        valid = bool(
            enabled
            and np.isfinite(measurement)
            and abs(velocity) <= self.max_vertical_speed
            and abs(self.filtered_acceleration) <= self.max_vertical_acceleration
            and float(tilt_cosine) >= self.min_tilt_cosine
            and self.min_update_thrust <= float(commanded_thrust) <= self.max_update_thrust
            and denominator > 0.25 * self.gravity
        )
        self.last_measurement = measurement
        self.last_innovation = float(
            np.clip(measurement - self.estimate, -self.innovation_limit, self.innovation_limit)
        )
        self.update_valid = valid
        if valid:
            alpha = 1.0 - math.exp(-dt / max(self.time_constant, 1e-4))
            delta = float(
                np.clip(
                    alpha * self.last_innovation,
                    -self.max_rate * dt,
                    self.max_rate * dt,
                )
            )
            self.estimate = float(np.clip(self.estimate + delta, self.minimum, self.maximum))
        return self.estimate
