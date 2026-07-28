# FLARE policy through MAVROS (ROS 1)

The refactored policy outputs normalized collective thrust and an absolute
desired attitude quaternion at 100 Hz. This node publishes
`mavros_msgs/AttitudeTarget` on `/mavros/setpoint_raw/attitude`; PX4's native
multicopter attitude and rate controllers remain in the loop.

The policy/action contract is `px4_attitude_v1`:

```text
decoded policy setpoint = [u, q_d.w, q_d.x, q_d.y, q_d.z]
u                         normalized collective thrust in [0, 1]
q_d                       body-to-world quaternion, Hamilton wxyz
PX4 uORB equivalent       q_d, thrust_body=[0, 0, -u]
ROS/MAVROS message        orientation fields xyzw, positive scalar thrust=u
```

Training and ROS use ENU/FLU at the policy boundary. MAVROS performs the
ENU/FLU to PX4 NED/FRD conversion. Do not convert the quaternion to NED/FRD a
second time in this node.

## Required state

- `/mavros/local_position/odom`: vehicle pose from PX4/MAVROS.
- `/payload/odom`: measured payload position. The node estimates its world-frame
  velocity from successive positions, so this topic should be stable and at
  least 50 Hz. Motion capture or an external vision estimator is normally used.
- `/flare/waypoints`: optional `nav_msgs/Path`; each pose position is a desired
  payload position and its quaternion supplies desired ENU yaw. An all-zero
  quaternion means hold the vehicle yaw captured when RL is enabled. YAML
  entries may be `[x,y,z]` (hold) or `[x,y,z,yaw_deg]`.

Both odometry inputs and all waypoints must use one ENU world frame. Set
`world_frame` to the exact common `header.frame_id`. Do not feed NED payload
coordinates to this node.

Samples containing NaN/Inf, positions beyond `max_abs_position`, or payload
jumps faster than `max_payload_speed` are rejected. Repeated rejection indicates
an invalid/uninitialised upstream tracker and inhibits Offboard output; increasing
these limits is not a substitute for fixing that input.

## Start

Use the same Python environment that contains PyTorch, ROS 1 `rospy`, and
`mavros_msgs`. The Python entry point automatically loads
`deployment/mavros_rl.yaml`; model paths in that file may be relative to the
YAML itself. Start it directly:

```bash
source /opt/ros/noetic/setup.bash
conda activate flare
python3 /absolute/path/to/Flare/deployment/mavros_rl_node.py
```

To use another file:

```bash
python3 /absolute/path/to/Flare/deployment/mavros_rl_node.py \
  --config /absolute/path/to/my_mavros_rl.yaml
```

Private ROS parameters, when explicitly set, override values loaded from the
YAML. A separate `rosparam load` step is no longer required.

The node includes a Noetic/Conda compatibility fallback for the apt-provided
`rospkg`. Installing `rospkg` directly into the Conda environment is cleaner if
you maintain that environment yourself. Do not prepend all of
`/usr/lib/python3/dist-packages` to `PYTHONPATH`: Noetic's system NumPy can then
shadow the NumPy required by this PyTorch environment.

Check input age, observation values, decoded setpoints, and raw actor outputs
before permitting output:

```bash
rostopic hz /mavros/local_position/odom /payload/odom
rostopic echo /flare_mavros_policy/observation
rostopic echo /flare_mavros_policy/action
rostopic echo /flare_mavros_policy/raw_action
```

`enable_on_start: true` starts policy inference automatically once vehicle
odometry, payload odometry and at least one waypoint are valid. The node then
pre-streams attitude/thrust setpoints so PX4 will permit a manual transition to
OFFBOARD. Outside OFFBOARD, PX4 does not apply these setpoints; after checking
the topics above, arm and switch to OFFBOARD using your normal supervised
procedure. The node never arms the vehicle and never changes flight mode.

Publishing stops on a state timeout or invalid input, so PX4's Offboard-loss
parameters must be set and tested before real flight. Disable policy output
before intentionally ending a run:

```bash
rostopic pub -1 /flare/enable std_msgs/Bool "data: false"
```

## Checkpoint compatibility

The current yaw-command policy is schema v4: `56 observations -> 5 actions`.
Schema v3 `54 -> 5` checkpoints remain loadable for their original fixed-zero-
yaw behavior, but cannot track waypoint yaw. Schema v1/v2 and the original
`26 -> 4` body-rate checkpoints cannot be treated as v4 policies. Train a new
schema-v4 policy and keep its `model_*.pt` together with the
`cfgs.pkl` produced by that exact run. The node checks the schema, action
interface, observation/action dimensions, action-history length and weight
shapes, and fails closed on an incompatible checkpoint.

The 56 actor inputs are current payload-waypoint error (3), measurable cable
vector from vehicle to payload (3), payload world velocity (3), vehicle
rotation matrix (9), previous decoded setpoint `[u,q_wxyz]` (5), cable angle
and angular rate (4), vehicle world velocity (3), vehicle body rates (3), the
online hover-thrust center (1), `sin/cos` of wrapped commanded yaw error (2),
and four raw-action history entries (20). The
history covers the randomized actuator delay without exposing simulator-only
truth. Domain-randomized mass, motor and latency parameters remain critic-only.

## Calibration and test order

The default thrust and tilt guards are deliberately conservative. The actor's
raw output is decoded identically in training and deployment:

```text
schema1 u = lerp(training_min_thrust, training_max_thrust,
                 0.5 * (clip(raw[0], -1, 1) + 1))
schema2/3 x = clip(raw[0], -1, 1)
        u = hover + 0.5*(max-min)*x                 for |x| <= 0.5
        u = monotonic linear connection to min/max for the outer quarters
q_d     = canonicalize(normalize([raw[1] + identity_bias, raw[2:5]]))
q_d     = project_tilt_cone(q_d, policy_max_tilt_angle_deg)
PX4     = q_d_wxyz, thrust_body=[0, 0, -u]
```

`policy_max_tilt_angle_deg` is an active projection, while
`max_tilt_angle_deg` is an independent fail-closed validation guard. Keep the
YAML `hover_thrust` reasonably calibrated for takeoff (the same physical
meaning as PX4 `MPC_THR_HOVER`); it is the estimator's initial value, not a
fixed center. Once the vehicle is armed in OFFBOARD, the node combines the
last actually sent collective thrust, vehicle tilt, and filtered vertical
acceleration to update the effective hover thrust. Updates freeze outside
OFFBOARD, at excessive tilt/speed/acceleration, and near configured thrust
limits. Raw thrust zero is decoded around the current estimate. Keep the
deployment projection at or below the guard. Newly trained policies use the
same projection in Genesis and receive desired-tilt and thrust-saturation
penalties; old checkpoints may be projected for diagnostics but should be
retrained before flight.

Set MAVROS `/mavros/setpoint_raw/thrust_scaling` to `1.0`; that is separate from
this node's optional `thrust_scale`. PX4 thrust normalization, propulsion
strength, total real mass, and battery sag will not exactly match Genesis.
Determine `thrust_scale`, `thrust_offset`, and the guards in this order:
software-in-the-loop, hardware with propellers removed, tethered hover with a
manual takeover, then a small single waypoint.

In SITL, `AttitudeTarget.type_mask` must be `7` (ignore all three body-rate
fields while using attitude), its quaternion norm must be one, body rates must
be zero, and thrust must remain in `[0,1]`. In the PX4 shell:

```text
listener vehicle_attitude_setpoint 5
```

should show the commanded `q_d` and `thrust_body=[0,0,-u]`.

Estimator telemetry is published on `~hover_thrust_estimate` as
`[policy_center, physical_hover_estimate, filtered_vertical_acceleration,
clipped_innovation, update_valid]`. Monitor it before increasing tilt or
waypoint limits. `nav_msgs/Odometry.twist` is expressed in `child_frame_id`;
MAVROS `/mavros/local_position/odom` normally uses `base_link`, so the shipped
configuration uses `vehicle_velocity_frame: body` and rotates linear velocity
to world ENU while retaining angular velocity as body rates. A custom
world-frame producer must explicitly set both `vehicle_velocity_frame: world`
and `child_frame_id` to `world_frame`; inconsistent or missing frame IDs are
rejected.

The checkpoint and `cfgs.pkl` must come from the same training run. If the actor
was trained with a different observation ordering, do not use this node until
`_build_observation()` is updated to match it exactly.

For schema v3/v4, keep `control_rate` at 100 Hz unless a separately evaluated
deployment configuration proves that a lower rate is acceptable. The policy's
action-history timing and the training latency range are expressed at 100 Hz.
Both odometry messages and every incoming waypoint `Path` must declare the
configured `world_frame` (`map` by default); waypoint poses with a non-empty,
different frame are rejected rather than silently interpreted as ENU/map.
