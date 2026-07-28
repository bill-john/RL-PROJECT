"""Single source of truth for deployable FLARE policy contracts."""


POLICY_CONTRACT = {
    "action_interface": "px4_attitude_v1",
    "policy_schema_version": 4,
    "policy_control_rate_hz": 100.0,
    "quaternion_order": "wxyz",
    "world_body_frames": "ENU_FLU",
    "thrust_action_mapping": "hover_centered",
    "num_actions": 5,
    "policy_action_history_steps": 4,
    "simulate_action_latency": True,
    "num_obs": 56,
    "num_privileged_obs": 67,
}

# Keep completed schema-v3 runs evaluable and deployable. New training always
# uses POLICY_CONTRACT (v4); there is intentionally no checkpoint migration
# because adding a yaw command changes the actor input semantics and weights.
LEGACY_POLICY_CONTRACTS = {
    3: {
        **POLICY_CONTRACT,
        "policy_schema_version": 3,
        "num_obs": 54,
        "num_privileged_obs": 65,
    }
}

_OBSERVATION_KEYS = {"num_obs", "num_privileged_obs"}
_INTEGER_KEYS = {
    "policy_schema_version",
    "num_actions",
    "policy_action_history_steps",
    "num_obs",
    "num_privileged_obs",
}


def validate_policy_contract(env_cfg, obs_cfg):
    """Reject shape-compatible configurations with different semantics."""
    try:
        version = int(env_cfg.get("policy_schema_version"))
    except (TypeError, ValueError):
        version = None
    expected_contract = (
        POLICY_CONTRACT
        if version == POLICY_CONTRACT["policy_schema_version"]
        else LEGACY_POLICY_CONTRACTS.get(version)
    )
    if expected_contract is None:
        raise ValueError(f"unsupported policy_schema_version={version!r}")
    actual = {
        key: (obs_cfg if key in _OBSERVATION_KEYS else env_cfg).get(key)
        for key in expected_contract
    }
    mismatches = []
    for key, expected in expected_contract.items():
        value = actual[key]
        if key in _INTEGER_KEYS:
            try:
                value = int(value)
            except (TypeError, ValueError):
                pass
        if value != expected:
            mismatches.append(f"{key}={value!r} (expected {expected!r})")
    if mismatches:
        raise ValueError("incompatible policy contract: " + ", ".join(mismatches))
