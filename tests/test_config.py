"""Tests for configuration constants and structure."""

from __future__ import annotations

from swa_ask.config import (
    ENV_PARAMS,
    ORBIT_ALTITUDE_M,
    ORBIT_VELOCITY_M_S,
    REWARD_PARAMS,
    SAC_PARAMS,
    SPACECRAFTS,
    TRAINING_CONFIG,
)


def test_spacecrafts_structure() -> None:
    """Each spacecraft dict must have all required keys."""
    required_keys = {
        "name",
        "initial_state",
        "initial_fuel_mass",
        "dry_mass",
        "isp",
        "radius",
        "drag_coef",
        "forces",
    }
    for sc in SPACECRAFTS:
        assert required_keys.issubset(sc.keys()), f"Missing keys in {sc['name']}"
        assert len(sc["initial_state"]) == 6, "initial_state must be 6-element [x,y,z,vx,vy,vz]"


def test_orbit_parameters() -> None:
    """Orbit altitude must be above Earth surface and velocity positive."""
    assert ORBIT_ALTITUDE_M > 6_371_000, "Orbit altitude is below Earth radius"
    assert ORBIT_VELOCITY_M_S > 0, "Orbit velocity must be positive"


def test_env_params_ranges() -> None:
    """Environment parameters must be positive and sensible."""
    assert ENV_PARAMS["step_size"] > 0
    assert ENV_PARAMS["max_steps"] > 0
    assert ENV_PARAMS["max_thrust_mag"] > 0


def test_reward_params_ranges() -> None:
    """Reward parameters must have correct signs."""
    assert REWARD_PARAMS["survival_bonus"] > 0
    assert REWARD_PARAMS["termination_penalty"] < 0
    assert REWARD_PARAMS["da_reward_scale"] > 0
    assert REWARD_PARAMS["fuel_penalty_scale"] > 0


def test_sac_params_structure() -> None:
    """SAC hyper-parameters must have required keys."""
    required_keys = {
        "learning_rate",
        "batch_size",
        "buffer_size",
        "learning_starts",
        "gamma",
        "tau",
        "policy_kwargs",
    }
    assert required_keys.issubset(SAC_PARAMS.keys())
    assert SAC_PARAMS["gamma"] <= 1.0
    assert SAC_PARAMS["tau"] <= 1.0
    assert "net_arch" in SAC_PARAMS["policy_kwargs"]


def test_training_config_structure() -> None:
    """Training config must have required keys."""
    required_keys = {"total_timesteps", "n_envs", "checkpoint_freq"}
    assert required_keys.issubset(TRAINING_CONFIG.keys())
    assert TRAINING_CONFIG["total_timesteps"] > 0
    assert TRAINING_CONFIG["n_envs"] >= 1
