"""Tests for the reward function logic.

These tests verify the *mathematical structure* of the reward computation
without requiring Orekit or the full dynamics stack.
"""

from __future__ import annotations

import numpy as np

from swa_ask.config import REWARD_PARAMS


def test_survival_bonus_positive() -> None:
    """Survival bonus (reaching max steps) must be positive."""
    assert REWARD_PARAMS["survival_bonus"] > 0


def test_termination_penalty_negative() -> None:
    """Termination penalty (da/fuel failure) must be negative."""
    assert REWARD_PARAMS["termination_penalty"] < 0


def test_reward_decreases_with_da_error() -> None:
    """The exponential da reward must decrease as |da_error| increases."""
    scale = REWARD_PARAMS["da_reward_scale"]
    r_small = np.exp(-(abs(10.0) / scale))
    r_large = np.exp(-(abs(500.0) / scale))
    assert r_small > r_large
    assert 0.0 < r_large < r_small <= 1.0


def test_fuel_penalty_reduces_reward() -> None:
    """Fuel consumption must reduce the total reward."""
    fuel_penalty_scale = REWARD_PARAMS["fuel_penalty_scale"]
    r_a = 0.8
    r_e = 0.8
    fuel_consumed = 0.01
    reward_no_fuel = float(1.0 * r_a + 1.0 * r_e)
    reward_with_fuel = float(1.0 * r_a + 1.0 * r_e - fuel_penalty_scale * fuel_consumed)
    assert reward_with_fuel < reward_no_fuel


def test_termination_thresholds() -> None:
    """Termination thresholds must be positive."""
    assert REWARD_PARAMS["termination_da_threshold"] > 0
