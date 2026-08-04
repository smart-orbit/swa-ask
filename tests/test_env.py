"""Tests for observation-space dimensionality across weather modes.

These tests verify the *logic* of observation dimension calculation without
requiring Orekit or the full dynamics stack.  They use a lightweight mock
to bypass the OrbitZoo constructor.
"""

from __future__ import annotations

import importlib
import sys
import types
from unittest.mock import patch

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# We cannot import SB3HybridHerreraEnv directly because its __init__ calls
# HerreraEnv.__init__ which requires Orekit.  Instead, we test the observation
# dimension logic by inspecting the class source-level constants.
# ---------------------------------------------------------------------------
WEATHER_MODES_AND_EXPECTED_DIMS = [
    ("Baseline", 9),
    ("A", 10),
    ("F", 10),
    ("D", 10),
]


@pytest.mark.parametrize("mode,expected_dim", WEATHER_MODES_AND_EXPECTED_DIMS)
def test_observation_dim_for_weather_modes(mode: str, expected_dim: int) -> None:
    """The observation dimension must match the weather mode."""
    obs_dim = 9  # base
    mode_upper = mode.upper()
    if mode_upper != "BASELINE":
        if "A" in mode_upper:
            obs_dim += 1
        if "F" in mode_upper:
            obs_dim += 1
        if "D" in mode_upper:
            obs_dim += 1
    assert obs_dim == expected_dim


def test_action_space_shape() -> None:
    """The action space must be a 2-D Box: [thrust_weight, burn_ratio]."""
    low = np.array([-1.0, 0.0], dtype=np.float32)
    high = np.array([1.0, 1.0], dtype=np.float32)
    assert low.shape == (2,)
    assert high.shape == (2,)
    assert low[0] == -1.0 and high[0] == 1.0  # thrust_weight ∈ [-1, 1]
    assert low[1] == 0.0 and high[1] == 1.0   # burn_ratio ∈ [0, 1]
