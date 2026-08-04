"""Core environment for SWA-ASK station-keeping.

Inherits from OrbitZoo and defines:
  * Observations  — 9-dim base + optional space-weather channels
  * Rewards       — exponential proximity reward with fuel penalty
  * Termination   — da / de / fuel / max-steps conditions
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Ensure the parent ``orbit_zoo_sb3/src`` tree is importable.
# This file lives at  swa_ask/envs/core_env.py  → parents[5] = orbit_zoo_sb3/src
# ---------------------------------------------------------------------------
_ORBITZOO_SRC_DIR = Path(__file__).resolve().parents[5]
if str(_ORBITZOO_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_ORBITZOO_SRC_DIR))

from env import OrbitZoo  # noqa: E402

from swa_ask.config import (
    AP_NORM,
    DENSITY_NORM,
    F107_NORM,
    FUEL_CAPACITY_KG,
    REWARD_PARAMS,
    SEMI_MAJOR_AXIS_NORM,
)

logger = logging.getLogger(__name__)


class HerreraEnv(OrbitZoo):
    """OrbitZoo-based environment with space-weather observations.

    Parameters
    ----------
    weather_obs_mode : str
        One of ``Baseline``, ``A``, ``F``, ``D``.
    max_steps : int
        Maximum physical steps before forced termination.
    """

    def __init__(
        self,
        weather_obs_mode: str = "Baseline",
        max_steps: int = 800,
        **kwargs: Any,
    ) -> None:
        from org.orekit.models.earth.atmosphere import (
            NRLMSISE00,
            data as atmosphere_data,
        )
        from org.orekit.bodies import CelestialBodyFactory, OneAxisEllipsoid
        from dynamics.constants import EARTH_RADIUS, EARTH_FLATTENING, ITRF

        self.weather_obs_mode = weather_obs_mode.upper()
        self.max_steps = max_steps

        self.weather_data = atmosphere_data.CssiSpaceWeatherData(
            atmosphere_data.CssiSpaceWeatherData.DEFAULT_SUPPORTED_NAMES
        )
        self.earth = OneAxisEllipsoid(EARTH_RADIUS, EARTH_FLATTENING, ITRF)
        self.sun = CelestialBodyFactory.getSun()
        self.atmosphere = NRLMSISE00(self.weather_data, self.sun, self.earth).withSwitch(9, -1)

        super().__init__(**kwargs)

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------
    def reset(self, seed: int | None = None) -> dict[str, list[float]]:
        super().reset(seed)
        self.step_counter = 0

        self.target_da_m = 0.0
        self.target_de = 0.0
        self.max_thrust_mag = 1.0

        self.initial_kep: dict[str, np.ndarray] = {}
        self.last_fuel: dict[str, float] = {}
        self.last_da: dict[str, float] = {}
        self.last_de: dict[str, float] = {}

        for spacecraft in self.dynamics.spacecrafts:
            self.initial_kep[spacecraft.name] = np.array(
                spacecraft.get_mean_keplerian_elements()
            )
            self.last_fuel[spacecraft.name] = spacecraft.get_fuel()
            self.last_da[spacecraft.name] = 0.0
            self.last_de[spacecraft.name] = 0.0

        return self.observations()

    # ------------------------------------------------------------------
    # Observations
    # ------------------------------------------------------------------
    def observations(self) -> dict[str, list[float]]:
        observations: dict[str, list[float]] = {}

        date = self.dynamics.current_epoch
        f107 = self.weather_data.getDailyFlux(date)
        ap_array = self.weather_data.getAp(date)
        ap = ap_array[1] if hasattr(ap_array, "__getitem__") else ap_array

        f107_norm = f107 / F107_NORM
        ap_norm = ap / AP_NORM

        for spacecraft in self.dynamics.spacecrafts:
            agent = spacecraft.name

            state = spacecraft.current_state
            pos_vec = state.getPVCoordinates().getPosition()
            frame = state.getFrame()
            density = self.atmosphere.getDensity(date, pos_vec, frame)
            density_norm = density * DENSITY_NORM
            kep = spacecraft.get_mean_keplerian_elements()
            a, e, inc, pa, raan, v = kep
            f_norm = float(v) % (2.0 * np.pi) / (2.0 * np.pi)
            a0, e0, inc0, pa0, raan0, v0 = self.initial_kep[agent]

            da_norm = (a - a0) / 1000.0
            de_norm = (e - e0) / 0.001

            a_norm = a / SEMI_MAJOR_AXIS_NORM
            inc_norm = inc / np.pi
            pa_norm = pa / (2 * np.pi)
            raan_norm = raan / (2 * np.pi)

            fuel_remaining_norm = float(spacecraft.get_fuel() / FUEL_CAPACITY_KG)

            obs = [
                float(a_norm),
                float(e),
                float(inc_norm),
                float(pa_norm),
                float(raan_norm),
                float(f_norm),
                float(da_norm),
                float(de_norm),
                float(fuel_remaining_norm),
            ]

            noise_std = 0.05
            if self.weather_obs_mode != "BASELINE":
                if "A" in self.weather_obs_mode:
                    ap_noisy = float(ap_norm * (1.0 + np.random.normal(0, noise_std)))
                    obs.append(ap_noisy)
                if "F" in self.weather_obs_mode:
                    f107_noisy = float(f107_norm * (1.0 + np.random.normal(0, noise_std)))
                    obs.append(f107_noisy)
                if "D" in self.weather_obs_mode:
                    density_noisy = float(density_norm * (1.0 + np.random.normal(0, noise_std)))
                    obs.append(density_noisy)

            observations[agent] = obs

        return observations

    # ------------------------------------------------------------------
    # Rewards & termination
    # ------------------------------------------------------------------
    def rewards(
        self,
        actions: dict,
        observations: Any,
        running_agents: list[str],
    ) -> tuple[dict[str, float], dict[str, bool]]:
        rewards: dict[str, float] = {}
        terminations: dict[str, bool] = {}

        for spacecraft in self.dynamics.spacecrafts:
            agent = spacecraft.name
            if agent not in running_agents:
                continue

            kep = spacecraft.get_mean_keplerian_elements()
            a, e, inc, pa, raan, v = kep

            a0, e0 = self.initial_kep[agent][:2]

            da = a - a0
            de = e - e0

            current_fuel = spacecraft.get_fuel()
            fuel_consumed_this_step = self.last_fuel[agent] - current_fuel
            self.last_fuel[agent] = current_fuel

            has_fuel_flag = spacecraft.has_fuel()

            cond_a = bool(abs(da) > REWARD_PARAMS["termination_da_threshold"])
            cond_e = bool(abs(de) > REWARD_PARAMS["termination_de_threshold"])
            cond_fuel = bool(not has_fuel_flag)
            cond_steps = bool(self.step_counter > self.max_steps)

            termination = bool(cond_a or cond_e or cond_fuel or cond_steps)

            if termination:
                logger.info(
                    "Termination | Steps: %d | da: %.1fm | de: %.5f | "
                    "Fuel empty: %s | Max steps: %s",
                    self.step_counter,
                    da,
                    de,
                    cond_fuel,
                    cond_steps,
                )
                if cond_steps:
                    reward = REWARD_PARAMS["survival_bonus"]
                else:
                    reward = REWARD_PARAMS["termination_penalty"]
            else:
                da_error = da - self.target_da_m
                de_error = de - self.target_de

                r_a = np.exp(-(abs(da_error) / REWARD_PARAMS["da_reward_scale"]))
                r_e = np.exp(-(abs(de_error) / REWARD_PARAMS["de_reward_scale"]))

                fuel_penalty = REWARD_PARAMS["fuel_penalty_scale"] * float(
                    fuel_consumed_this_step
                )

                reward = float(1.0 * r_a + 1.0 * r_e - fuel_penalty)

            self.last_da[agent] = da
            self.last_de[agent] = de

            rewards[agent] = float(reward)
            terminations[agent] = termination

        return rewards, terminations
