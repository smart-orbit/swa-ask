"""SB3 / Gymnasium-compatible wrapper around :class:`HerreraEnv`.

Implements a *hybrid* action scheme (burn + coast) and a date-switching
mechanism that cycles through space-weather event dates during training
and evaluation.
"""

from __future__ import annotations

import logging
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from swa_ask.config import (
    DECISION_INTERVAL_S,
    ENV_PARAMS,
    FUEL_CAPACITY_KG,
    SPACECRAFTS,
)
from swa_ask.envs.core_env import HerreraEnv
from swa_ask.envs.utils import load_date_config

logger = logging.getLogger(__name__)

# Default data directory:  swa_ask/envs/ → parents[2] = project root
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_TRAIN_CONFIG = str(_PROJECT_ROOT / "data" / "date_config_train.txt")


class SB3HybridHerreraEnv(gym.Env):
    """Gymnasium environment with hybrid burn/coast action and date switching.

    Action space
    ------------
    ``Box([-1, 0], [1, 1])`` where:
      * ``action[0]`` — thrust weight ∈ [-1, 1]
      * ``action[1]`` — burn ratio  ∈ [0, 1]
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        step_size: float = 60.0,
        date_config_path: str | None = None,
        date_switch_every_episodes: int = 10,
        date_hour_utc: int = 12,
        weather_obs_mode: str = "Baseline",
    ) -> None:
        super().__init__()
        self.agent_name = "agent_1"
        self.step_size = step_size
        self.decision_interval_s = DECISION_INTERVAL_S
        self.max_burn_duration = 3.0 * step_size
        self.max_thrust_mag = 1.0
        self._last_physical_step_trace: list[dict] = []
        self.weather_obs_mode = weather_obs_mode.upper()

        self.date_config_path = date_config_path or _DEFAULT_TRAIN_CONFIG
        self.date_switch_every_episodes = max(1, int(date_switch_every_episodes))
        self.date_hour_utc = int(date_hour_utc)
        self.date_config_list = (
            load_date_config(self.date_config_path) if self.date_config_path else []
        )
        if self.date_config_path and not self.date_config_list:
            logger.warning("[DateSwitch] No valid dates loaded; using default initial_epoch.")
        self.reset_counter = 0

        self.core_env = HerreraEnv(
            step_size=step_size,
            spacecrafts=SPACECRAFTS,
            render=False,
            weather_obs_mode=weather_obs_mode,
            max_steps=ENV_PARAMS["max_steps"],
        )

        self.action_space = spaces.Box(
            low=np.array([-1.0, 0.0], dtype=np.float32),
            high=np.array([1.0, 1.0], dtype=np.float32),
            shape=(2,),
            dtype=np.float32,
        )

        obs_dim = 9
        if self.weather_obs_mode != "BASELINE":
            if "A" in self.weather_obs_mode:
                obs_dim += 1
            if "F" in self.weather_obs_mode:
                obs_dim += 1
            if "D" in self.weather_obs_mode:
                obs_dim += 1

        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(obs_dim,),
            dtype=np.float64,
        )
        logger.info(
            "[WeatherObsMode] Mode: %s | Observation dim: %d",
            self.weather_obs_mode,
            obs_dim,
        )

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            np.random.seed(seed)

        if self.date_config_list:
            date_index = (
                self.reset_counter // self.date_switch_every_episodes
            ) % len(self.date_config_list)
            year, month, day = self.date_config_list[date_index]

            from org.orekit.time import AbsoluteDate, TimeScalesFactory

            new_date = AbsoluteDate(
                year, month, day, 0, 0, 0.0, TimeScalesFactory.getUTC()
            )
            self.core_env.dynamics.initial_epoch = new_date
            for spacecraft in self.core_env.dynamics.spacecrafts:
                if hasattr(spacecraft, "initial_epoch"):
                    spacecraft.initial_epoch = new_date
                if hasattr(spacecraft, "initial_date"):
                    spacecraft.initial_date = new_date

            if self.reset_counter % self.date_switch_every_episodes == 0:
                logger.info(
                    "[DateSwitch] env episode %d: %04d-%02d-%02d %02d:00:00 UTC",
                    self.reset_counter + 1,
                    year,
                    month,
                    day,
                    self.date_hour_utc,
                )

        self.core_env.reset(seed=seed)
        self._last_physical_step_trace = []

        for spacecraft in self.core_env.dynamics.spacecrafts:
            spacecraft_name = spacecraft.name
            spacecraft_init_epoch = getattr(spacecraft, "initial_epoch", None)
            spacecraft_init_date = getattr(spacecraft, "initial_date", None)
            init_time = (
                spacecraft_init_epoch
                if spacecraft_init_epoch is not None
                else spacecraft_init_date
            )
            init_kep = self.core_env.initial_kep.get(spacecraft_name)
            init_fuel = self.core_env.last_fuel.get(spacecraft_name)
            if init_kep is not None:
                a0, e0, inc0, pa0, raan0, v0 = init_kep
                logger.debug(
                    "[InitData] ep %d | %s | epoch=%s | "
                    "a0=%.3f, e0=%.8f, i0=%.8f, pa0=%.8f, raan0=%.8f, v0=%.8f | fuel0=%.6f",
                    self.reset_counter + 1,
                    spacecraft_name,
                    init_time,
                    a0,
                    e0,
                    inc0,
                    pa0,
                    raan0,
                    v0,
                    float(init_fuel),
                )

        self.reset_counter += 1
        return self._get_policy_obs(), {}

    # ------------------------------------------------------------------
    # Step
    # ------------------------------------------------------------------
    def step(self, action):
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        self._last_physical_step_trace = []

        thrust_weight = float(np.clip(action[0], -1.0, 1.0))
        burn_ratio = float(np.clip(action[1], 0.0, 1.0))
        burn_duration = burn_ratio * self.max_burn_duration
        thrust_rsw = np.array(
            [0.0, self.max_thrust_mag * thrust_weight, 0.0], dtype=np.float32
        )

        logger.debug(
            "[Action] thrust_weight: %.4f | burn_ratio: %.4f | burn_duration: %.2fs",
            thrust_weight,
            burn_ratio,
            burn_duration,
        )

        cumulative_reward = 0.0
        terminated = False
        burn_steps_taken = 0
        coast_duration = max(0.0, float(self.decision_interval_s - burn_duration))

        if abs(thrust_weight) > 1e-6 and burn_duration > 1e-3:
            reward, terminated = self._simulate_one_step(
                thrust_rsw, step_size=burn_duration
            )
            cumulative_reward += reward
            burn_steps_taken = 1

        if not terminated and coast_duration > 1e-9:
            reward, terminated = self._simulate_one_step(
                np.zeros(3, dtype=np.float32), step_size=coast_duration
            )
            cumulative_reward += reward

        obs = self._get_policy_obs()
        da_val = float(obs[6]) * 1000.0
        de_val = float(obs[7]) * 0.001

        info = {
            "did_thrust": float(burn_steps_taken > 0),
            "thrust_norm": float(np.linalg.norm(thrust_rsw)),
            "thrust_cmd": float(thrust_weight),
            "burn_ratio": float(burn_ratio),
            "burn_duration_target": float(burn_duration),
            "burn_duration_done": float(burn_duration) if burn_steps_taken > 0 else 0.0,
            "da": da_val,
            "da_target": float(self.core_env.target_da_m),
            "da_error": float(da_val - self.core_env.target_da_m),
            "de": de_val,
            "de_target": float(self.core_env.target_de),
            "de_error": float(de_val - self.core_env.target_de),
        }
        return obs, float(cumulative_reward), terminated, False, info

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _simulate_one_step(
        self, thrust: np.ndarray, step_size: float | None = None
    ) -> tuple[float, bool]:
        if step_size is None:
            step_size = self.step_size
        self.core_env.step_counter += int(
            np.round(float(step_size) / float(self.step_size))
        )
        self.core_env.step(step_size=step_size, actions={self.agent_name: thrust})
        rewards, terminations = self.core_env.rewards(
            actions={self.agent_name: thrust},
            observations=None,
            running_agents=[self.agent_name],
        )
        reward = float(rewards[self.agent_name])
        terminated = bool(terminations[self.agent_name])
        self._last_physical_step_trace.append(
            self._build_physical_step_snapshot(reward, terminated, thrust, step_size)
        )
        return reward, terminated

    def _get_policy_obs(self) -> np.ndarray:
        return np.asarray(
            self.core_env.observations()[self.agent_name], dtype=np.float64
        )

    def _build_physical_step_snapshot(
        self, reward: float, terminated: bool, thrust: np.ndarray, step_size: float
    ) -> dict:
        spacecraft = next(
            s for s in self.core_env.dynamics.spacecrafts if s.name == self.agent_name
        )
        kep = spacecraft.get_mean_keplerian_elements()
        a_m = float(kep[0])
        e_val = float(kep[1])
        i_val = float(kep[2])
        pa_val = float(kep[3])
        raan_val = float(kep[4])

        initial_kep = self.core_env.initial_kep.get(spacecraft.name)
        if initial_kep is not None:
            a0, e0, i0 = (
                float(initial_kep[0]),
                float(initial_kep[1]),
                float(initial_kep[2]),
            )
        else:
            a0, e0, i0 = a_m, e_val, i_val

        da_m = a_m - a0
        de_val = e_val - e0
        dinc_val = i_val - i0
        fuel_kg = float(spacecraft.get_fuel())
        thrust_norm = float(np.linalg.norm(thrust))

        return {
            "sim_time": str(self.core_env.dynamics.current_epoch),
            "physical_steps_total": float(self.core_env.step_counter),
            "step_size_s": float(step_size),
            "reward": float(reward),
            "done": bool(terminated),
            "a_m": a_m,
            "a_km": a_m / 1000.0,
            "e": e_val,
            "i_rad": i_val,
            "i_deg": float(np.degrees(i_val)),
            "pa_rad": pa_val,
            "raan_rad": raan_val,
            "da_m": float(da_m),
            "de": float(de_val),
            "dinc_rad": float(dinc_val),
            "dinc_deg": float(np.degrees(dinc_val)),
            "fuel_kg": fuel_kg,
            "fuel_remaining_norm": fuel_kg / FUEL_CAPACITY_KG,
            "did_thrust": float(thrust_norm > 1e-9),
            "thrust_norm": thrust_norm,
        }
