"""SAC training entry point for SWA-ASK.

Usage (as a script)::

    python -m swa_ask.train --weather-obs-mode A --total-timesteps 500000

Or programmatically::

    from swa_ask.train import train_sb3_sac
    model = train_sb3_sac(weather_obs_mode="A")
"""

from __future__ import annotations

import argparse
import importlib.util
import logging
from pathlib import Path
from typing import Callable

import gymnasium as gym
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import (
    BaseCallback,
    CallbackList,
    CheckpointCallback,
)
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import DummyVecEnv

from swa_ask.callbacks import TensorboardInfoCallback
from swa_ask.config import SAC_PARAMS, TRAINING_CONFIG
from swa_ask.envs import SB3HybridHerreraEnv

logger = logging.getLogger(__name__)

# Project root:  swa_ask/train.py → parents[1]
_PROJECT_ROOT = Path(__file__).resolve().parents[1]


def make_env(
    rank: int,
    seed: int = 42,
    weather_obs_mode: str = "Baseline",
    date_config_path: str | None = None,
    date_switch_every_episodes: int = 10,
) -> Callable[[], gym.Env]:
    """Return a thunk that constructs a monitored environment instance."""

    def _init() -> gym.Env:
        env = SB3HybridHerreraEnv(
            step_size=60.0,
            weather_obs_mode=weather_obs_mode,
            date_config_path=date_config_path,
            date_switch_every_episodes=date_switch_every_episodes,
        )
        env = Monitor(env)
        env.reset(seed=seed + rank)
        return env

    set_random_seed(seed)
    return _init


def train_sb3_sac(
    total_timesteps: int = 300_000,
    model_path: str = "model/sb3_herrera_hybrid_sac",
    tensorboard_log: str = "tensorboard",
    tb_log_name: str = "herrera_hybrid_sac",
    callback: BaseCallback | None = None,
    progress_bar: bool | None = None,
    n_envs: int = 4,
    resume_from: str | None = None,
    weather_obs_mode: str = "Baseline",
    mode_suffix: str = "baseline",
    date_config_path: str | None = None,
    date_switch_every_episodes: int = 10,
) -> SAC:
    """Train a SAC model and return it.

    Parameters
    ----------
    total_timesteps : int
        Total number of environment interactions.
    model_path : str
        Where to save the final model (without ``.zip``).
    tensorboard_log : str
        Directory for TensorBoard logs.
    tb_log_name : str
        Run name shown in TensorBoard.
    callback : BaseCallback or None
        Custom callback; defaults to :class:`TensorboardInfoCallback`.
    progress_bar : bool or None
        Show tqdm progress bar; ``None`` = auto-detect.
    n_envs : int
        Number of environments.
    resume_from : str or None
        Path to a checkpoint ``.zip`` to resume from.
    weather_obs_mode : str
        One of ``Baseline``, ``A``, ``F``, ``D``.
    mode_suffix : str
        Suffix for checkpoint directory naming.
    date_config_path : str or None
        Path to date config CSV; ``None`` uses the default.
    date_switch_every_episodes : int
        Switch space-weather date every N episodes.
    """
    env = DummyVecEnv(
        [
            make_env(
                i,
                weather_obs_mode=weather_obs_mode,
                date_config_path=date_config_path,
                date_switch_every_episodes=date_switch_every_episodes,
            )
            for i in range(n_envs)
        ]
    )

    policy_kwargs = {
        "net_arch": SAC_PARAMS["policy_kwargs"]["net_arch"],
    }
    if SAC_PARAMS["policy_kwargs"]["activation_fn"] is not None:
        import torch as th

        activation_fn_name = SAC_PARAMS["policy_kwargs"]["activation_fn"]
        if activation_fn_name == "tanh":
            policy_kwargs["activation_fn"] = th.nn.Tanh
        elif activation_fn_name == "relu":
            policy_kwargs["activation_fn"] = th.nn.ReLU
        elif activation_fn_name == "elu":
            policy_kwargs["activation_fn"] = th.nn.ELU
        else:
            policy_kwargs["activation_fn"] = activation_fn_name

    if callback is None:
        callback = TensorboardInfoCallback()

    checkpoint_callback = CheckpointCallback(
        save_freq=TRAINING_CONFIG["checkpoint_freq"],
        save_path=str(_PROJECT_ROOT / "model" / f"checkpoints_{mode_suffix}"),
        name_prefix=f"herrera_sac_model_{mode_suffix}",
    )

    callback_list = CallbackList([callback, checkpoint_callback])

    Path(tensorboard_log).mkdir(parents=True, exist_ok=True)

    if progress_bar is None:
        progress_bar = (
            importlib.util.find_spec("tqdm") is not None
            and importlib.util.find_spec("rich") is not None
        )

    if resume_from is not None:
        checkpoint_path = Path(resume_from)
        if checkpoint_path.exists():
            logger.info("Resuming from %s", resume_from)
            model = SAC.load(resume_from, env=env, tensorboard_log=tensorboard_log)
        else:
            raise FileNotFoundError(f"Checkpoint not found at {resume_from}")
    else:
        logger.info("Creating new SAC model")
        model = SAC(
            policy="MlpPolicy",
            env=env,
            learning_rate=SAC_PARAMS["learning_rate"],
            batch_size=SAC_PARAMS["batch_size"],
            buffer_size=SAC_PARAMS["buffer_size"],
            learning_starts=SAC_PARAMS["learning_starts"],
            train_freq=SAC_PARAMS["train_freq"],
            gradient_steps=SAC_PARAMS["gradient_steps"],
            ent_coef=SAC_PARAMS["ent_coef"],
            gamma=SAC_PARAMS["gamma"],
            tau=SAC_PARAMS["tau"],
            policy_kwargs=policy_kwargs,
            tensorboard_log=tensorboard_log,
            verbose=1,
        )

    model.learn(
        total_timesteps=total_timesteps,
        callback=callback_list,
        tb_log_name=tb_log_name,
        progress_bar=progress_bar,
        log_interval=TRAINING_CONFIG["log_interval"],
    )

    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    model.save(model_path)
    logger.info("Saved model to %s", model_path)

    return model


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train SAC model with different weather observation modes"
    )
    parser.add_argument(
        "--weather-obs-mode",
        type=str,
        default="Baseline",
        choices=["Baseline", "A", "F", "D"],
        help=(
            "Weather observation mode: "
            "Baseline (none), A (Ap), F (F10.7), D (density)"
        ),
    )
    parser.add_argument(
        "--total-timesteps",
        type=int,
        default=500_000,
        help="Total training timesteps",
    )
    parser.add_argument(
        "--resume-from",
        type=str,
        default=None,
        help="Path to checkpoint to resume training from",
    )
    parser.add_argument(
        "--n-envs",
        type=int,
        default=4,
        help="Number of parallel environments",
    )
    parser.add_argument(
        "--date-config-path",
        type=str,
        default=None,
        help="Path to date config CSV (e.g. data/date_config_train.txt)",
    )
    parser.add_argument(
        "--date-switch-every",
        type=int,
        default=10,
        help="Switch space-weather date every N episodes",
    )
    return parser


def main() -> None:
    args = _build_parser().parse_args()

    mode_suffix = args.weather_obs_mode.lower()
    model_path = str(_PROJECT_ROOT / "model" / f"sb3_herrera_hybrid_sac_{mode_suffix}")
    tb_log_name = f"herrera_hybrid_sac_{mode_suffix}"
    tensorboard_log = str(_PROJECT_ROOT / "tensorboard")

    logger.info(
        "\n%s\nTraining Configuration:\n"
        "  Weather Observation Mode: %s\n"
        "  Total Timesteps: %s\n"
        "  Number of Environments: %d\n"
        "  Model Path: %s\n"
        "  TensorBoard Log Name: %s\n%s",
        "=" * 60,
        args.weather_obs_mode,
        f"{args.total_timesteps:,}",
        args.n_envs,
        model_path,
        tb_log_name,
        "=" * 60,
    )

    train_sb3_sac(
        total_timesteps=args.total_timesteps,
        model_path=model_path,
        tensorboard_log=tensorboard_log,
        tb_log_name=tb_log_name,
        n_envs=args.n_envs,
        resume_from=args.resume_from,
        weather_obs_mode=args.weather_obs_mode,
        mode_suffix=mode_suffix,
        date_config_path=args.date_config_path,
        date_switch_every_episodes=args.date_switch_every,
    )


if __name__ == "__main__":
    main()
