"""Evaluate a trained SAC model on the hybrid Herrera environment.

Usage (as a script)::

    python -m swa_ask.eval --model-path model/sb3_herrera_hybrid_sac_baseline --episodes 60

Or programmatically::

    from swa_ask.eval import evaluate, save_results
    summary, ep_rows, step_rows = evaluate("model/model.zip", weather_obs_mode="A")
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
from stable_baselines3 import SAC

from swa_ask.envs import SB3HybridHerreraEnv, load_date_config

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parents[1]

EPISODE_FIELDS = [
    "episode", "date", "return", "steps",
    "da_mean_m", "da_abs_mean_m", "da_rmse_m",
    "f107_mean", "ap_mean", "fuel_per_hour_kg",
]

STEP_FIELDS = [
    "episode", "date", "step", "sim_time", "reward", "done",
    "a_m", "a_km", "e", "i_rad", "i_deg", "pa_rad", "raan_rad",
    "da_m",
    "f107", "ap", "density_kg_m3",
    "fuel_kg", "fuel_remaining_norm",
    "thrust_cmd", "burn_ratio",
]


def resolve_model_path(model_path: str) -> Path:
    """Resolve model path, accepting with or without ``.zip`` suffix."""
    candidate = Path(model_path)
    if candidate.exists():
        return candidate
    if candidate.suffix != ".zip":
        zipped = candidate.with_suffix(".zip")
        if zipped.exists():
            return zipped
    raise FileNotFoundError(f"Model file not found: {model_path}")


def evaluate(
    model_path: str,
    episodes: int = 60,
    step_size: float = 60.0,
    deterministic: bool = True,
    seed: int = 42,
    date_config_path: str | None = None,
    date_switch_every_episodes: int = 1,
    date_hour_utc: int = 12,
    weather_obs_mode: str = "Baseline",
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Run evaluation and return ``(summary, episode_rows, step_rows)``."""
    model_file = resolve_model_path(model_path)
    model = SAC.load(str(model_file))

    env = SB3HybridHerreraEnv(
        step_size=step_size,
        weather_obs_mode=weather_obs_mode,
    )

    if date_config_path is None:
        date_config_path = str(_PROJECT_ROOT / "data" / "date_config_eval.txt")
    date_config_list = load_date_config(date_config_path) if date_config_path else []
    env.date_config_list = date_config_list
    env.date_switch_every_episodes = date_switch_every_episodes
    env.date_hour_utc = date_hour_utc

    logger.info(
        "\n%s\n  Evaluation Configuration\n%s\n"
        "Model: %s\n"
        "Weather obs mode: %s\n"
        "Episodes: %d | Deterministic: %s\n"
        "Date config: %s (%d dates)\n%s",
        "=" * 50,
        "=" * 50,
        model_file,
        weather_obs_mode,
        episodes,
        deterministic,
        date_config_path,
        len(date_config_list),
        "=" * 50,
    )

    ep_returns: list[float] = []
    ep_steps: list[int] = []
    ep_da_mean: list[float] = []
    ep_da_abs_mean: list[float] = []
    ep_da_rmse: list[float] = []
    ep_f107_mean: list[float] = []
    ep_ap_mean: list[float] = []
    ep_fuel_per_hour: list[float] = []
    episode_rows: list[dict[str, Any]] = []
    step_rows: list[dict[str, Any]] = []

    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)

        applied_date = None
        if date_config_list:
            idx = (ep // max(1, int(date_switch_every_episodes))) % len(date_config_list)
            applied_date = date_config_list[idx]
            if ep % max(1, int(date_switch_every_episodes)) == 0:
                y, m, d = applied_date
                logger.info("--- Episode %d: date %04d-%02d-%02d ---", ep + 1, y, m, d)

        initial_fuel = float(env.core_env.dynamics.spacecrafts[0].get_fuel())
        done = False
        step_counter = 0
        ret = 0.0
        weight_sum = 0.0
        da_wsum, da_abs_wsum = 0.0, 0.0
        da_sq_wsum = 0.0
        f107_wsum, ap_wsum = 0.0, 0.0

        while not done:
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, reward, terminated, truncated, info = env.step(action)
            step_counter += 1

            ret += float(reward)
            w = 1.0
            weight_sum += w

            da = float(info.get("da", np.nan))
            da_wsum += da * w
            da_abs_wsum += abs(da) * w
            da_sq_wsum += da**2 * w

            sc = env.core_env.dynamics.spacecrafts[0]
            kep = sc.get_mean_keplerian_elements()

            source = getattr(sc, "_last_mean_elements_source", "brouwer_lyddane")
            bl_failed = source == "osculating_fallback"

            current_epoch = env.core_env.dynamics.current_epoch
            f107 = float(env.core_env.weather_data.getDailyFlux(current_epoch))
            ap_array = env.core_env.weather_data.getAp(current_epoch)
            ap_val = float(ap_array[1] if hasattr(ap_array, "__getitem__") else ap_array)
            f107_wsum += f107 * w
            ap_wsum += ap_val * w

            state = sc.current_state
            pos_vec = state.getPVCoordinates().getPosition()
            frame = state.getFrame()
            density = float(env.core_env.atmosphere.getDensity(current_epoch, pos_vec, frame))

            if bl_failed:
                logger.warning(
                    "  [BL fallback] Ep %d step %d: skipped logging (source=%s)",
                    ep + 1,
                    step_counter,
                    source,
                )
                done = bool(terminated or truncated)
                continue

            step_row: dict[str, Any] = {
                "episode": ep + 1,
                "step": step_counter,
                "sim_time": str(current_epoch),
                "reward": float(reward),
                "done": bool(terminated or truncated),
                "a_m": float(kep[0]),
                "a_km": float(kep[0]) / 1000.0,
                "e": float(kep[1]),
                "i_rad": float(kep[2]),
                "i_deg": float(np.degrees(kep[2])),
                "pa_rad": float(kep[3]),
                "raan_rad": float(kep[4]),
                "da_m": da,
                "f107": f107,
                "ap": ap_val,
                "density_kg_m3": density,
                "fuel_kg": float(sc.get_fuel()),
                "fuel_remaining_norm": float(sc.get_fuel()) / 0.5,
                "thrust_cmd": float(info.get("thrust_cmd", 0.0)),
                "burn_ratio": float(info.get("burn_ratio", 0.0)),
            }
            if applied_date is not None:
                y, m, d = applied_date
                step_row["date"] = f"{y:04d}-{m:02d}-{d:02d}T{date_hour_utc:02d}:00:00Z"
            step_rows.append(step_row)
            done = bool(terminated or truncated)

        ep_returns.append(ret)
        ep_steps.append(step_counter)

        if weight_sum > 0:
            ep_da_mean.append(da_wsum / weight_sum)
            ep_da_abs_mean.append(da_abs_wsum / weight_sum)
            ep_da_rmse.append(float(np.sqrt(da_sq_wsum / weight_sum)))
            ep_f107_mean.append(f107_wsum / weight_sum)
            ep_ap_mean.append(ap_wsum / weight_sum)
        else:
            for lst in (
                ep_da_mean, ep_da_abs_mean,
                ep_da_rmse, ep_f107_mean, ep_ap_mean,
            ):
                lst.append(np.nan)

        total_hours = step_counter * 5.0 / 60.0
        fuel_consumed = initial_fuel - float(env.core_env.dynamics.spacecrafts[0].get_fuel())
        fph = fuel_consumed / total_hours if total_hours > 0 else 0.0
        ep_fuel_per_hour.append(fph)

        logger.info(
            "[Ep %03d] return=%9.3f, steps=%5d, "
            "da_mean=%+8.3fm, "
            "da_rmse=%8.3fm, fuel/h=%.6f",
            ep + 1, ret, step_counter,
            ep_da_mean[-1],
            ep_da_rmse[-1], fph,
        )

        row: dict[str, Any] = {
            "episode": ep + 1,
            "return": float(ret),
            "steps": step_counter,
            "da_mean_m": float(ep_da_mean[-1]),
            "da_abs_mean_m": float(ep_da_abs_mean[-1]),
            "da_rmse_m": float(ep_da_rmse[-1]),
            "f107_mean": float(ep_f107_mean[-1]),
            "ap_mean": float(ep_ap_mean[-1]),
            "fuel_per_hour_kg": float(fph),
        }
        if applied_date is not None:
            y, m, d = applied_date
            row["date"] = f"{y:04d}-{m:02d}-{d:02d}T{date_hour_utc:02d}:00:00Z"
        episode_rows.append(row)

    env.close()

    summary = {
        "model_path": str(model_file),
        "weather_obs_mode": weather_obs_mode,
        "episodes": episodes,
        "deterministic": deterministic,
        "seed": seed,
        "date_config_path": date_config_path,
        "date_config_count": len(date_config_list),
        "return_mean": float(np.nanmean(ep_returns)),
        "return_std": float(np.nanstd(ep_returns)),
        "ep_len_mean": float(np.nanmean(ep_steps)),
        "da_mean_m": float(np.nanmean(ep_da_mean)),
        "da_abs_mean_m": float(np.nanmean(ep_da_abs_mean)),
        "da_rmse_m": float(np.nanmean(ep_da_rmse)),
        "f107_mean": float(np.nanmean(ep_f107_mean)),
        "ap_mean": float(np.nanmean(ep_ap_mean)),
        "fuel_per_hour_mean_kg": float(np.nanmean(ep_fuel_per_hour)),
        "fuel_per_hour_std_kg": float(np.nanstd(ep_fuel_per_hour)),
    }

    return summary, episode_rows, step_rows


def save_results(
    summary: dict,
    episode_rows: list[dict],
    step_rows: list[dict],
    weather_obs_mode: str = "Baseline",
    save_json: str = "",
    episodes_csv: str = "",
    steps_csv: str = "",
) -> None:
    """Save evaluation results to JSON and CSV files."""
    mode_tag = weather_obs_mode.lower()

    if save_json:
        p = Path(save_json) / f"eval_summary_{mode_tag}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        logger.info("Saved summary JSON → %s", p)

    if episodes_csv:
        p = Path(episodes_csv) / f"episode_metrics_{mode_tag}.csv"
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=EPISODE_FIELDS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(episode_rows)
        logger.info("Saved episode CSV → %s", p)

    if steps_csv:
        p = Path(steps_csv) / f"step_metrics_{mode_tag}.csv"
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=STEP_FIELDS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(step_rows)
        logger.info("Saved step CSV → %s", p)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate trained SAC model")
    parser.add_argument("--model-path", type=str, required=True, help="Path to SAC model (.zip optional)")
    parser.add_argument("--episodes", type=int, default=60)
    parser.add_argument("--step-size", type=float, default=60.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stochastic", action="store_true", help="Use stochastic actions")
    parser.add_argument(
        "--weather-obs-mode",
        type=str,
        default="Baseline",
        choices=["Baseline", "A", "F", "D"],
        help="Weather observation mode (must match training)",
    )
    parser.add_argument(
        "--date-config",
        type=str,
        default=None,
        help="CSV path with start_year,start_month,start_day columns",
    )
    parser.add_argument("--date-switch-every-episodes", type=int, default=1)
    parser.add_argument("--date-hour-utc", type=int, default=12)
    default_eval_dir = str(_PROJECT_ROOT / "eval_data")
    parser.add_argument("--save-json", type=str, default="")
    parser.add_argument("--save-episodes-csv", type=str, default=default_eval_dir)
    parser.add_argument("--save-steps-csv", type=str, default=default_eval_dir)
    return parser


def main() -> None:
    args = build_parser().parse_args()

    summary, episode_rows, step_rows = evaluate(
        model_path=args.model_path,
        episodes=args.episodes,
        step_size=args.step_size,
        deterministic=not args.stochastic,
        seed=args.seed,
        date_config_path=args.date_config,
        date_switch_every_episodes=args.date_switch_every_episodes,
        date_hour_utc=args.date_hour_utc,
        weather_obs_mode=args.weather_obs_mode,
    )

    logger.info("\n%s\n  Summary\n%s", "=" * 50, "=" * 50)
    for k, v in summary.items():
        logger.info("  %s: %s", k, v)

    save_results(
        summary,
        episode_rows,
        step_rows,
        weather_obs_mode=args.weather_obs_mode,
        save_json=args.save_json,
        episodes_csv=args.save_episodes_csv,
        steps_csv=args.save_steps_csv,
    )


if __name__ == "__main__":
    main()
