"""Custom TensorBoard callback for SWA-ASK training.

Logs selected environment ``info`` fields to TensorBoard at each rollout end.
"""

from __future__ import annotations

from typing import Callable, Iterable

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


class TensorboardInfoCallback(BaseCallback):
    """Log selected environment info fields to TensorBoard.

    Parameters
    ----------
    info_keys : iterable of str, optional
        Scalar fields from ``info`` to average and write each rollout.
    record_prefix : str
        Prefix for TensorBoard scalar names.
    extra_metric_fn : callable, optional
        Custom function to extract additional metrics from ``info``.
    """

    def __init__(
        self,
        info_keys: Iterable[str] | None = None,
        record_prefix: str = "custom",
        extra_metric_fn: Callable[[dict], dict[str, float]] | None = None,
        verbose: int = 0,
    ) -> None:
        super().__init__(verbose=verbose)
        self.info_keys = tuple(
            info_keys or ("da", "da_error")
        )
        self.record_prefix = record_prefix.rstrip("/")
        self.extra_metric_fn = extra_metric_fn
        self._rollout_values: dict[str, list[float]] = {}

    def _on_training_start(self) -> None:
        self._rollout_values = {}

    def _on_rollout_start(self) -> None:
        self._rollout_values = {}

    def extract_metrics(self, info: dict) -> dict[str, float]:
        metrics: dict[str, float] = {}
        for key in self.info_keys:
            value = info.get(key)
            if isinstance(value, (bool, np.bool_)):
                metrics[key] = float(value)
            elif np.isscalar(value):
                metrics[key] = float(value)

        if self.extra_metric_fn is not None:
            extra_metrics = self.extra_metric_fn(info)
            for key, value in extra_metrics.items():
                if np.isscalar(value):
                    metrics[key] = float(value)

        return metrics

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for info in infos:
            for key, value in self.extract_metrics(info).items():
                self._rollout_values.setdefault(key, []).append(value)
        return True

    def _on_rollout_end(self) -> None:
        for key, values in self._rollout_values.items():
            if values:
                if key in ("da", "de"):
                    max_abs_val = float(np.max(np.abs(values)))
                    self.logger.record(f"{self.record_prefix}/{key}", max_abs_val)
                else:
                    self.logger.record(
                        f"{self.record_prefix}/{key}", float(np.mean(values))
                    )
