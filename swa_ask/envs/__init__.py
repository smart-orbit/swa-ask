"""Environment definitions for SWA-ASK.

Exports (lazy-loaded to avoid requiring Orekit at import time):
    HerreraEnv            — core OrbitZoo-based environment
    SB3HybridHerreraEnv   — Gymnasium/SB3-compatible wrapper
    load_date_config      — utility to load space-weather event dates
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from swa_ask.envs.utils import load_date_config

if TYPE_CHECKING:
    from swa_ask.envs.core_env import HerreraEnv
    from swa_ask.envs.hybrid_env import SB3HybridHerreraEnv

__all__ = ["HerreraEnv", "SB3HybridHerreraEnv", "load_date_config"]

_LAZY_MAP = {
    "HerreraEnv": "swa_ask.envs.core_env",
    "SB3HybridHerreraEnv": "swa_ask.envs.hybrid_env",
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_MAP:
        import importlib

        module = importlib.import_module(_LAZY_MAP[name])
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


