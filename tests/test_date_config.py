"""Tests for the date-config loader utility.

These tests do **not** require Orekit or the full dynamics stack — they only
exercise the CSV parsing logic in :func:`swa_ask.envs.hybrid_env.load_date_config`.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from swa_ask.envs.utils import load_date_config


def test_load_date_config_basic() -> None:
    """A well-formed CSV should produce the expected list of date tuples."""
    csv_content = (
        "start_year,start_month,start_day\n"
        "2003,11,20\n"
        "2024,9,12\n"
        "2000,11,6\n"
    )
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".csv", delete=False, encoding="utf-8"
    ) as f:
        f.write(csv_content)
        f.flush()
        filepath = f.name

    dates = load_date_config(filepath)
    assert len(dates) == 3
    assert dates[0] == (2003, 11, 20)
    assert dates[1] == (2024, 9, 12)
    assert dates[2] == (2000, 11, 6)

    Path(filepath).unlink()


def test_load_date_config_empty_file() -> None:
    """A non-existent file should return an empty list (not raise)."""
    dates = load_date_config("/nonexistent/path/to/dates.csv")
    assert dates == []


def test_load_date_config_single_row() -> None:
    """A single-row CSV should produce a one-element list."""
    csv_content = "start_year,start_month,start_day\n1967,5,26\n"
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".csv", delete=False, encoding="utf-8"
    ) as f:
        f.write(csv_content)
        f.flush()
        filepath = f.name

    dates = load_date_config(filepath)
    assert len(dates) == 1
    assert dates[0] == (1967, 5, 26)

    Path(filepath).unlink()
