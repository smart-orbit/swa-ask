"""Utility functions for SWA-ASK environments.

This module is kept free of Orekit dependencies so that utilities like
:func:`load_date_config` can be imported without the full dynamics stack.
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def load_date_config(filepath: str) -> list[tuple[int, int, int]]:
    """Load space-weather event dates from a CSV file.

    The CSV must have columns ``start_year``, ``start_month``, ``start_day``.

    Parameters
    ----------
    filepath : str
        Path to the CSV file.  Relative paths are resolved against this
        module's location.

    Returns
    -------
    list of tuple[int, int, int]
        A list of ``(year, month, day)`` tuples.  Returns an empty list
        if the file cannot be read.
    """
    dates: list[tuple[int, int, int]] = []
    file_path = Path(filepath)
    if not file_path.is_absolute():
        file_path = (Path(__file__).resolve().parent / file_path).resolve()
    try:
        with open(file_path, "r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                year = int(row["start_year"].strip())
                month = int(row["start_month"].strip())
                day = int(row["start_day"].strip())
                dates.append((year, month, day))
        logger.info("Loaded %d dates from %s", len(dates), file_path)
    except Exception as exc:
        logger.error("Failed to load date config from %s: %s", file_path, exc)
    return dates
