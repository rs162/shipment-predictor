"""
schema.py -- THE DATA CONTRACT
==============================

Every other module in this project depends ONLY on the schema defined here,
never on where the data came from. Synthetic generator, real sensor adapter,
unit tests -- they all must produce a DataFrame shaped exactly like this. If
you want to plug in a real sensor platform, you make its output match this
contract (see ``adapter.py``); you do not change the modeling code.

Keeping the contract in one place is what lets the model be "data-source
agnostic": the forecaster cares about ``ethylene_ppm`` over time, not about
whether that number arrived over MQTT, a CSV dump, or a vendor REST API.
"""

from __future__ import annotations

import pandas as pd

# ---------------------------------------------------------------------------
# Column names (use these constants everywhere instead of raw strings, so a
# rename is a one-line change and typos become import errors).
# ---------------------------------------------------------------------------
TIMESTAMP = "timestamp"        # tz-naive or tz-aware pandas Timestamp
ETHYLENE = "ethylene_ppm"      # room ethylene concentration, parts-per-million
TEMP = "temp_c"                # air temperature, degrees Celsius
HUMIDITY = "humidity_pct"      # relative humidity, percent (0-100)
CO2 = "co2_ppm"                # carbon dioxide concentration, parts-per-million
DOOR_OPEN = "door_open"        # 0 = closed, 1 = open (cold-room door state)

# The canonical column order. Anything claiming to satisfy the contract must
# contain exactly these columns.
SCHEMA_COLUMNS = [TIMESTAMP, ETHYLENE, TEMP, HUMIDITY, CO2, DOOR_OPEN]

# Sensor channels that carry a physical measurement (everything except the
# timestamp index and the binary door flag). Handy for bulk NaN / range checks.
SENSOR_CHANNELS = [ETHYLENE, TEMP, HUMIDITY, CO2]

# ---------------------------------------------------------------------------
# Sampling geometry. A 24-hour window sampled every 5 minutes is 288 rows.
# These are the numbers the whole pipeline is calibrated around.
# ---------------------------------------------------------------------------
SAMPLE_INTERVAL_MIN = 5                       # minutes between samples
WINDOW_HOURS = 24                             # operational rolling-window size
SAMPLES_PER_HOUR = 60 // SAMPLE_INTERVAL_MIN  # = 12
WINDOW_ROWS = WINDOW_HOURS * SAMPLES_PER_HOUR  # = 288

# ---------------------------------------------------------------------------
# THE configurable decision constant.
#
# "Ready to ship" is defined as room ethylene crossing this threshold. Apples
# are climacteric: ethylene is the ripening signal, and the room concentration
# tracks fruit ripeness. The exact number is operation-specific (cultivar,
# storage regime, buyer spec) -- it lives here, at the top, so a domain expert
# can tune one line without touching any model code.
# ---------------------------------------------------------------------------
ETHYLENE_SHIP_THRESHOLD_PPM = 1.0

# How far ahead we are willing to forecast when answering "when will it cross?".
# Beyond this horizon we report NOT YET rather than guessing into the void.
FORECAST_HORIZON_HOURS = 12

# ---------------------------------------------------------------------------
# Recommendation status vocabulary (single source of truth for the output).
# ---------------------------------------------------------------------------
STATUS_SHIP_NOW = "SHIP NOW"
STATUS_SHIP_SOON = "SHIP IN ~X HOURS"        # X is filled in at runtime
STATUS_NOT_YET = "NOT YET"
STATUS_HOLD = "DATA UNRELIABLE - HOLD"


def validate_schema(df: pd.DataFrame, *, strict_length: bool = False) -> pd.DataFrame:
    """Assert that ``df`` honours the data contract; return it unchanged.

    This is the single gate every entry point should call. It checks *shape*,
    not *quality* -- corrupted-but-correctly-shaped data is the anomaly
    detector's job (see ``anomalies.py``), not this function's.

    Parameters
    ----------
    df
        Candidate dataframe.
    strict_length
        If True, also require exactly ``WINDOW_ROWS`` rows. Off by default so
        partial / streaming windows can still be validated for shape.

    Raises
    ------
    ValueError
        If columns are missing/extra, dtypes are wrong, or door_open is not
        binary.
    """
    missing = [c for c in SCHEMA_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"DataFrame is missing required columns: {missing}")

    extra = [c for c in df.columns if c not in SCHEMA_COLUMNS]
    if extra:
        raise ValueError(f"DataFrame has unexpected columns: {extra}")

    if not pd.api.types.is_datetime64_any_dtype(df[TIMESTAMP]):
        raise ValueError(f"'{TIMESTAMP}' must be a datetime dtype")

    for col in SENSOR_CHANNELS:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise ValueError(f"'{col}' must be numeric")

    # door_open must be binary 0/1 (NaN tolerated -- a dropout can blank it).
    door_values = set(df[DOOR_OPEN].dropna().unique())
    if not door_values.issubset({0, 1}):
        raise ValueError(f"'{DOOR_OPEN}' must be 0/1, got values {door_values}")

    if strict_length and len(df) != WINDOW_ROWS:
        raise ValueError(
            f"Expected exactly {WINDOW_ROWS} rows for a {WINDOW_HOURS}h window, "
            f"got {len(df)}"
        )

    # Return in canonical column order so downstream positional code is safe.
    return df[SCHEMA_COLUMNS]
