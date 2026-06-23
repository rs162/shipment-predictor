"""
features.py -- TIME-SERIES FEATURE ENGINEERING FOR THE CHALLENGER MODEL
======================================================================

The gradient-boosted challenger cannot consume a raw time series; it needs a
tabular feature row per time step. The features encode the *shape* of recent
ripening so a tree model can learn the one-step-ahead change:

  * lags            -- ethylene at several past offsets (level + memory)
  * rate-of-change  -- first differences over 5 min and 30 min (velocity)
  * rolling slope   -- least-squares slope over the last hour (local trend)
  * rolling mean/std-- recent level and volatility

The baseline (Holt) does NOT use these -- it works on the raw series directly.
Keeping feature construction in its own module makes the comparison fair and
the engineering auditable.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import schema

# Lag offsets in samples (5 min each): 5, 10, 15, 30, 60 minutes.
LAG_STEPS = [1, 2, 3, 6, 12]
SLOPE_WINDOW = schema.SAMPLES_PER_HOUR        # 1-hour rolling slope window
ROLL_WINDOW = schema.SAMPLES_PER_HOUR         # 1-hour rolling mean/std window

# The minimum history needed before any feature row is fully defined.
MIN_HISTORY = max(LAG_STEPS + [SLOPE_WINDOW, ROLL_WINDOW])


def _rolling_slope(values: np.ndarray, window: int) -> float:
    """Least-squares slope (per sample) over the last ``window`` points."""
    if len(values) < 2:
        return 0.0
    y = values[-window:]
    x = np.arange(len(y))
    # polyfit degree 1 -> [slope, intercept]; guard against all-equal y.
    return float(np.polyfit(x, y, 1)[0])


def feature_row(series: np.ndarray, t: int) -> dict:
    """Build the feature dict describing the series state *at index t*.

    Uses only information available up to and including ``t`` (no leakage),
    so the same function works for training rows and for recursive forecasting.
    """
    row = {}
    for lag in LAG_STEPS:
        row[f"lag_{lag}"] = series[t - lag] if t - lag >= 0 else series[0]

    row["roc_5min"] = series[t] - (series[t - 1] if t >= 1 else series[t])
    roc_ref = series[t - 6] if t >= 6 else series[0]
    row["roc_30min"] = (series[t] - roc_ref) / 6.0

    hist = series[max(0, t - ROLL_WINDOW + 1): t + 1]
    row["roll_mean"] = float(np.mean(hist))
    row["roll_std"] = float(np.std(hist))
    row["roll_slope"] = _rolling_slope(series[: t + 1], SLOPE_WINDOW)
    row["level"] = float(series[t])
    return row


def build_supervised(series: np.ndarray) -> tuple[pd.DataFrame, np.ndarray]:
    """Turn a 1-D ethylene series into (X, y) for one-step-ahead learning.

    Target ``y[i]`` is the *increment* (delta) ethylene_{t+1} - ethylene_t, not
    the absolute level. This is deliberate: tree models cannot predict a value
    outside their training range, so a recursive forecast of the *level* would
    plateau at the highest value ever seen and could never cross a higher
    threshold. Predicting the increment and accumulating it lets the forecast
    rise past the training range -- a fair shot for the challenger. Rows
    without enough history are skipped.
    """
    rows, targets = [], []
    for t in range(MIN_HISTORY, len(series) - 1):
        rows.append(feature_row(series, t))
        targets.append(series[t + 1] - series[t])   # delta, not level
    X = pd.DataFrame(rows)
    y = np.asarray(targets, dtype=float)
    return X, y


def feature_names() -> list[str]:
    """Stable column order so train-time and predict-time rows line up."""
    names = [f"lag_{lag}" for lag in LAG_STEPS]
    names += ["roc_5min", "roc_30min", "roll_mean", "roll_std",
              "roll_slope", "level"]
    return names
