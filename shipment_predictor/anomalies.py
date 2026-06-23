"""
anomalies.py -- KEEP BAD DATA FROM CAUSING A BAD SHIP CALL
==========================================================

Two failure modes can masquerade as a ripening signal. Both are handled here,
before any forecasting happens:

  (a) OPEN DOOR -- outside air causes a temp spike, a humidity drop, AND a
      sharp temporary DIP in ethylene (dilution). A naive forecaster could
      read the dip as "ripening reversed" and delay shipping. We detect the
      event and REPAIR the ethylene trace across it (interpolate through the
      dip) so the model sees the underlying trend.

  (b) WI-FI / SENSOR DROPOUT -- missing rows (NaN) or a flatline of identical
      repeated values. Dead data carries no information; we must NOT
      extrapolate ripening from it. We detect it and MASK it (mark as missing).

If, after assessment, too much of the window is untrustworthy, we refuse to
guess and let the predictor emit "DATA UNRELIABLE - HOLD".

Everything here is rule-based and transparent on purpose: in a food-safety
decision you want to be able to explain *why* a window was held, not point at
a black box.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import schema

# --- detector tuning knobs (documented, conservative defaults) -------------
FLATLINE_MIN_RUN = 4          # >= this many identical consecutive samples = stuck
TEMP_SWING_C = 2.0            # temp jump (deg C) over ~10 min flagged as door
ETHYLENE_DIP_FRAC = 0.85      # ethylene < 85% of recent baseline = dilution dip
MIN_USABLE_FRACTION = 0.70    # below this share of trustworthy rows -> HOLD


@dataclass
class AnomalyReport:
    """Per-window verdict produced by :func:`assess_window`."""

    door_mask: np.ndarray           # bool, True where a door-open is in effect
    dropout_mask: np.ndarray        # bool, True where data is dead/missing
    usable_fraction: float          # share of rows safe to model on
    reliable: bool                  # usable_fraction >= MIN_USABLE_FRACTION
    flags: list = field(default_factory=list)

    @property
    def any_anomaly(self) -> bool:
        return bool(self.door_mask.any() or self.dropout_mask.any())


def _detect_flatlines(x: np.ndarray, min_run: int = FLATLINE_MIN_RUN) -> np.ndarray:
    """Mark runs of >= ``min_run`` identical consecutive values as dead data.

    A stuck sensor repeats its last reading exactly; real measurements always
    carry a little noise, so an exact repeat run is a strong dropout signal.
    NaNs are treated as dead too.
    """
    mask = np.zeros(len(x), dtype=bool)
    if len(x) == 0:
        return mask
    # NaNs are dead by definition.
    mask |= np.isnan(x)

    # Find maximal runs of exactly-equal finite values.
    run_start = 0
    for i in range(1, len(x) + 1):
        same = (
            i < len(x)
            and np.isfinite(x[i]) and np.isfinite(x[i - 1])
            and x[i] == x[i - 1]
        )
        if not same:
            if i - run_start >= min_run and np.isfinite(x[run_start]):
                mask[run_start:i] = True
            run_start = i
    return mask


def _detect_door_events(df: pd.DataFrame) -> np.ndarray:
    """Mark samples affected by a door-open event.

    We trust the explicit ``door_open`` flag when present, but also catch
    *un-flagged* events from the physics signature: a temperature swing paired
    with an ethylene dip below the recent baseline. Using corroborating
    channels avoids flagging ordinary ethylene noise as a door event.
    """
    n = len(df)
    mask = np.zeros(n, dtype=bool)

    # 1) Explicit flag (a reliable contact sensor is the best evidence).
    door_flag = df[schema.DOOR_OPEN].to_numpy()
    mask |= np.nan_to_num(door_flag, nan=0.0) > 0.5

    # 2) Physics-based fallback: temp jump + ethylene dip vs. rolling baseline.
    eth = df[schema.ETHYLENE].to_numpy(dtype=float)
    temp = df[schema.TEMP].to_numpy(dtype=float)
    eth_baseline = (
        pd.Series(eth).rolling(schema.SAMPLES_PER_HOUR, min_periods=3)
        .median().to_numpy()
    )
    temp_jump = np.abs(np.diff(temp, prepend=temp[0])) > TEMP_SWING_C
    eth_dip = eth < (ETHYLENE_DIP_FRAC * eth_baseline)
    detected = temp_jump & eth_dip
    mask |= np.nan_to_num(detected, nan=0.0).astype(bool)

    # Dilate the mask slightly to cover the post-close recovery tail.
    if mask.any():
        tail = schema.SAMPLES_PER_HOUR // 2  # ~30 min
        idx = np.where(mask)[0]
        for i in idx:
            mask[i:min(n, i + tail)] = True
    return mask


def assess_window(df: pd.DataFrame) -> AnomalyReport:
    """Detect door-open and dropout regions; judge overall reliability."""
    eth = df[schema.ETHYLENE].to_numpy(dtype=float)

    dropout_mask = _detect_flatlines(eth)
    door_mask = _detect_door_events(df)

    # A row is "untrustworthy" if it's dead data. Door rows are repairable, so
    # they don't count against usability -- but if a door event and a dropout
    # overlap, the dropout (dead data) wins.
    untrustworthy = dropout_mask
    usable_fraction = float(1.0 - untrustworthy.mean()) if len(df) else 0.0
    reliable = usable_fraction >= MIN_USABLE_FRACTION

    flags: list[str] = []
    if door_mask.any():
        flags.append("DOOR_OPEN_DETECTED")
    if dropout_mask.any():
        flags.append("SENSOR_DROPOUT_DETECTED")
    if not reliable:
        flags.append("LOW_DATA_QUALITY")

    return AnomalyReport(
        door_mask=door_mask,
        dropout_mask=dropout_mask,
        usable_fraction=usable_fraction,
        reliable=reliable,
        flags=flags,
    )


def clean_ethylene(df: pd.DataFrame, report: AnomalyReport) -> pd.Series:
    """Return an ethylene series safe to forecast on.

    Door-dip and dropout samples are set to NaN and then filled by
    time-based interpolation, so the forecaster sees the underlying ripening
    trend rather than the artefact. We interpolate (not extrapolate): masked
    points are reconstructed from trustworthy neighbours on both sides.
    """
    eth = df[schema.ETHYLENE].astype(float).copy()
    bad = report.door_mask | report.dropout_mask
    eth[bad] = np.nan

    eth.index = df[schema.TIMESTAMP]
    eth = eth.interpolate(method="time", limit_direction="both")
    # Any residual NaNs (e.g. a masked edge) fall back to nearest valid value.
    eth = eth.bfill().ffill()
    eth.index = df.index
    return eth
