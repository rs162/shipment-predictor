"""
predictor.py -- THE PUBLIC ENTRY POINT
======================================

One clean function, ``recommend(df) -> Recommendation``. Give it a 24-hour
schema-compliant window; get back a decision object. This is the function a
real deployment would call every 5 minutes on the latest rolling window.

Pipeline:
    validate schema
        -> assess data quality (anomalies)
            -> if too corrupted: DATA UNRELIABLE - HOLD  (never guess)
            -> else: repair ethylene, fit forecaster, predict crossing
                -> map crossing time to a status + confidence + flags
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from . import anomalies, schema
from .models import Forecaster, HoltForecaster


@dataclass
class Recommendation:
    """The model's output -- a self-contained, explainable decision."""

    status: str                                  # one of schema.STATUS_*
    hours_to_ship: Optional[float]               # None if HOLD / NOT YET
    predicted_crossing_time: Optional[pd.Timestamp]
    confidence: float                            # 0..1 heuristic
    flags: list = field(default_factory=list)
    detail: dict = field(default_factory=dict)   # extras for plotting/debug

    def __str__(self) -> str:
        eta = (
            f"{self.hours_to_ship:.1f}h" if self.hours_to_ship is not None
            else "n/a"
        )
        return (
            f"[{self.status}] eta={eta} "
            f"confidence={self.confidence:.0%} flags={self.flags or '-'}"
        )


def _confidence(report: anomalies.AnomalyReport, clean: np.ndarray,
                crossing_hours: Optional[float]) -> float:
    """Heuristic 0..1 confidence.

    Combines three transparent signals (a real deployment might calibrate
    these against outcomes, but the point is that each term is explainable):
      * data quality   -- fraction of usable rows,
      * trend coherence -- how consistently recent ethylene is rising,
      * horizon trust  -- nearer crossings are more certain than far ones.
    """
    quality = report.usable_fraction

    recent = clean[-schema.SAMPLES_PER_HOUR:]
    diffs = np.diff(recent)
    trend_coherence = float(np.mean(diffs >= 0)) if len(diffs) else 0.5

    if crossing_hours is None:
        horizon_trust = 0.5
    else:
        # 1.0 at "now", decaying toward the forecast horizon edge.
        horizon_trust = max(
            0.3, 1.0 - crossing_hours / (2 * schema.FORECAST_HORIZON_HOURS)
        )

    return round(float(quality * trend_coherence * horizon_trust), 3)


def recommend(
    df: pd.DataFrame,
    model: Optional[Forecaster] = None,
    *,
    threshold: float = schema.ETHYLENE_SHIP_THRESHOLD_PPM,
) -> Recommendation:
    """Decide whether/when to ship a box of apples from this 24h window.

    Parameters
    ----------
    df
        A schema-compliant window (need not be exactly 288 rows, but should be
        roughly a day of 5-minute samples).
    model
        A :class:`Forecaster`. Defaults to the Holt baseline -- the validation
        study (see README) found it as accurate as the GBM and cheaper, so it
        is the sensible default in production.
    threshold
        Ship threshold in ppm; defaults to the configurable schema constant.
    """
    df = schema.validate_schema(df)
    model = model or HoltForecaster()
    last_time = df[schema.TIMESTAMP].iloc[-1]

    # --- 1. data quality gate -------------------------------------------
    report = anomalies.assess_window(df)
    if not report.reliable:
        # Refuse to guess on dead data.
        return Recommendation(
            status=schema.STATUS_HOLD,
            hours_to_ship=None,
            predicted_crossing_time=None,
            confidence=round(report.usable_fraction, 3),
            flags=report.flags,
            detail={"usable_fraction": report.usable_fraction},
        )

    # --- 2. repair anomalies, then forecast -----------------------------
    clean = anomalies.clean_ethylene(df, report).to_numpy()
    model.fit(clean)
    crossing_hours = model.predict_crossing_hours(threshold=threshold)

    last_value = float(clean[-1])
    confidence = _confidence(report, clean, crossing_hours)

    flags = list(report.flags)
    detail = {
        "model": model.name,
        "last_ethylene_ppm": last_value,
        "usable_fraction": report.usable_fraction,
        "clean_ethylene": clean,
    }

    # --- 3. map crossing -> status --------------------------------------
    if last_value >= threshold:
        flags.append("ALREADY_AT_THRESHOLD")
        return Recommendation(
            status=schema.STATUS_SHIP_NOW,
            hours_to_ship=0.0,
            predicted_crossing_time=last_time,
            confidence=confidence,
            flags=flags,
            detail=detail,
        )

    if crossing_hours is None:
        flags.append("NO_CROSSING_IN_HORIZON")
        return Recommendation(
            status=schema.STATUS_NOT_YET,
            hours_to_ship=None,
            predicted_crossing_time=None,
            confidence=confidence,
            flags=flags,
            detail=detail,
        )

    crossing_time = last_time + pd.Timedelta(hours=crossing_hours)
    # "Effectively now" if the forecast crossing is within one sample interval.
    if crossing_hours <= schema.SAMPLE_INTERVAL_MIN / 60.0:
        status = schema.STATUS_SHIP_NOW
    else:
        status = schema.STATUS_SHIP_SOON
    return Recommendation(
        status=status,
        hours_to_ship=round(crossing_hours, 2),
        predicted_crossing_time=crossing_time,
        confidence=confidence,
        flags=flags,
        detail=detail,
    )
