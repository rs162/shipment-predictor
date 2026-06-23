"""
data_generator.py -- SYNTHETIC SENSOR WINDOWS WITH KNOWN GROUND TRUTH
====================================================================

Because we generate the data, we KNOW the truth: the exact time the clean
ethylene curve crosses the ship threshold, and exactly where each anomaly was
injected. That ground truth is what makes honest validation possible -- we can
score the forecaster's predicted crossing time against the real one, and score
the anomaly detector against the real event locations.

The physical story we simulate:

  * Ethylene follows a logistic ("S-curve") rise. Apples are climacteric: the
    autocatalytic ripening burst gives ethylene that accelerate-then-saturate
    shape, not a straight line.
  * CO2 loosely tracks ethylene (respiration rises with ripening).
  * Temperature sits near the cold-storage setpoint with mild noise.
  * Humidity sits high (cold rooms are humid) with mild noise.

Injected anomalies (the things that must NOT fool the model):

  * DOOR-OPEN event: outside air rushes in. Temp spikes up, humidity drops,
    and ethylene shows a sharp TEMPORARY DIP (dilution by fresh air) followed
    by recovery. Naively this looks like "ripening reversed" -- it isn't.
  * SENSOR / WI-FI DROPOUT: a stretch of dead data -- either NaNs or a
    flatline of one repeated value. The model must not extrapolate ripening
    from a sensor that has stopped reporting.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from . import schema
from .adapter import coerce_to_schema

# A fixed reference start time. Date.now() is intentionally avoided so runs are
# reproducible and ground-truth timestamps are stable.
DEFAULT_START = pd.Timestamp("2025-01-01 00:00:00")


@dataclass
class GroundTruth:
    """Everything we know because we built it -- used only for validation."""

    true_crossing_hours: Optional[float]      # hours from window start, or None
    true_crossing_time: Optional[pd.Timestamp]
    clean_ethylene: np.ndarray                # the noise-free curve we sampled
    door_events: list = field(default_factory=list)     # (start_idx, end_idx)
    dropout_events: list = field(default_factory=list)   # (start_idx, end_idx)


@dataclass
class Scenario:
    """Tunable knobs for one synthetic window."""

    seed: int = 0
    # Logistic ethylene parameters (ppm). The curve is
    #   E(t) = base + (peak - base) / (1 + exp(-steepness * (t - midpoint_h)))
    base_ppm: float = 0.20
    peak_ppm: float = 2.20
    steepness: float = 0.45
    midpoint_h: float = 16.0          # hour at which the rise is steepest
    noise_ppm: float = 0.03
    # Environment setpoints.
    temp_setpoint_c: float = 1.5
    humidity_setpoint_pct: float = 90.0
    co2_base_ppm: float = 420.0
    co2_gain: float = 220.0           # co2 added at full ripeness
    # Anomalies (set to empty / None to omit).
    door_events_h: tuple = ((8.0, 8.5),)     # (start_hour, end_hour) per event
    dropout_event_h: Optional[tuple] = (12.0, 12.75)  # (start_hour, end_hour)
    dropout_mode: str = "flatline"            # "flatline" or "nan"


def _logistic(t_hours: np.ndarray, s: Scenario) -> np.ndarray:
    """Noise-free logistic ethylene curve (the ground-truth signal)."""
    return s.base_ppm + (s.peak_ppm - s.base_ppm) / (
        1.0 + np.exp(-s.steepness * (t_hours - s.midpoint_h))
    )


def _first_crossing_hours(clean: np.ndarray, t_hours: np.ndarray,
                          threshold: float) -> Optional[float]:
    """First time the clean curve reaches ``threshold``, linearly interpolated.

    Returns hours-from-start, or None if it never crosses within the window.
    """
    above = np.where(clean >= threshold)[0]
    if len(above) == 0:
        return None
    i = above[0]
    if i == 0:
        return float(t_hours[0])
    # Linear interpolation between the last sub-threshold and first supra point
    # for a crossing time finer than the 5-minute grid.
    t0, t1 = t_hours[i - 1], t_hours[i]
    y0, y1 = clean[i - 1], clean[i]
    frac = (threshold - y0) / (y1 - y0)
    return float(t0 + frac * (t1 - t0))


def generate_window(
    scenario: Optional[Scenario] = None,
    *,
    n_rows: int = schema.WINDOW_ROWS,
    start: pd.Timestamp = DEFAULT_START,
    threshold: float = schema.ETHYLENE_SHIP_THRESHOLD_PPM,
) -> tuple[pd.DataFrame, GroundTruth]:
    """Generate one schema-compliant window plus its ground truth.

    Returns
    -------
    (df, truth)
        ``df`` passes ``schema.validate_schema``; ``truth`` is a
        :class:`GroundTruth` for scoring. The model never sees ``truth`` --
        only the validation code does.
    """
    s = scenario or Scenario()
    rng = np.random.default_rng(s.seed)

    # --- time grid -------------------------------------------------------
    idx = np.arange(n_rows)
    t_hours = idx * schema.SAMPLE_INTERVAL_MIN / 60.0
    timestamps = pd.date_range(
        start, periods=n_rows, freq=f"{schema.SAMPLE_INTERVAL_MIN}min"
    )

    # --- clean physical signals -----------------------------------------
    clean_eth = _logistic(t_hours, s)
    # Normalised ripeness in [0, 1] drives the correlated CO2 channel.
    ripeness = (clean_eth - s.base_ppm) / (s.peak_ppm - s.base_ppm)

    ethylene = clean_eth + rng.normal(0.0, s.noise_ppm, n_rows)
    temp = s.temp_setpoint_c + rng.normal(0.0, 0.15, n_rows)
    humidity = s.humidity_setpoint_pct + rng.normal(0.0, 0.8, n_rows)
    co2 = s.co2_base_ppm + s.co2_gain * ripeness + rng.normal(0.0, 8.0, n_rows)
    door = np.zeros(n_rows, dtype=float)

    # --- inject DOOR-OPEN events ----------------------------------------
    door_events: list[tuple[int, int]] = []
    for (h0, h1) in (s.door_events_h or ()):
        i0 = int(round(h0 * schema.SAMPLES_PER_HOUR))
        i1 = int(round(h1 * schema.SAMPLES_PER_HOUR))
        i0, i1 = max(0, i0), min(n_rows, i1)
        if i1 <= i0:
            continue
        door[i0:i1] = 1.0
        # Warm outside air: temperature jumps up, humidity falls.
        temp[i0:i1] += np.linspace(4.0, 6.0, i1 - i0)
        humidity[i0:i1] -= np.linspace(10.0, 18.0, i1 - i0)
        # Ethylene dilution: a sharp temporary DROP, then exponential recovery
        # back toward the underlying ripening curve over ~30 min after the door
        # closes. This is the trap the detector must not read as "un-ripening".
        ethylene[i0:i1] *= 0.45
        rec_len = min(schema.SAMPLES_PER_HOUR // 2, n_rows - i1)  # ~30 min
        if rec_len > 0:
            recover = np.linspace(0.45, 1.0, rec_len)
            ethylene[i1:i1 + rec_len] = (
                clean_eth[i1:i1 + rec_len] * recover
                + ethylene[i1:i1 + rec_len] * (1 - recover)
            )
        co2[i0:i1] -= 60.0  # fresh air dilutes CO2 too
        door_events.append((i0, i1))

    # --- inject SENSOR / WI-FI DROPOUT ----------------------------------
    dropout_events: list[tuple[int, int]] = []
    if s.dropout_event_h is not None:
        h0, h1 = s.dropout_event_h
        i0 = int(round(h0 * schema.SAMPLES_PER_HOUR))
        i1 = int(round(h1 * schema.SAMPLES_PER_HOUR))
        i0, i1 = max(0, i0), min(n_rows, i1)
        if i1 > i0:
            if s.dropout_mode == "nan":
                # Sensor link dead -> missing values across all channels.
                for arr in (ethylene, temp, humidity, co2):
                    arr[i0:i1] = np.nan
                door[i0:i1] = np.nan
            else:  # "flatline" -- sensor stuck repeating its last good reading
                ethylene[i0:i1] = ethylene[i0 - 1] if i0 > 0 else ethylene[i0]
                temp[i0:i1] = temp[i0 - 1] if i0 > 0 else temp[i0]
                humidity[i0:i1] = humidity[i0 - 1] if i0 > 0 else humidity[i0]
                co2[i0:i1] = co2[i0 - 1] if i0 > 0 else co2[i0]
            dropout_events.append((i0, i1))

    # --- assemble schema-compliant frame --------------------------------
    df = pd.DataFrame({
        schema.TIMESTAMP: timestamps,
        schema.ETHYLENE: ethylene,
        schema.TEMP: temp,
        schema.HUMIDITY: humidity,
        schema.CO2: co2,
        schema.DOOR_OPEN: door,
    })
    df = coerce_to_schema(df)

    # --- ground truth (from the CLEAN curve, anomalies excluded) ---------
    cross_h = _first_crossing_hours(clean_eth, t_hours, threshold)
    cross_time = (
        timestamps[0] + pd.Timedelta(hours=cross_h) if cross_h is not None
        else None
    )
    truth = GroundTruth(
        true_crossing_hours=cross_h,
        true_crossing_time=cross_time,
        clean_ethylene=clean_eth,
        door_events=door_events,
        dropout_events=dropout_events,
    )
    return df, truth


# ---------------------------------------------------------------------------
# Convenience scenario library -- named windows used by the demo and tests.
# ---------------------------------------------------------------------------
def scenario_ripening_in_window(seed: int = 1) -> Scenario:
    """Crosses the threshold mid-window, with one door event + a dropout.

    Good for validation: the true crossing sits inside the observed window so
    rolling-origin forecasts can be scored.
    """
    return Scenario(seed=seed, midpoint_h=15.0,
                    door_events_h=((8.0, 8.5),), dropout_event_h=(12.0, 12.75))


def scenario_crosses_after_window(seed: int = 2) -> Scenario:
    """Still ripening at window end -- true crossing is a few hours in the
    future. Drives the "SHIP IN ~X HOURS" recommendation path."""
    return Scenario(seed=seed, midpoint_h=27.0, peak_ppm=2.4,
                    door_events_h=((6.0, 6.4),), dropout_event_h=None)


def scenario_already_ripe(seed: int = 3) -> Scenario:
    """Threshold already crossed early -- drives "SHIP NOW"."""
    return Scenario(seed=seed, midpoint_h=4.0, base_ppm=0.5,
                    door_events_h=((10.0, 10.4),), dropout_event_h=None)


def scenario_unreliable(seed: int = 4) -> Scenario:
    """A long NaN dropout covering most of the window -> "DATA UNRELIABLE"."""
    return Scenario(seed=seed, midpoint_h=15.0, door_events_h=(),
                    dropout_event_h=(4.0, 20.0), dropout_mode="nan")
