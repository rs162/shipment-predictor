"""
validation.py -- HONEST, LEAKAGE-FREE EVALUATION
================================================

Two things get validated here, separately:

1. THE FORECASTER -- how accurately does each model predict the threshold
   crossing TIME?  We use WALK-FORWARD (rolling-origin) cross-validation: train
   on [start .. origin], forecast forward, predict the crossing, compare to the
   known truth, then slide the origin forward and repeat. Never a random split
   -- that would let the model peek at the future, which is meaningless for a
   forecasting task.

   Primary metric: MAE in HOURS (predicted crossing vs. true crossing).

   We also report an ASYMMETRIC cost. Shipping LATE (overripe / spoiled fruit,
   rejected loads) is worse than shipping EARLY (slightly unripe, still
   sellable). A model that predicts the crossing later than reality leads to
   late shipping, so positive errors are penalised more heavily than negative
   ones (see W_EARLY / W_LATE).

2. THE ANOMALY DETECTOR -- we inject windows with KNOWN door/dropout events and
   measure detection rate (recall against ground truth) and false-alarm rate.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from . import anomalies, data_generator, schema
from .models import Forecaster, build_models

# --- asymmetric error weights (document the food-economics rationale) ------
# Cost units are "equivalent hours of error". Late is 3x as costly as early.
W_EARLY = 1.0   # predicted crossing earlier than truth -> ship unripe
W_LATE = 3.0    # predicted crossing later than truth   -> ship overripe/spoiled


def asymmetric_cost(pred_hours: float, true_hours: float) -> float:
    """Weighted absolute error. Positive error (too late) costs more."""
    err = pred_hours - true_hours
    return W_LATE * err if err > 0 else W_EARLY * (-err)


@dataclass
class ForecastScore:
    model_name: str
    n_evals: int
    mae_hours: float            # primary metric
    weighted_mae: float         # asymmetric cost (mean)
    bias_hours: float           # mean signed error (+ = predicts too late)


def walk_forward_window(
    model: Forecaster,
    series: np.ndarray,
    true_crossing_hours: float,
    *,
    min_train_hours: float = 8.0,
    step_hours: float = 1.0,
) -> list[tuple[float, float]]:
    """Rolling-origin evaluation within a single window.

    For each origin (from ``min_train_hours`` up to just before the true
    crossing), fit on data so far and predict the crossing time. Returns a list
    of (predicted_hours_from_start, true_hours_from_start) pairs.
    """
    results = []
    sps = schema.SAMPLES_PER_HOUR
    min_train = int(min_train_hours * sps)
    step = max(1, int(step_hours * sps))
    # Only score origins strictly before the true crossing -- predicting the
    # past is not the job.
    last_origin = int(true_crossing_hours * sps)

    for origin in range(min_train, min(last_origin, len(series)), step):
        train = series[: origin + 1]
        try:
            model.fit(train)
            crossing_from_origin = model.predict_crossing_hours()
        except Exception:
            continue
        if crossing_from_origin is None:
            continue
        origin_hours = origin * schema.SAMPLE_INTERVAL_MIN / 60.0
        pred_abs = origin_hours + crossing_from_origin
        results.append((pred_abs, true_crossing_hours))
    return results


def evaluate_forecasters(
    n_windows: int = 6,
    seed0: int = 100,
) -> list[ForecastScore]:
    """Walk-forward CV for every model across several independent windows."""
    # Windows whose true crossing sits inside the observed window, so origins
    # before the crossing exist.
    windows = []
    for k in range(n_windows):
        sc = data_generator.scenario_ripening_in_window(seed=seed0 + k)
        sc.midpoint_h = 15.0 + (k % 4)        # vary crossing time across windows
        df, truth = data_generator.generate_window(sc)
        if truth.true_crossing_hours is None:
            continue
        # Repair anomalies first -- the forecaster always runs on cleaned data.
        report = anomalies.assess_window(df)
        clean = anomalies.clean_ethylene(df, report).to_numpy()
        windows.append((clean, truth.true_crossing_hours))

    scores = []
    for model in build_models():
        errors, costs, signed = [], [], []
        for clean, true_h in windows:
            for pred_abs, true_abs in walk_forward_window(model, clean, true_h):
                err = pred_abs - true_abs
                errors.append(abs(err))
                signed.append(err)
                costs.append(asymmetric_cost(pred_abs, true_abs))
        n = len(errors)
        scores.append(ForecastScore(
            model_name=model.name,
            n_evals=n,
            mae_hours=float(np.mean(errors)) if n else float("nan"),
            weighted_mae=float(np.mean(costs)) if n else float("nan"),
            bias_hours=float(np.mean(signed)) if n else float("nan"),
        ))
    return scores


# ---------------------------------------------------------------------------
# Anomaly-detector validation
# ---------------------------------------------------------------------------
@dataclass
class DetectorScore:
    event_type: str
    n_windows: int
    detection_rate: float       # recall: fraction of true events caught
    false_alarm_rate: float     # fraction of clean windows with a false flag


def _overlaps(mask: np.ndarray, events: list[tuple[int, int]]) -> bool:
    """True if the boolean mask overlaps any (start, end) event interval."""
    return any(mask[i0:i1].any() for (i0, i1) in events if i1 > i0)


def evaluate_detector(n_windows: int = 12, seed0: int = 500) -> list[DetectorScore]:
    """Inject known door/dropout events; measure recall and false alarms."""
    door_hits = door_total = 0
    drop_hits = drop_total = 0
    door_false = drop_false = clean_total = 0

    for k in range(n_windows):
        # Half the windows carry a real event; half are clean controls used to
        # estimate the false-alarm rate.
        has_event = k % 2 == 0
        if has_event:
            sc = data_generator.Scenario(
                seed=seed0 + k,
                door_events_h=((7.0, 7.5),),
                dropout_event_h=(13.0, 13.75),
                dropout_mode="flatline",
            )
        else:
            sc = data_generator.Scenario(
                seed=seed0 + k, door_events_h=(), dropout_event_h=None,
            )
        df, truth = data_generator.generate_window(sc)
        report = anomalies.assess_window(df)

        if truth.door_events:
            door_total += 1
            door_hits += int(_overlaps(report.door_mask, truth.door_events))
        if truth.dropout_events:
            drop_total += 1
            drop_hits += int(_overlaps(report.dropout_mask, truth.dropout_events))

        if not has_event:
            clean_total += 1
            door_false += int(report.door_mask.any())
            drop_false += int(report.dropout_mask.any())

    return [
        DetectorScore(
            event_type="door_open",
            n_windows=door_total,
            detection_rate=door_hits / door_total if door_total else float("nan"),
            false_alarm_rate=door_false / clean_total if clean_total else float("nan"),
        ),
        DetectorScore(
            event_type="sensor_dropout",
            n_windows=drop_total,
            detection_rate=drop_hits / drop_total if drop_total else float("nan"),
            false_alarm_rate=drop_false / clean_total if clean_total else float("nan"),
        ),
    ]
