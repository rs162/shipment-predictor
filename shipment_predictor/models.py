"""
models.py -- TWO FORECASTERS, ONE INTERFACE
===========================================

The task: given the observed ethylene series so far, forecast it forward and
predict WHEN it crosses the ship threshold. We build two models behind the
same tiny interface so the validation harness can score them identically:

  BASELINE  -- Holt's linear exponential smoothing (classical, interpretable).
               Two parameters (level + trend). No feature engineering. This is
               the bar the challenger has to clear.

  CHALLENGER -- Gradient-boosted trees (XGBoost) on engineered features
               (lags, rate-of-change, rolling slope/mean/std). Learns a
               one-step-ahead map, then forecasts recursively.

Shared interface (see :class:`Forecaster`):
    fit(series)                     -> self
    forecast(n_steps)               -> np.ndarray of future values
    predict_crossing_hours(...)     -> float | None  (hours from series end)

Both forecast in *sample* steps (5 min each); the crossing helper converts to
hours. Crossing time is interpolated between bracketing steps for sub-sample
resolution.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from statsmodels.tsa.holtwinters import Holt

from . import features, schema


def _crossing_step(forecast: np.ndarray, last_obs: float,
                   threshold: float) -> Optional[float]:
    """Fractional step index at which the forecast first reaches threshold.

    ``last_obs`` is the final observed value (step 0 of the future). Returns
    None if the threshold is not reached within the forecast horizon.
    """
    prev = last_obs
    for i, val in enumerate(forecast):
        if val >= threshold:
            # Interpolate between prev (at step i, value before) and val.
            if val == prev:
                return float(i)
            frac = (threshold - prev) / (val - prev)
            return float(i + frac)  # i steps + fractional position
        prev = val
    return None


class Forecaster:
    """Common interface; subclasses implement ``fit`` and ``forecast``."""

    name = "base"

    def fit(self, series: np.ndarray) -> "Forecaster":  # pragma: no cover
        raise NotImplementedError

    def forecast(self, n_steps: int) -> np.ndarray:      # pragma: no cover
        raise NotImplementedError

    def predict_crossing_hours(
        self,
        threshold: float = schema.ETHYLENE_SHIP_THRESHOLD_PPM,
        horizon_hours: float = schema.FORECAST_HORIZON_HOURS,
    ) -> Optional[float]:
        """Hours from the end of the fitted series until threshold crossing.

        Returns 0.0 if already at/above threshold, or None if no crossing
        within ``horizon_hours``.
        """
        last_obs = float(self._series[-1])
        if last_obs >= threshold:
            return 0.0
        n_steps = int(round(horizon_hours * schema.SAMPLES_PER_HOUR))
        fc = self.forecast(n_steps)
        step = _crossing_step(fc, last_obs, threshold)
        if step is None:
            return None
        return (step + 1) * schema.SAMPLE_INTERVAL_MIN / 60.0


class HoltForecaster(Forecaster):
    """BASELINE: Holt's linear (double) exponential smoothing.

    Models level + trend with two smoothing parameters. It extrapolates the
    recent local trend forward -- well suited to a monotonic ripening rise,
    and almost nothing to overfit, which is exactly why it is a strong baseline
    on small per-window data.
    """

    name = "Holt (baseline)"

    def __init__(self, damped: bool = False):
        self.damped = damped
        self._series: Optional[np.ndarray] = None
        self._fit = None

    def fit(self, series: np.ndarray) -> "HoltForecaster":
        self._series = np.asarray(series, dtype=float)
        # optimized=True lets statsmodels pick the smoothing parameters by MLE.
        self._fit = Holt(self._series, damped_trend=self.damped).fit(
            optimized=True
        )
        return self

    def forecast(self, n_steps: int) -> np.ndarray:
        return np.asarray(self._fit.forecast(n_steps), dtype=float)


class GBMForecaster(Forecaster):
    """CHALLENGER: gradient-boosted trees on engineered features.

    Learns a one-step-ahead regressor of the ethylene INCREMENT,
    f(features_t) -> (ethylene_{t+1} - ethylene_t), then forecasts recursively:
    predict the next increment, add it, recompute features, repeat. Modelling
    the increment (rather than the level) is what lets a tree model forecast
    above its training range -- without it, the recursive forecast would
    plateau at the highest observed value and never cross the threshold. Trees
    can capture non-linear curvature a linear trend cannot -- the open question
    (answered in validation) is whether that buys anything on only a few
    hundred smooth, noisy samples.
    """

    name = "XGBoost (challenger)"

    def __init__(self, n_estimators: int = 200, max_depth: int = 3,
                 learning_rate: float = 0.05):
        # Deliberately small/shallow: tiny windows overfit deep ensembles fast.
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self._series: Optional[np.ndarray] = None
        self._model = None

    def fit(self, series: np.ndarray) -> "GBMForecaster":
        from xgboost import XGBRegressor  # imported lazily to keep import cheap

        self._series = np.asarray(series, dtype=float)
        X, y = features.build_supervised(self._series)
        X = X[features.feature_names()]
        self._model = XGBRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=1.0,
            objective="reg:squarederror",
            n_jobs=1,
            verbosity=0,
        )
        self._model.fit(X, y)
        return self

    def forecast(self, n_steps: int) -> np.ndarray:
        import pandas as pd

        cols = features.feature_names()
        rolling = list(self._series)           # grows as we predict forward
        preds = []
        for _ in range(n_steps):
            t = len(rolling) - 1
            row = features.feature_row(np.asarray(rolling), t)
            X = pd.DataFrame([row])[cols]
            delta = float(self._model.predict(X)[0])
            # Ripening accumulates ethylene; clamp negative increments so a
            # noisy prediction can't make the recursive forecast drift backward.
            delta = max(delta, 0.0)
            nxt = rolling[-1] + delta
            rolling.append(nxt)
            preds.append(nxt)
        return np.asarray(preds, dtype=float)


def build_models() -> list[Forecaster]:
    """The two competitors, in reporting order."""
    return [HoltForecaster(), GBMForecaster()]
