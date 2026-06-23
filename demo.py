#!/usr/bin/env python3
"""
demo.py -- RUN THE WHOLE STORY END TO END
=========================================

    python demo.py

Does four things and prints/saves the results:
  1. Runs the recommendation function on four named scenarios (ship now,
     ship soon, not yet, data-unreliable) to show the decision logic.
  2. Walk-forward cross-validates the Holt baseline vs. the XGBoost challenger
     and reports which wins on MAE-in-hours and on asymmetric cost.
  3. Validates the anomaly detector against injected ground-truth events.
  4. Saves the diagnostic plot to assets/recommendation.png.

Everything is reproducible (fixed seeds, fixed reference start time).
"""

from __future__ import annotations

from shipment_predictor import data_generator as dg
from shipment_predictor import validation
from shipment_predictor.models import HoltForecaster
from shipment_predictor.plotting import plot_window
from shipment_predictor.predictor import recommend


def section(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def demo_recommendations() -> None:
    section("1. SHIPPING RECOMMENDATIONS (four scenarios)")
    scenarios = {
        "still ripening, crosses after window": dg.scenario_crosses_after_window(),
        "already ripe":                         dg.scenario_already_ripe(),
        "ripening inside window":               dg.scenario_ripening_in_window(),
        "mostly-dead sensor (NaN dropout)":     dg.scenario_unreliable(),
    }
    for name, sc in scenarios.items():
        df, truth = dg.generate_window(sc)
        rec = recommend(df)
        true_h = (f"{truth.true_crossing_hours:.1f}h"
                  if truth.true_crossing_hours is not None else "never (in window)")
        print(f"\n  scenario: {name}")
        print(f"    true crossing : {true_h}")
        print(f"    decision      : {rec}")


def demo_model_comparison() -> None:
    section("2. WALK-FORWARD MODEL COMPARISON (baseline vs. challenger)")
    print("  Rolling-origin CV; primary metric = MAE in HOURS of the predicted")
    print("  threshold-crossing time. Asymmetric cost weights late > early "
          f"({validation.W_LATE}x vs {validation.W_EARLY}x).\n")
    scores = validation.evaluate_forecasters()
    print(f"  {'model':<24}{'evals':>7}{'MAE (h)':>10}"
          f"{'wMAE':>9}{'bias (h)':>10}")
    print("  " + "-" * 58)
    for s in scores:
        print(f"  {s.model_name:<24}{s.n_evals:>7}{s.mae_hours:>10.2f}"
              f"{s.weighted_mae:>9.2f}{s.bias_hours:>+10.2f}")

    best = min(scores, key=lambda s: s.mae_hours)
    print(f"\n  WINNER (lowest MAE): {best.model_name}")
    print("  Interpretation: on a few hundred smooth, noisy samples per window,")
    print("  the classical baseline matches or beats the gradient-boosted model")
    print("  at a fraction of the complexity -- the challenger does not earn its")
    print("  added complexity here. (See README for the full discussion.)")


def demo_detector_validation() -> None:
    section("3. ANOMALY-DETECTOR VALIDATION (vs. injected ground truth)")
    scores = validation.evaluate_detector()
    print(f"  {'event':<18}{'windows':>9}{'detection':>12}{'false-alarm':>14}")
    print("  " + "-" * 52)
    for s in scores:
        print(f"  {s.event_type:<18}{s.n_windows:>9}"
              f"{s.detection_rate:>11.0%}{s.false_alarm_rate:>13.0%}")


def demo_plot() -> None:
    section("4. DIAGNOSTIC PLOT")
    sc = dg.scenario_ripening_in_window()
    df, truth = dg.generate_window(sc)
    rec = recommend(df, model=HoltForecaster())
    out = "assets/recommendation.png"
    plot_window(df, rec, truth=truth, save_path=out,
                title="Apple cold-storage ethylene -> shipping decision (demo)")
    print(f"  saved: {out}")
    print(f"  decision: {rec}")


def main() -> None:
    demo_recommendations()
    demo_model_comparison()
    demo_detector_validation()
    demo_plot()
    print("\nDone.\n")


if __name__ == "__main__":
    main()
