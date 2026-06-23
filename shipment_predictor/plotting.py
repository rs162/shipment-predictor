"""
plotting.py -- THE ONE FIGURE THAT TELLS THE STORY
==================================================

Plots ethylene over the 24h window with:
  * the configurable ship threshold as a horizontal line,
  * detected door-open and sensor-dropout regions shaded,
  * the cleaned (anomaly-repaired) trace the model actually used,
  * the predicted crossing time and the final recommendation annotated.

Uses a non-interactive backend so it works headless (CI, servers).
"""

from __future__ import annotations

from typing import Optional

import matplotlib
matplotlib.use("Agg")              # headless-safe; must precede pyplot import
import matplotlib.pyplot as plt    # noqa: E402
import numpy as np                 # noqa: E402

from . import anomalies, schema    # noqa: E402
from .predictor import Recommendation  # noqa: E402


def _shade_regions(ax, times, mask, color, label):
    """Shade contiguous True runs of ``mask`` and label the first one."""
    if not mask.any():
        return
    in_run = False
    start = 0
    labelled = False
    for i, flag in enumerate(np.append(mask, False)):
        if flag and not in_run:
            in_run, start = True, i
        elif not flag and in_run:
            ax.axvspan(times[start], times[min(i, len(times) - 1)],
                       color=color, alpha=0.18,
                       label=None if labelled else label)
            in_run, labelled = False, True


def plot_window(df, rec: Recommendation, *, truth=None,
                threshold: float = schema.ETHYLENE_SHIP_THRESHOLD_PPM,
                title: Optional[str] = None, save_path: Optional[str] = None):
    """Render the diagnostic figure. Returns the matplotlib Figure."""
    times = df[schema.TIMESTAMP]
    raw_eth = df[schema.ETHYLENE].to_numpy(dtype=float)
    report = anomalies.assess_window(df)

    fig, ax = plt.subplots(figsize=(11, 6))

    # Raw vs. cleaned ethylene.
    ax.plot(times, raw_eth, color="#b0b0b0", lw=1.0,
            label="raw ethylene (as measured)")
    clean = rec.detail.get("clean_ethylene")
    if clean is not None:
        ax.plot(times, clean, color="#1f6f3f", lw=2.0,
                label="cleaned ethylene (model input)")

    # Optional ground-truth curve when plotting synthetic data.
    if truth is not None and getattr(truth, "clean_ethylene", None) is not None:
        ax.plot(times, truth.clean_ethylene, color="#1f6f3f", lw=1.0,
                ls=":", alpha=0.7, label="true (noise-free) curve")

    # Threshold line.
    ax.axhline(threshold, color="#c0392b", ls="--", lw=1.5,
               label=f"ship threshold = {threshold} ppm")

    # Anomaly shading.
    _shade_regions(ax, times, report.door_mask, "#e67e22", "door-open detected")
    _shade_regions(ax, times, report.dropout_mask, "#7f8c8d",
                   "sensor dropout detected")

    # Predicted crossing marker.
    if rec.predicted_crossing_time is not None and rec.hours_to_ship:
        ax.axvline(rec.predicted_crossing_time, color="#2980b9", ls="-.", lw=1.5,
                   label="predicted crossing")

    # Recommendation annotation box.
    eta = (f"{rec.hours_to_ship:.1f} h" if rec.hours_to_ship is not None
           else "n/a")
    box = (f"RECOMMENDATION: {rec.status}\n"
           f"hours to ship: {eta}\n"
           f"confidence: {rec.confidence:.0%}\n"
           f"flags: {', '.join(rec.flags) if rec.flags else 'none'}")
    ax.text(0.015, 0.97, box, transform=ax.transAxes, va="top", ha="left",
            fontsize=9, family="monospace",
            bbox=dict(boxstyle="round", fc="#fdf6e3", ec="#586e75", alpha=0.95))

    ax.set_xlabel("time")
    ax.set_ylabel("ethylene (ppm)")
    ax.set_title(title or "Apple cold-storage ethylene -> shipping decision")
    ax.legend(loc="lower right", fontsize=8, framealpha=0.9)
    ax.grid(True, alpha=0.25)
    fig.autofmt_xdate()
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=130)
    return fig
