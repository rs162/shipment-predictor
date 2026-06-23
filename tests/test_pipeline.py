"""
Lightweight tests that double as executable documentation of the contract.

    pytest -q
"""

import numpy as np
import pandas as pd

from shipment_predictor import data_generator as dg
from shipment_predictor import schema
from shipment_predictor.anomalies import assess_window
from shipment_predictor.predictor import recommend


def test_generated_window_matches_schema():
    df, truth = dg.generate_window(dg.scenario_ripening_in_window())
    # Shape contract.
    validated = schema.validate_schema(df, strict_length=True)
    assert list(validated.columns) == schema.SCHEMA_COLUMNS
    assert len(validated) == schema.WINDOW_ROWS
    assert truth.true_crossing_hours is not None


def test_already_ripe_says_ship_now():
    df, _ = dg.generate_window(dg.scenario_already_ripe())
    rec = recommend(df)
    assert rec.status == schema.STATUS_SHIP_NOW
    assert rec.hours_to_ship == 0.0


def test_future_crossing_says_ship_soon():
    df, _ = dg.generate_window(dg.scenario_crosses_after_window())
    rec = recommend(df)
    assert rec.status in (schema.STATUS_SHIP_SOON, schema.STATUS_SHIP_NOW)
    assert rec.hours_to_ship is not None


def test_corrupted_window_is_held_not_guessed():
    df, _ = dg.generate_window(dg.scenario_unreliable())
    rec = recommend(df)
    assert rec.status == schema.STATUS_HOLD
    assert rec.hours_to_ship is None


def test_door_open_dip_is_not_read_as_un_ripening():
    # A window with a door event should still be modeled on a cleaned trace in
    # which the dilution DIP has been repaired -- not read as "un-ripening".
    df, truth = dg.generate_window(dg.scenario_ripening_in_window())
    report = assess_window(df)
    assert "DOOR_OPEN_DETECTED" in report.flags

    rec = recommend(df)
    clean = np.asarray(rec.detail["clean_ethylene"])
    raw = df[schema.ETHYLENE].to_numpy(dtype=float)

    # Within the injected door window, the repaired ethylene must sit well
    # above the diluted raw reading (the sharp dip is gone).
    i0, i1 = truth.door_events[0]
    assert clean[i0:i1].mean() > raw[i0:i1].mean() + 0.05

    # The underlying trend must rise overall with no large reversal. A door dip
    # read as "un-ripening" would show up as a big negative step in the trend.
    trend = pd.Series(clean).rolling(schema.SAMPLES_PER_HOUR).mean().dropna().to_numpy()
    assert trend[-1] - trend[0] > 0.5          # clear net ripening
    assert np.diff(trend).min() > -0.05        # no sharp sustained reversal


def test_schema_rejects_bad_door_values():
    df, _ = dg.generate_window(dg.scenario_already_ripe())
    df = df.copy()
    df.loc[0, schema.DOOR_OPEN] = 5  # not binary
    try:
        schema.validate_schema(df)
        assert False, "expected ValueError for non-binary door_open"
    except ValueError:
        pass
