"""
adapter.py -- REAL SENSOR-PLATFORM DATA PLUGS IN HERE
=====================================================

This is the single seam between the outside world and the model. The entire
rest of the codebase is written against the schema in ``schema.py`` and knows
nothing about your hardware. To go from "demo on synthetic data" to "running
on a real cold room", you fill in exactly one function: ``adapt_raw_to_schema``.

Design rule enforced by this layout:

    raw vendor payload  --->  [ adapter ]  --->  schema-compliant DataFrame
                                                  |
                                                  v
                              everything else (anomalies, features, models,
                              predictor) depends only on the schema.

Because the dependency only ever points *toward* the schema, you can swap an
MQTT feed for a CSV dump for a REST API by rewriting this file alone.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from . import schema


def adapt_raw_to_schema(raw: Any) -> pd.DataFrame:
    """Map a raw sensor-platform payload onto the project's data contract.

    >>> ====================================================================
    >>> THIS IS A PLACEHOLDER. Implement it for your sensor platform.
    >>> ====================================================================

    The rest of the system calls this function and expects back a DataFrame
    that passes ``schema.validate_schema``. You are responsible for:

      1. Parsing ``raw`` (whatever your platform emits -- JSON, a vendor SDK
         object, a CSV path, a list of MQTT messages, a DB cursor, ...).
      2. Renaming/translating fields to the canonical column names in
         ``schema.py`` (e.g. vendor "C2H4_ppb" -> ``ethylene_ppm``, dividing
         by 1000 to convert ppb to ppm).
      3. Producing one row per 5-minute sample, timestamp-sorted, with the
         columns ``schema.SCHEMA_COLUMNS``.
      4. Doing UNIT CONVERSION and CLOCK ALIGNMENT here -- not downstream.
         Resample/snap irregular sensor timestamps onto the 5-minute grid.

    Do NOT clean anomalies here. Missing rows, flatlines and door-open dips
    are deliberately passed through so the anomaly detector can see and reason
    about them. The adapter's job is *translation*, not *judgement*.

    A worked example of what the body typically looks like::

        records = []
        for msg in raw["readings"]:                 # vendor-specific shape
            records.append({
                schema.TIMESTAMP: pd.to_datetime(msg["ts"], unit="s"),
                schema.ETHYLENE:  msg["C2H4_ppb"] / 1000.0,   # ppb -> ppm
                schema.TEMP:      msg["temperature"],
                schema.HUMIDITY:  msg["rh"],
                schema.CO2:       msg["co2"],
                schema.DOOR_OPEN: int(msg["door_contact"] == "OPEN"),
            })
        df = pd.DataFrame.from_records(records)
        df = df.sort_values(schema.TIMESTAMP).reset_index(drop=True)
        return coerce_to_schema(df)   # validate + canonical column order

    Until you implement it, calling this raises -- loudly and on purpose -- so
    a half-wired integration can never silently feed garbage to the model.
    """
    raise NotImplementedError(
        "adapt_raw_to_schema() is a stub. Implement your sensor-platform "
        "mapping here so it returns a DataFrame matching schema.SCHEMA_COLUMNS. "
        "See the docstring for a worked example."
    )


def coerce_to_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise an already-roughly-correct DataFrame to the contract.

    Convenience helper for adapter implementations (and the synthetic
    generator): enforces column dtypes/order and validates. Use it as the last
    line of your ``adapt_raw_to_schema`` once fields are renamed.
    """
    df = df.copy()
    df[schema.TIMESTAMP] = pd.to_datetime(df[schema.TIMESTAMP])
    for col in schema.SENSOR_CHANNELS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    # Keep door_open nullable-but-binary; leave NaNs for the detector to flag.
    df[schema.DOOR_OPEN] = pd.to_numeric(df[schema.DOOR_OPEN], errors="coerce")
    df = df.sort_values(schema.TIMESTAMP).reset_index(drop=True)
    return schema.validate_schema(df)
