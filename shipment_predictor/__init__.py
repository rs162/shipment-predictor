"""
shipment_predictor
==================

Predict the optimal time to ship a box of apples out of cold storage, from the
room's ethylene signal (apples are climacteric: ethylene is the ripeness
signal). See the README for the full story.

Public surface:
    recommend(df)                  -> Recommendation     (predictor.py)
    generate_window(scenario)      -> (df, GroundTruth)  (data_generator.py)
    adapt_raw_to_schema(raw)       -> DataFrame  [STUB]   (adapter.py)
    HoltForecaster / GBMForecaster                        (models.py)
"""

from .schema import (
    ETHYLENE_SHIP_THRESHOLD_PPM,
    SCHEMA_COLUMNS,
    WINDOW_ROWS,
    validate_schema,
)
from .predictor import recommend, Recommendation
from .data_generator import generate_window, Scenario, GroundTruth
from .adapter import adapt_raw_to_schema, coerce_to_schema
from .models import HoltForecaster, GBMForecaster, build_models

__all__ = [
    "recommend",
    "Recommendation",
    "generate_window",
    "Scenario",
    "GroundTruth",
    "adapt_raw_to_schema",
    "coerce_to_schema",
    "HoltForecaster",
    "GBMForecaster",
    "build_models",
    "validate_schema",
    "SCHEMA_COLUMNS",
    "WINDOW_ROWS",
    "ETHYLENE_SHIP_THRESHOLD_PPM",
]

__version__ = "0.1.0"
