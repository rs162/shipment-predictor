# 🍎 Shipment Predictor — when to ship apples out of cold storage

A small, self-contained **time-series forecasting** project that decides the
*optimal moment to ship a box of apples* out of cold storage, using the room's
**ethylene** signal as the ripeness indicator.

Apples are [climacteric fruit](https://en.wikipedia.org/wiki/Climacteric_(botany)):
as they ripen they emit ethylene autocatalytically, so the **ethylene
concentration in the storage room is a direct, measurable ripeness signal**.
Ship too early and the fruit arrives unripe; ship too late and it arrives
overripe or spoiled. The job is to land inside the narrow optimal window.

This repo ingests a rolling **24-hour window of multivariate sensor data** and
returns a shipping recommendation:

```python
from shipment_predictor import recommend, generate_window, Scenario

df, _ = generate_window(Scenario())          # a synthetic 24h window (288 rows)
rec = recommend(df)
print(rec)
# [SHIP IN ~X HOURS] eta=4.4h confidence=45% flags=['DOOR_OPEN_DETECTED']
```

![diagnostic plot](assets/recommendation.png)

> Grey = raw ethylene as measured (note the sharp **door-open dip** ~08:00 and
> the **sensor flatline** ~12:00). Green = the cleaned trace the model actually
> uses — both artefacts repaired. Red dashed = the configurable ship threshold.

---

## Why this is interesting (the engineering, not just the ML)

The naive version of this problem — "fit a curve, see when it crosses a line" —
is a few lines of code. What makes it real is everything that stops a **bad
sensor reading from causing a bad, expensive ship call**:

- An **open door** dumps warm outside air into the room: temperature spikes,
  humidity drops, and ethylene shows a sharp *temporary dip* (dilution). A naive
  forecaster reads that dip as *"ripening reversed"* and delays shipping. ❌
- A **Wi-Fi / sensor dropout** leaves missing rows, NaNs, or a flatline of
  repeated values. Extrapolating ripening from dead data is worse than useless. ❌

So the pipeline detects and *repairs* these before forecasting, and if a window
is **too corrupted to trust, it refuses to guess** and returns
`DATA UNRELIABLE - HOLD`.

---

## The data contract (everything depends on this)

One schema, defined once in [`schema.py`](shipment_predictor/schema.py), is the
spine of the project. Every data source must produce exactly this:

| column          | meaning                                | units        |
|-----------------|----------------------------------------|--------------|
| `timestamp`     | sample time                            | datetime     |
| `ethylene_ppm`  | room ethylene (the ripeness signal)    | ppm          |
| `temp_c`        | air temperature                        | °C           |
| `humidity_pct`  | relative humidity                      | %            |
| `co2_ppm`       | CO₂ (respiration proxy)                | ppm          |
| `door_open`     | cold-room door state                   | 0 / 1        |

- **Sample rate:** every 5 minutes → a 24h window is **288 rows**.
- **Ship threshold:** a single configurable constant,
  `ETHYLENE_SHIP_THRESHOLD_PPM = 1.0`, at the top of `schema.py`. Tune it for
  your cultivar / buyer spec without touching any model code.

Because the model code depends **only** on this schema — never on the data
source — swapping synthetic data for a real sensor feed is a one-function change
(see below).

---

## Plugging in real sensor data

There is exactly **one seam** between your hardware and the model:
[`adapter.py → adapt_raw_to_schema(raw)`](shipment_predictor/adapter.py). It is a
documented stub. Fill it in to map your platform's payload (MQTT, CSV, vendor
REST, …) onto the schema columns — rename fields, convert units (e.g. ppb→ppm),
snap timestamps onto the 5-minute grid — and the rest of the system works
unchanged.

```python
# inside adapt_raw_to_schema(raw):
records = [{
    schema.TIMESTAMP: pd.to_datetime(msg["ts"], unit="s"),
    schema.ETHYLENE:  msg["C2H4_ppb"] / 1000.0,   # ppb -> ppm
    schema.TEMP:      msg["temperature"],
    schema.HUMIDITY:  msg["rh"],
    schema.CO2:       msg["co2"],
    schema.DOOR_OPEN: int(msg["door_contact"] == "OPEN"),
} for msg in raw["readings"]]
return coerce_to_schema(pd.DataFrame.from_records(records))
```

The adapter does **translation only** — it deliberately passes anomalies
through so the detector downstream can see them.

---

## The two models, and which one wins

The forecasting task: given the observed ethylene series, **forecast it forward
and predict when it crosses the threshold**.

| | **Baseline** | **Challenger** |
|---|---|---|
| Model | Holt's linear exponential smoothing | XGBoost gradient-boosted trees |
| Input | the raw series (level + trend) | engineered features: lags, rate-of-change, rolling slope/mean/std |
| Forecast | extrapolate the smoothed trend | recursive one-step-ahead on the **increment** |
| Parameters | 2 smoothing params | a few-hundred-tree ensemble |

A subtle point baked into the challenger: tree models **cannot predict outside
their training range**, so a recursive forecast of the *level* would plateau at
the highest value ever seen and never cross a higher threshold. The challenger
therefore forecasts the **increment** and accumulates it — which is what gives
it a fair shot at all (see
[`features.build_supervised`](shipment_predictor/features.py)).

### Result (walk-forward CV, see below)

```
model                     evals   MAE (h)     wMAE  bias (h)
----------------------------------------------------------
Holt (baseline)              32      1.54     4.56     +1.48
XGBoost (challenger)         32      1.95     5.70     +1.80
```

**The baseline wins.** On only a few hundred smooth, noisy samples per window,
the two-parameter classical model predicts the crossing time *more* accurately
than the gradient-boosted ensemble, at a tiny fraction of the complexity and
compute. The challenger has more ways to overfit and — because trees can't
extrapolate — it systematically lags the trend, shipping *later* (worse, given
the asymmetric cost below).

> **"The simple model was just as good" is a real, valid finding.** Here it's
> better. The honest engineering conclusion is to **ship Holt** and treat the
> GBM as a benchmark that didn't earn its added complexity on this data size.

---

## Validation methodology (no shortcuts)

### Forecaster — walk-forward (rolling-origin) cross-validation

**No random train/test splits** — that would let the model peek at the future,
which is meaningless for forecasting. Instead, for each window we train on
`[start … origin]`, forecast forward, predict the crossing, compare to the known
truth, then **slide the origin forward and repeat**. Code:
[`validation.walk_forward_window`](shipment_predictor/validation.py).

- **Primary metric:** MAE in **hours** — predicted vs. true threshold-crossing
  time.
- **Asymmetric error cost.** Shipping **late** (overripe, spoiled, rejected
  loads) is worse than shipping **early** (slightly unripe but sellable). A
  prediction *later* than truth drives late shipping, so positive errors are
  weighted **3×** the cost of negative ones (`W_LATE=3, W_EARLY=1`). The
  `wMAE` column reports this. Note both models have **positive bias** — they
  predict the crossing a touch late — which the asymmetric cost rightly
  penalises.

Because we generate the synthetic data, we **know** the true crossing time
exactly, which is what makes this scoring possible.

### Anomaly detector — validated separately against ground truth

We inject windows with **known** door/dropout events and score detection rate
(recall) against false alarms on clean control windows:

```
event               windows   detection   false-alarm
----------------------------------------------------
door_open                 6       100%           0%
sensor_dropout            6       100%           0%
```

---

## The output object

`recommend(df)` returns a self-contained, explainable
[`Recommendation`](shipment_predictor/predictor.py):

```python
Recommendation(
    status,                  # SHIP NOW | SHIP IN ~X HOURS | NOT YET | DATA UNRELIABLE - HOLD
    hours_to_ship,           # float, or None
    predicted_crossing_time, # pandas Timestamp, or None
    confidence,              # 0..1 heuristic (data quality × trend coherence × horizon trust)
    flags,                   # e.g. ['DOOR_OPEN_DETECTED', 'SENSOR_DROPOUT_DETECTED']
)
```

---

## Project layout

```
shipment_predictor/
├── schema.py          # THE DATA CONTRACT + the configurable ship threshold
├── adapter.py         # <-- real sensor-platform data plugs in HERE (one stub)
├── data_generator.py  # synthetic 24h windows with known ground truth + anomalies
├── anomalies.py       # door-open & dropout detection + repair; reliability gate
├── features.py        # lags / rate-of-change / rolling slope (challenger only)
├── models.py          # Holt baseline + XGBoost challenger (one interface)
├── predictor.py       # recommend(df) -> Recommendation   (public entry point)
├── validation.py      # walk-forward CV + asymmetric cost + detector scoring
└── plotting.py        # the diagnostic figure
demo.py                # runs the whole story end to end
tests/                 # pytest: contract + decision-logic + anomaly tests
```

---

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python demo.py          # recommendations + model comparison + detector scores + plot
pytest -q               # tests
```

`demo.py` is fully reproducible (fixed seeds, fixed reference start time) and
writes the figure to `assets/recommendation.png`.

---

## Notes, scope & honest limitations

- The synthetic generator is a **plausible illustration**, not a calibrated
  physiological model. The ethylene threshold, logistic parameters, and anomaly
  magnitudes are reasonable but illustrative — real deployments should
  re-calibrate against measured data.
- The confidence score is a transparent **heuristic**, not a calibrated
  probability. The point is explainability; a production system would calibrate
  it against realised outcomes.
- This is a **portfolio / reference** project: clarity and honest validation are
  prioritised over squeezing out the last fraction of accuracy.
