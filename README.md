# 🍎 Shipment Predictor

**Knowing the *perfect* day to ship a box of apples — before they over-ripen — by reading the air in the cold-storage room.**

Apples give off a gas called **ethylene** as they ripen — more gas means riper fruit. This project watches that gas with sensors and answers one practical question:

> ### *"Should we ship this fruit now, in a few hours, or wait?"*

Ship too early and apples arrive unripe. Ship too late and they arrive bruised, soft, or spoiled — a rejected truckload. The goal is to hit the narrow sweet spot in between.

```python
from shipment_predictor import recommend

rec = recommend(sensor_data)   # last 24 hours of readings
print(rec)
# [SHIP IN ~X HOURS] eta=4.4h  confidence=45%  flags=['DOOR_OPEN_DETECTED']
```

![What the model sees and decides](assets/recommendation.png)

*The model reads 24 hours of sensor data (grey), cleans out bad readings (green), watches the ripeness gas climb toward the red "ready to ship" line, and prints its recommendation in the box — top left.*

---

## 🧭 The 30-second version

| | |
|---|---|
| **Problem** | Decide the best moment to ship cold-stored apples. |
| **Signal** | Ethylene gas in the room = how ripe the fruit is. |
| **Input** | A rolling 24-hour window of sensor data (temperature, humidity, CO₂, gas, door sensor). |
| **Output** | `SHIP NOW` / `SHIP IN ~X HOURS` / `NOT YET` / `DATA UNRELIABLE — HOLD`, plus a confidence score. |
| **The hard part** | Making sure a *glitchy sensor* or an *open door* never triggers a wrong, expensive shipping call. |
| **The result** | A simple, interpretable model beat a fancy one — and the project says so honestly. |

---

## 🎯 What this project demonstrates

This is a small project built to show how I approach a real forecasting problem end-to-end:

- **🏗️ Clean architecture** — one well-defined data format that the whole system is built around, so swapping in real hardware is a *single-function* change.
- **🛡️ Defensive engineering** — the interesting part isn't the forecast, it's refusing to make a bad call when the data is corrupted. Real sensors drop offline and doors get left open; the system handles both.
- **📊 Honest model comparison** — I pit a simple classical model against a trendy machine-learning one, measure them fairly, and report that **the simple one won**. No overselling.
- **🔬 Rigorous validation** — no shortcuts: time-aware testing that never lets the model "peek at the future," and a cost measure that knows shipping *late* is worse than shipping *early*.
- **📖 Readable code** — transparent and commented throughout, chosen over clever. Every module has a purpose stated at the top.

---

## 🔍 The interesting problem: don't get fooled by bad data

A naive version of this is trivial — *"draw a line, see when the gas crosses it."* What makes it real is everything that can go wrong with the sensors:

**🚪 Someone opens the storage-room door.**
Warm outside air rushes in. Temperature jumps, humidity drops, and the ripeness gas briefly *dilutes* — it looks like the fruit suddenly got **less** ripe. A naive model panics and delays the shipment. This system recognizes the door event and ignores the false dip.

**📡 The Wi-Fi or a sensor drops out.**
You get missing readings, or a sensor freezes and repeats the same number over and over. This system spots dead data and **won't forecast ripening from a sensor that isn't actually reporting.**

**🛑 And when in doubt, it stops.**
If too much of the data is untrustworthy, it returns **`DATA UNRELIABLE — HOLD`** instead of guessing. In a food-safety decision, an honest *"I don't know"* beats a confident wrong answer.

> In testing against known glitches, the detector caught **100% of door-open and dropout events with zero false alarms.**

---

## 🤖 Two models, and an honest winner

The forecasting task: watch the gas trend and predict *when* it will cross the "ready" line.

| | 🪶 **Simple model** | 🧠 **Fancy model** |
|---|---|---|
| Method | Holt's exponential smoothing (a classic) | XGBoost (gradient-boosted trees, modern ML) |
| Complexity | 2 knobs | hundreds of decision trees |
| Accuracy (avg error) | **1.5 hours** ✅ | 1.9 hours |

**The simple model won.** With only a few hundred data points per window, the classic two-parameter model predicted the shipping time *more accurately* than the heavyweight ML model — at a fraction of the complexity and cost.

That's the headline finding, and it's a deliberate one: **the right answer isn't always the fanciest tool.** The project ships the simple model and keeps the fancy one as a benchmark that didn't earn its keep here. ([Full write-up of why](#-how-its-tested-no-shortcuts).)

---

## 🔬 How it's tested (no shortcuts)

- **Time-aware testing.** Models are trained on earlier data and tested on later data, sliding forward through time (*walk-forward validation*). Never a random split — that would let the model cheat by seeing the future.
- **The right yardstick.** Accuracy is measured in **hours of error** on the predicted shipping time — the thing that actually matters operationally.
- **Asymmetric costs.** Shipping *late* (spoiled fruit) is penalized **3× harder** than shipping *early* (slightly unripe but sellable), because in the real world those mistakes aren't equally bad.
- **The data is synthetic but honest.** Because the project generates its own test data, it knows the exact "true" answer for every window — which is what makes fair scoring possible.

---

## 🚀 Try it yourself

```bash
git clone https://github.com/rgemso5/shipment-predictor.git
cd shipment-predictor

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python demo.py     # runs the whole story: recommendations, model comparison, plot
pytest -q          # runs the test suite
```

`demo.py` is fully reproducible and prints the recommendations, the model
comparison table, the anomaly-detector scores, and saves the plot to
`assets/recommendation.png`.

---

## 🔌 Plugging in real sensors

The whole system is built around **one data format**, and there's exactly **one
place** real hardware connects: a single function called
[`adapt_raw_to_schema`](shipment_predictor/adapter.py). Map your sensor
platform's output (MQTT, CSV, vendor API…) onto the standard columns there, and
everything else works unchanged — no other code touches the data source.

---

## 🗂️ How the code is organized

```
shipment_predictor/
├── schema.py          ← the data format everything depends on (+ the ship threshold)
├── adapter.py         ← 🔌 real sensors plug in HERE (one function)
├── data_generator.py  ← makes realistic test data with known correct answers
├── anomalies.py       ← catches open doors & dead sensors, repairs or holds
├── features.py        ← engineered inputs for the ML model
├── models.py          ← the simple model + the fancy model
├── predictor.py       ← recommend(data) → a shipping decision   ⭐ main entry point
├── validation.py      ← the honest scoring described above
└── plotting.py        ← the chart
demo.py                ← run this first
tests/                 ← automated tests
```

**Start here:** [`predictor.py`](shipment_predictor/predictor.py) for the decision
logic, or just run `python demo.py`.

---

## 📝 Honest scope

This is a **portfolio / reference project**. The sensor data is realistic but
simulated, and the ripeness threshold and confidence score are sensible
illustrations rather than values calibrated against a real orchard. The
priorities here are clean architecture, honest validation, and readable code —
the things that carry over to any real forecasting problem.

---

<sub>MIT licensed. Built as a demonstration of practical time-series forecasting and defensive data engineering.</sub>
