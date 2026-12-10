# AeroSense DL — Deep Learning-Based Air Quality Prediction Using Environmental Sensor Data

**Track A · Environmental Monitoring.** Deep learning models (LSTM, BiLSTM + temporal attention,
Transformer) forecast the **CPCB Air Quality Index 1–24 hours ahead** from a five-station
campus IoT sensor network measuring **PM2.5, PM10, CO, NO₂, SO₂, O₃, temperature, humidity,
wind and rainfall**. The project evaluates the models with **MAE, RMSE, R², MAPE and prediction
accuracy** (AQI-category accuracy and ±10 % accuracy) on a full unseen year. It then runs a
**failure-mode analysis** of sensor noise, spikes, missing values, outages, calibration drift,
humidity bias, seasonal variation and extreme events, and ships an interactive web dashboard.

<!-- RESULTS -->

---

## 1. Problem statement → what was built

| Requirement in the problem statement | Implementation |
|---|---|
| Environmental sensor data from campus monitoring stations **and** IoT sensors | 5 campus stations × 2 years × hourly (87,720 records). A reference-grade AQI label (the "monitoring station") plus a low-cost IoT sensor layer with realistic faults (`src/dataset_generator.py`) |
| Parameters PM2.5, PM10, CO, NO₂, temperature, humidity | All of them, plus SO₂, O₃, wind speed and rainfall |
| Data is preprocessed | Leak-free pipeline: range check → cross-sensor spike filter → stuck-sensor detector → causal decay-to-climatology imputation → feature engineering → train-only scaling → 48 h windows (`src/data_preprocessor.py`) |
| LSTM **or** Transformer | **Both**: LSTM, BiLSTM + temporal attention and a Transformer encoder, plus LightGBM, Ridge and naive baselines, combined into a hybrid ensemble with conformal uncertainty |
| MAE, RMSE, R² and prediction accuracy | All four, plus MAPE, bias, ±10 % accuracy, skill vs persistence, a confusion matrix and interval coverage, per horizon, station and season (`src/evaluation.py`) |
| Failure-mode analysis: sensor noise, missing values, seasonal variations | All three, plus spikes, node outages, calibration drift, humidity bias, extreme / unseen events and an automatic worst-case attribution (`src/failure_mode_analysis.py`) |
| Robust prediction model | Fault-augmented ("robust") training, a QC stage, missing-mask features and an ensemble. Robustness is **proved by ablation** (robust vs standard LSTM under stress) |

## 2. Dataset — campus IoT sensor network

> **Data provenance.** No multi-year, multi-station campus sensor record was available, so the
> dataset is a **physics-informed simulation (digital twin)** of a Chennai-region campus network.
> It is calibrated to Chennai climatology (monthly temperature, humidity, rainfall and wind normals,
> NE-monsoon rain, cyclones) and to documented low-cost-sensor behaviour (hygroscopic PM
> over-reading, gain drift, electrochemical cross-sensitivity, packet loss). The pipeline accepts
> any real CSV in the same schema (`timestamp, station_id, pm25, pm10, no2, so2, co, o3,
> temperature, humidity, wind_speed, rainfall, aqi`), so locally collected sensor data plugs in
> without code changes.

| Station | Role | Local sources |
|---|---|---|
| `ACAD` Academic Block | Reference super-site | Pedestrian activity, light traffic |
| `GATE` Main Gate & Bus Bay | Traffic hotspot | College-bus fleet 07:30–08:45 and 16:15–17:30 |
| `HOSTEL` Hostel & Mess | Residential | Kitchens at meal times, diesel generator during power cuts |
| `WORKSHOP` Workshop & Construction | Coarse dust | Construction / workshop PM10 on working days |
| `SPORTS` Sports Complex & Green Belt | Urban background | Little local emission, highest O₃ |

* **True atmosphere layer:** boundary-layer dispersion, rain washout, a regional background with
  synoptic variability, the academic calendar (semesters, vacations, weekends), **Bhogi**,
  **Diwali** and New-Year fireworks, cyclones, and an **unseen 8-day regional haze episode in
  January 2025**. The haze has no counterpart in the training year, so it probes distribution shift.
* **IoT sensor layer:** proportional noise, humidity-induced PM over-reading, gain drift between
  quarterly calibration visits, NO₂/O₃ cross-sensitivity, spikes, stuck sensors, dead channels,
  packet loss and multi-hour outages. All **4,600+ injected faults are logged** in
  `data/sensor_fault_log.csv` as ground truth for scoring the QC stage.
* **Label:** hourly CPCB AQI computed from the reference concentrations. The models only see the
  noisy sensor stream, so they learn **calibration and forecasting jointly**.

## 3. Method

```
raw IoT stream ─► QC (range · spike · stuck) ─► causal imputation ─► 39 features × 48 h
     ─► LSTM | BiLSTM-Attention | Transformer | LightGBM ─► per-horizon convex ensemble
     ─► AQI(t+1 … t+24) ± split-conformal 90 % interval
```

* **Experimental design:** train on 2024 (days 22–28 of every month held out as blocked validation
  weeks) and **test on the complete unseen year 2025**, which covers all seasons. Every statistic
  (climatology, scalers) is fitted on training rows only, and every feature at time *t* uses data
  up to *t*. Unit tests check this (`tests/`).
* **Features (39 per hour):** 10 cleaned sensor channels, the sensor-derived AQI with its 24 h mean
  and 1 h change, 10 missing/QC masks, cyclic hour / weekday / season encodings, holiday and
  festival flags, known-future calendar covariates (holiday / festival in the next 24 h), and a
  station one-hot.
* **Models:** all networks forecast the 24 horizons directly and include an LSTNet-style linear
  "highway" from the last time step.
  * LSTM: 2 × 96 units.
  * BiLSTM + additive temporal attention: 2 × 64 units per direction; attention weights are
    exported for interpretability.
  * Transformer: 3 pre-norm encoder layers, 4 heads, d = 64, learned positions, attention pooling.
  * LightGBM: one model per horizon on 121 engineered lag and rolling features.
  * Baselines: calibrated persistence, seasonal naive and Ridge.
* **Robust training:** each mini-batch randomly receives Gaussian sensor noise and simulated
  outages (a decaying carry-forward with mask flags set), matching what the imputer produces in
  deployment. Training uses AdamW, a one-cycle LR schedule, Huber loss, gradient clipping and early
  stopping.
* **Hybrid ensemble:** non-negative weights summing to 1 are fitted **per horizon** on the
  validation weeks. **Split-conformal** prediction intervals (normalised residual scores) give
  distribution-free 90 % intervals.

## 4. Running it

```bash
python -m venv venv && venv\Scripts\activate        # Windows
pip install -r requirements.txt

python run_pipeline.py              # data → training → evaluation → failure modes → figures (~45 min CPU)
python run_pipeline.py --quick      # 3-epoch smoke run (~8 min)
python -m pytest -q                 # 20 unit tests (AQI maths, QC, causality / leakage, models, ensemble)

python -m src.server                # dashboard  → http://localhost:8000   (API docs: /docs)
start_dashboard.bat                 # same, and opens the browser (Windows)
```

| Step | Module | Outputs |
|---|---|---|
| Data generation | `src/dataset_generator.py` | `data/campus_air_quality_raw.csv`, `sensor_fault_log.csv`, `station_metadata.json` |
| Training and evaluation | `src/train_and_evaluate.py` | `saved_models/*`, `results/metrics_summary.json`, `dataset_summary.json`, `test_predictions.npz`, `training_log.txt` |
| Failure-mode analysis | `src/failure_mode_analysis.py` | `results/failure_mode_summary.json`, `results/figures/fm_*.png` |
| Figures | `src/plots.py` | `results/figures/0*.png` |
| Dashboard | `src/server.py` + `web/` | FastAPI and a single-page app |

## 5. Dashboard

| View | What it shows |
|---|---|
| **Live monitor** | Campus map, AQI gauge and health advisory, 24 h ensemble forecast with a 90 % band, CPCB sub-indices, raw readings with QC status, and all-station cards. It replays the unseen 2025 year hour by hour (play button). |
| **Forecast lab** | Every model's 24 h forecast against what actually happened, the per-window error table, BiLSTM attention over the 48 h input, a 2025 calendar heat-strip (click any day), and a **what-if** simulator with sensor sliders |
| **Model benchmarks** | Leaderboard (all horizons / 1 h / 6 h / 24 h), metric-vs-horizon curves, confusion matrix, per-station error, learning curves, conformal coverage, ensemble weights and feature importance |
| **Failure modes** | Quantified failure taxonomy with mitigations, plus the noise, spike, missing-data, outage, drift, humidity, seasonal, category-bias and episode charts, and the worst-case gallery |
| **Robustness lab** | Inject noise, packet loss, spikes, outages or drift into a live forecast (presets included) and compare clean vs stressed forecasts for robust vs standard models |
| **Data & pipeline** | Dataset statistics, QC precision/recall against the ground-truth fault log, the pipeline diagram, station sensor kits and model architectures |
| **Report figures** | All publication figures |

## 6. Repository layout

```
src/
  config.py               all paths, constants, hyper-parameters
  aqi_calculator.py       CPCB AQI (vectorised + scalar)
  dataset_generator.py    campus sensor-network simulator + fault injection
  data_preprocessor.py    QC, imputation, features, scaling, windowing (leak-free)
  models/                 lstm_model, bilstm_model, transformer_model, baselines, ensemble
  training.py             training loop + robust fault augmentation
  evaluation.py           metrics
  inference.py            ForecastEngine (shared by evaluation, failure analysis, server)
  train_and_evaluate.py   end-to-end training & benchmarking
  failure_mode_analysis.py stress tests + observational failure analysis
  plots.py                report figures
  server.py               FastAPI backend
web/                      dashboard (HTML / CSS / JS, Chart.js)
tests/                    pytest suite
archive/v1/               previous version of src/ and web/ (kept for reference)
```
