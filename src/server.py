"""
AeroSense DL - FastAPI backend for the campus air-quality forecasting dashboard.

Every number served here is computed live from the trained artefacts
(saved_models/) or read from the evaluation outputs (results/); nothing is
hard-coded. The "live" view replays the unseen 2025 test year hour by hour.

Run:  python -m src.server          ->  http://localhost:8000   (API docs at /docs)
"""

import json
import math
import os
import sys
from contextlib import asynccontextmanager
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from fastapi import FastAPI, HTTPException, Query  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import FileResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from src import config as C  # noqa: E402
from src.aqi_calculator import (AQI_CATEGORIES, POLLUTANT_LABEL, aqi_from_arrays, calculate_overall_aqi,  # noqa: E402
                                categorize_aqi_value, sub_index)
from src.inference import ForecastEngine  # noqa: E402

STATE: Dict = {}
STRESS_MODELS = ["ensemble", "lstm", "lstm_standard", "lightgbm", "persistence"]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def clean(x):
    """Recursively convert numpy / NaN values into JSON-safe Python values."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return None if math.isnan(v) or math.isinf(v) else round(v, 3)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (pd.Timestamp, np.datetime64)):
        return str(pd.Timestamp(x))
    return x


def read_json(name: str):
    path = C.RESULTS_DIR / name
    if not path.exists():
        raise HTTPException(404, f"{name} not found - run the training / failure-mode scripts first")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def cat_info(aqi: float) -> dict:
    if aqi is None or not np.isfinite(aqi):
        return {"category": None, "color": "#888888", "advisory": ""}
    c, col, adv = categorize_aqi_value(float(aqi))
    return {"category": c, "color": col, "advisory": adv}


def parse_time(t: Optional[str]) -> pd.Timestamp:
    lo, hi = STATE["replay_start"], STATE["replay_end"]
    if not t:
        return STATE["default_time"]
    ts = pd.Timestamp(t).floor("h")
    return min(max(ts, lo), hi)


def check_station(station: str) -> str:
    if station not in C.STATION_IDS:
        raise HTTPException(400, f"unknown station '{station}'")
    return station


def window_slice(station: str, origin: pd.Timestamp, before_h: int = 120, after_h: int = 24) -> pd.DataFrame:
    df = STATE["df_by_station"][station]
    return df.loc[origin - pd.Timedelta(hours=before_h): origin + pd.Timedelta(hours=after_h)].reset_index()


def forecast_from_raw(raw: pd.DataFrame, origin: pd.Timestamp, station: str, which: List[str],
                      impute_method: str = "decay_clim", use_qc: bool = True):
    pipe = STATE["engine"].pipe
    data = pipe.process(raw, impute_method=impute_method, use_qc=use_qc, keep_frames=True)
    row = data.row_of(station, origin)
    X, _ = pipe.windows(data, np.array([row]))
    preds = STATE["engine"].predict(X, which)
    return data, row, X, {k: v[0] for k, v in preds.items()}


# --------------------------------------------------------------------------- #
# Startup
# --------------------------------------------------------------------------- #
def load_state():
    engine = ForecastEngine()
    df = pd.read_csv(C.RAW_DATA_PATH)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    data = engine.pipe.process(df, keep_frames=True)
    STATE.update(engine=engine, df=df, data=data,
                 df_by_station={s: g.set_index("timestamp").sort_index() for s, g in df.groupby("station_id")})
    start = pd.Timestamp(f"{C.TEST_YEAR}-01-01 00:00")
    end = pd.Timestamp(f"{C.TEST_YEAR}-12-31 23:00") - pd.Timedelta(hours=engine.pipe.horizon)
    now = pd.Timestamp.now().floor("h")
    try:
        default = now.replace(year=C.TEST_YEAR)
    except ValueError:  # 29 February
        default = now.replace(year=C.TEST_YEAR, day=28)
    STATE.update(replay_start=start, replay_end=end, default_time=min(max(default, start), end))
    with open(C.STATION_META_PATH, encoding="utf-8") as f:
        STATE["station_meta"] = json.load(f)


@asynccontextmanager
async def lifespan(_app):
    load_state()
    yield


app = FastAPI(title="AeroSense DL - Campus Air Quality Forecasting API", version="2.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


# --------------------------------------------------------------------------- #
# Read-only endpoints
# --------------------------------------------------------------------------- #
@app.get("/api/health")
def health():
    e = STATE["engine"]
    return {"status": "ok", "models": e.available, "rows": int(len(STATE["df"])), "stations": C.STATION_IDS,
            "trained": e.manifest.get("created")}


@app.get("/api/meta")
def meta():
    e = STATE["engine"]
    kits = STATE["station_meta"].get("sensor_kits", {})
    return clean({
        "stations": [{**s, "sensor_kit": kits.get(s["id"], {})} for s in C.STATIONS],
        "models": [{"id": m, "name": C.MODEL_DISPLAY[m]} for m in e.available],
        "replay_start": str(STATE["replay_start"]), "replay_end": str(STATE["replay_end"]),
        "default_time": str(STATE["default_time"]),
        "lookback": e.pipe.lookback, "horizon": e.pipe.horizon,
        "categories": [{"max": (None if not np.isfinite(hi) else hi), "name": n, "color": c, "advisory": a}
                       for hi, n, c, a in AQI_CATEGORIES],
        "channels": [{"id": ch, "label": C.CHANNEL_LABELS[ch], "unit": C.CHANNEL_UNITS[ch]} for ch in C.SENSOR_CHANNELS],
        "trained": e.manifest.get("created"),
        "ensemble_members": e.ensemble.members,
        "events": {"festivals": STATE["station_meta"].get("festivals"), "haze": STATE["station_meta"].get("haze_episode"),
                   "cyclones": STATE["station_meta"].get("cyclones")},
    })


@app.get("/api/metrics")
def get_metrics():
    return read_json("metrics_summary.json")


@app.get("/api/failure-modes")
def get_failure_modes():
    return read_json("failure_mode_summary.json")


@app.get("/api/dataset")
def get_dataset():
    return read_json("dataset_summary.json")


@app.get("/api/network")
def network(time: Optional[str] = None):
    """Snapshot of all five stations at one replay hour, with ensemble forecasts."""
    origin = parse_time(time)
    data, engine = STATE["data"], STATE["engine"]
    rows = np.array([data.row_of(s, origin) for s in C.STATION_IDS])
    X, _ = engine.pipe.windows(data, rows)
    P = engine.predict(X, ["ensemble"])["ensemble"]
    lo, hi = engine.interval(P)
    out = []
    for i, st in enumerate(C.STATION_IDS):
        fr = data.frames[st]
        cur = fr.loc[origin]
        last24 = fr.loc[origin - pd.Timedelta(hours=23): origin]
        flags = {ch: int(cur[f"flag_{ch}"]) for ch in C.SENSOR_CHANNELS}
        subs = {POLLUTANT_LABEL[p]: float(sub_index(p, [cur[p]])[0]) for p in C.POLLUTANTS}
        ref = float(cur["aqi"])
        out.append({
            "id": st, "name": C.STATIONS[i]["name"], "role": C.STATIONS[i]["role"],
            "x": C.STATIONS[i]["x"], "y": C.STATIONS[i]["y"],
            "aqi_reference": ref, **cat_info(ref),
            "aqi_sensor": float(cur["aqi_sensor"]), "dominant": cur["dominant_pollutant"],
            "event": cur.get("event") if isinstance(cur.get("event"), str) else "",
            "readings": {ch: (None if pd.isna(cur[f"raw_{ch}"]) else float(cur[f"raw_{ch}"])) for ch in C.SENSOR_CHANNELS},
            "cleaned": {ch: float(cur[ch]) for ch in C.SENSOR_CHANNELS},
            "flags": flags, "sub_indices": subs,
            "data_quality_24h": float(100 - (last24[[f"flag_{c}" for c in C.SENSOR_CHANNELS]] != 0).values.mean() * 100),
            "days_since_calibration": float(cur.get("days_since_calibration", np.nan)),
            "trend_24h": fr.loc[origin - pd.Timedelta(hours=23): origin, "aqi"].tolist(),
            "forecast": {f"h{h}": {"aqi": float(P[i, h - 1]), "lo": float(lo[i, h - 1]), "hi": float(hi[i, h - 1]),
                                   **cat_info(float(P[i, h - 1]))} for h in (1, 6, 12, 24)},
            "forecast_curve": P[i].tolist(),
            "peak_24h": {"aqi": float(P[i].max()), "hours_ahead": int(P[i].argmax() + 1), **cat_info(float(P[i].max()))},
        })
    return clean({"time": str(origin), "stations": out})


@app.get("/api/forecast")
def forecast(station: str = "ACAD", time: Optional[str] = None, history_h: int = Query(72, ge=24, le=240)):
    """Full multi-model 24 h forecast for one station and origin, with history and the actual outcome."""
    station = check_station(station)
    origin = parse_time(time)
    data, engine = STATE["data"], STATE["engine"]
    row = data.row_of(station, origin)
    X, _ = engine.pipe.windows(data, np.array([row]))
    P = engine.predict(X)
    lo, hi = engine.interval(P["ensemble"])
    att = engine.attention(X)[0]
    fr = data.frames[station]
    hist = fr.loc[origin - pd.Timedelta(hours=history_h - 1): origin]
    fut_t = pd.date_range(origin + pd.Timedelta(hours=1), periods=engine.pipe.horizon, freq="h")
    actual = fr["aqi"].reindex(fut_t).values
    cur = fr.loc[origin]
    pols = {p: float(cur[p]) for p in C.POLLUTANTS}
    aqi_now, dom, cat, col, adv, subs = calculate_overall_aqi(pols)
    per_model = {}
    for k, v in P.items():
        err = v[0] - actual
        per_model[k] = {"forecast": v[0], "mae": float(np.nanmean(np.abs(err)))}
    return clean({
        "station": station, "station_name": next(s["name"] for s in C.STATIONS if s["id"] == station),
        "origin": str(origin),
        "history": {"time": [str(t) for t in hist.index], "aqi_reference": hist["aqi"].values,
                    "aqi_sensor": hist["aqi_sensor"].values, "pm25_raw": hist["raw_pm25"].values,
                    "pm25": hist["pm25"].values, "pm10": hist["pm10"].values, "humidity": hist["humidity"].values,
                    "event": hist["event"].fillna("").values},
        "future_time": [str(t) for t in fut_t], "actual": actual,
        "future_event": fr["event"].reindex(fut_t).fillna("").values,
        "models": per_model, "interval": {"lo": lo[0], "hi": hi[0], "alpha": engine.ensemble.alpha},
        "attention": att, "lookback": engine.pipe.lookback,
        "now": {"aqi_reference": float(cur["aqi"]), "aqi_sensor_cleaned": aqi_now, "dominant": dom,
                "category": cat, "color": col, "advisory": adv, "sub_indices": subs, "readings": pols},
        "summary": {"peak": float(P["ensemble"][0].max()), "peak_h": int(P["ensemble"][0].argmax() + 1),
                    "mean": float(P["ensemble"][0].mean()), **cat_info(float(P["ensemble"][0].max()))},
    })


@app.get("/api/timeline")
def timeline(station: str = "ACAD"):
    station = check_station(station)
    fr = STATE["data"].frames[station]
    yr = fr.loc[f"{C.TEST_YEAR}-01-01": f"{C.TEST_YEAR}-12-31"]
    daily = yr["aqi"].resample("D").agg(["mean", "max"])
    ev = yr["event"].fillna("").resample("D").agg(lambda s: next((e for e in s if e), ""))
    return clean({"station": station, "dates": [d.strftime("%Y-%m-%d") for d in daily.index],
                  "mean": daily["mean"].values, "max": daily["max"].values, "event": ev.values})


# --------------------------------------------------------------------------- #
# Interactive experiments
# --------------------------------------------------------------------------- #
class StressRequest(BaseModel):
    station: str = "ACAD"
    time: Optional[str] = None
    noise_pct: float = Field(0, ge=0, le=100)
    missing_pct: float = Field(0, ge=0, le=95)
    spike_pct: float = Field(0, ge=0, le=50)
    outage_h: int = Field(0, ge=0, le=48)
    drift_pct: float = Field(0, ge=-50, le=100)
    impute_method: str = "decay_clim"
    use_qc: bool = True
    seed: int = 1


@app.post("/api/stress")
def stress(req: StressRequest):
    """Corrupts the raw sensor stream feeding one forecast and compares clean vs stressed output."""
    station = check_station(req.station)
    if req.impute_method not in ("decay_clim", "ffill", "linear", "mean"):
        raise HTTPException(400, "impute_method must be decay_clim | ffill | linear | mean")
    origin = parse_time(req.time)
    raw = window_slice(station, origin)
    rng = np.random.default_rng(req.seed)
    bad = raw.copy()
    hist = bad["timestamp"] <= origin
    n = len(bad)
    if req.drift_pct:
        for ch in ("pm25", "pm10"):
            bad.loc[hist, ch] *= 1 + req.drift_pct / 100
    if req.noise_pct:
        lv = req.noise_pct / 100
        for ch in C.POLLUTANTS + ["wind_speed"]:
            bad.loc[hist, ch] = (bad.loc[hist, ch] * (1 + rng.normal(0, lv, hist.sum()))).clip(lower=0)
        bad.loc[hist, "temperature"] += rng.normal(0, 5 * lv, hist.sum())
        bad.loc[hist, "humidity"] = (bad.loc[hist, "humidity"] + rng.normal(0, 20 * lv, hist.sum())).clip(5, 100)
    if req.spike_pct:
        for ch in C.POLLUTANTS:
            hit = hist & (rng.random(n) < req.spike_pct / 100) & bad[ch].notna()
            bad.loc[hit, ch] = bad.loc[hit, ch] * rng.uniform(3, 8, hit.sum()) + rng.uniform(20, 80, hit.sum()) * (ch != "co")
    if req.missing_pct:
        drop = hist & (rng.random(n) < req.missing_pct / 100)
        bad.loc[drop, C.SENSOR_CHANNELS] = np.nan
    if req.outage_h:
        cut = (bad["timestamp"] > origin - pd.Timedelta(hours=req.outage_h)) & hist
        bad.loc[cut, C.SENSOR_CHANNELS] = np.nan

    d0, r0, _, clean_p = forecast_from_raw(raw, origin, station, STRESS_MODELS)
    d1, r1, _, bad_p = forecast_from_raw(bad, origin, station, STRESS_MODELS, req.impute_method, req.use_qc)
    fr0, fr1 = d0.frames[station], d1.frames[station]
    win = slice(origin - pd.Timedelta(hours=47), origin)
    fut_t = pd.date_range(origin + pd.Timedelta(hours=1), periods=STATE["engine"].pipe.horizon, freq="h")
    actual = STATE["data"].frames[station]["aqi"].reindex(fut_t).values
    lo, hi = STATE["engine"].interval(np.array([bad_p["ensemble"]]))
    result = {}
    for k in STRESS_MODELS:
        dev = np.abs(bad_p[k] - clean_p[k])
        result[k] = {"name": C.MODEL_DISPLAY[k], "clean": clean_p[k], "stressed": bad_p[k],
                     "mean_shift": float(dev.mean()), "mae_clean": float(np.nanmean(np.abs(clean_p[k] - actual))),
                     "mae_stressed": float(np.nanmean(np.abs(bad_p[k] - actual)))}
    flags = fr1.loc[win, [f"flag_{c}" for c in C.SENSOR_CHANNELS]].values
    return clean({
        "station": station, "origin": str(origin), "future_time": [str(t) for t in fut_t], "actual": actual,
        "models": result, "stressed_interval": {"lo": lo[0], "hi": hi[0]},
        "inputs": {"time": [str(t) for t in fr0.loc[win].index],
                   "pm25_true_sensor": fr0.loc[win, "raw_pm25"].values,
                   "pm25_corrupted": fr1.loc[win, "raw_pm25"].values,
                   "pm25_after_pipeline": fr1.loc[win, "pm25"].values,
                   "pm25_reference": fr0.loc[win, "ref_pm25"].values},
        "pipeline_report": {"missing_pct": float((flags == 1).mean() * 100), "rejected_spike_pct": float((flags == 3).mean() * 100),
                            "rejected_stuck_pct": float((flags == 4).mean() * 100),
                            "rejected_range_pct": float((flags == 2).mean() * 100)},
        "settings": req.model_dump(),
    })


class WhatIfRequest(BaseModel):
    station: str = "ACAD"
    time: Optional[str] = None
    hours: int = Field(3, ge=1, le=24, description="apply the scenario to the last N hours")
    pm25: Optional[float] = Field(None, ge=0, le=999)
    pm10: Optional[float] = Field(None, ge=0, le=1500)
    no2: Optional[float] = Field(None, ge=0, le=1000)
    so2: Optional[float] = Field(None, ge=0, le=1500)
    co: Optional[float] = Field(None, ge=0, le=50)
    o3: Optional[float] = Field(None, ge=0, le=800)
    temperature: Optional[float] = Field(None, ge=5, le=50)
    humidity: Optional[float] = Field(None, ge=5, le=100)
    wind_speed: Optional[float] = Field(None, ge=0, le=40)
    rainfall: Optional[float] = Field(None, ge=0, le=150)


@app.post("/api/whatif")
def what_if(req: WhatIfRequest):
    """Overrides the latest N hours of sensor readings with a user scenario and re-forecasts."""
    station = check_station(req.station)
    origin = parse_time(req.time)
    raw = window_slice(station, origin)
    mod = raw.copy()
    recent = (mod["timestamp"] > origin - pd.Timedelta(hours=req.hours)) & (mod["timestamp"] <= origin)
    changed = {}
    for ch in C.SENSOR_CHANNELS:
        v = getattr(req, ch)
        if v is not None:
            mod.loc[recent, ch] = v
            changed[ch] = v
    which = ["ensemble", "lstm", "bilstm_attn", "transformer", "lightgbm"]
    _, _, _, base = forecast_from_raw(raw, origin, station, which)
    d1, r1, X1, scen = forecast_from_raw(mod, origin, station, which)
    lo, hi = STATE["engine"].interval(np.array([scen["ensemble"]]))
    cur = d1.frames[station].loc[origin]
    aqi_now, dom, cat, col, adv, subs = calculate_overall_aqi({p: float(cur[p]) for p in C.POLLUTANTS})
    fut_t = pd.date_range(origin + pd.Timedelta(hours=1), periods=STATE["engine"].pipe.horizon, freq="h")
    return clean({
        "station": station, "origin": str(origin), "future_time": [str(t) for t in fut_t], "changed": changed,
        "scenario_now": {"aqi": aqi_now, "dominant": dom, "category": cat, "color": col, "advisory": adv, "sub_indices": subs},
        "baseline": base, "scenario": scen, "interval": {"lo": lo[0], "hi": hi[0]},
        "attention": STATE["engine"].attention(X1)[0],
    })


class AQIRequest(BaseModel):
    pm25: Optional[float] = None
    pm10: Optional[float] = None
    no2: Optional[float] = None
    so2: Optional[float] = None
    co: Optional[float] = None
    o3: Optional[float] = None


@app.post("/api/aqi")
def aqi_calc(req: AQIRequest):
    vals = {k: v for k, v in req.model_dump().items() if v is not None}
    aqi, dom, cat, col, adv, subs = calculate_overall_aqi(vals)
    return {"aqi": aqi, "dominant": dom, "category": cat, "color": col, "advisory": adv, "sub_indices": subs}


# --------------------------------------------------------------------------- #
# Static files
# --------------------------------------------------------------------------- #
C.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/figures", StaticFiles(directory=str(C.FIGURES_DIR)), name="figures")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(C.WEB_DIR / "index.html")


app.mount("/", StaticFiles(directory=str(C.WEB_DIR), html=True), name="web")


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    print("=" * 64)
    print(f" AeroSense DL dashboard  ->  http://localhost:{port}")
    print(f" Interactive API docs    ->  http://localhost:{port}/docs")
    print("=" * 64)
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
