"""
Failure-mode analysis & robustness stress testing
=================================================

All experiments run on the UNSEEN 2025 test year with the trained models.

Controlled stress tests (faults injected into RAW sensor readings, then passed
through the full QC -> imputation -> feature pipeline, exactly as in deployment):
  A. Sensor noise            multiplicative / additive noise on every channel
  B. Sensor spikes           glitch rate 0-10 %, with and without the QC stage
  C. Missing values (MCAR)   packet loss 0-70 %, three imputation strategies
  D. Node outage             the last k hours before the forecast are lost
  E. Calibration drift       PM sensor gain error 0-50 %

Observational analyses (on the clean test-year forecasts):
  F. Seasonal variation      per-season / per-month error, no-winter ablation
  G. Extremes & events       error by AQI category and by episode (haze, festivals ...)
  H. Humidity                optical-PM hygroscopic bias vs relative humidity
  I. Worst cases             largest errors with automatically attributed causes
  J. Taxonomy                quantified summary of every failure mode + mitigation

Run:  python -m src.failure_mode_analysis
"""

import json
import os
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src import config as C  # noqa: E402
from src.aqi_calculator import CATEGORY_NAMES, aqi_from_arrays, category_index  # noqa: E402
from src.evaluation import interval_scores, metrics, rounded  # noqa: E402
from src.inference import ForecastEngine  # noqa: E402
from src.plots import MODEL_COLORS, TEXT, TEXT2, aqi_bands, name, save  # noqa: E402

STRESS_MODELS = ["ensemble", "lstm", "lstm_standard", "bilstm_attn", "transformer", "lightgbm", "persistence"]
RNG_SEED = 7


def season_of(month: np.ndarray) -> np.ndarray:
    lab = np.empty(len(month), dtype=object)
    for s, ms in C.SEASONS.items():
        lab[np.isin(month, ms)] = s
    return lab


class StressBench:
    """Runs the full pipeline + all models on a (modified) copy of the test-year raw data."""

    def __init__(self, engine: ForecastEngine, df_raw: pd.DataFrame, stride: int = 6):
        self.engine, self.pipe = engine, engine.pipe
        df = df_raw.copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        self.df = df[df.timestamp >= pd.Timestamp(f"{C.TEST_YEAR - 1}-12-25")].reset_index(drop=True)
        self.base = self.pipe.process(self.df, keep_frames=False)
        self.origins = self.pipe.origins(self.base, "test", stride=stride)
        self.Y = self.pipe.target_actual(self.base, self.origins)

    def run(self, df_mod: pd.DataFrame, models=STRESS_MODELS, impute_method="decay_clim",
            use_qc=True, origins=None) -> dict:
        origins = self.origins if origins is None else origins
        data = self.pipe.process(df_mod, impute_method=impute_method, use_qc=use_qc, keep_frames=False)
        P = self.engine.predict_chunked(lambda o: self.pipe.windows(data, o)[0], origins, which=models)
        Y = self.pipe.target_actual(self.base, origins)
        out = {}
        for k, p in P.items():
            mm = metrics(Y, p)
            out[k] = {"MAE": mm["MAE"], "RMSE": mm["RMSE"], "R2": mm["R2"], "CatAcc": mm["CatAcc"],
                      "MAE_h1": float(np.mean(np.abs(p[:, 0] - Y[:, 0]))),
                      "MAE_h24": float(np.mean(np.abs(p[:, -1] - Y[:, -1])))}
        return out


def collect(levels, runs, models, key="MAE"):
    return {m: [r[m][key] for r in runs] for m in models if m in runs[0]}


# --------------------------------------------------------------------------- #
# A-E  controlled stress tests
# --------------------------------------------------------------------------- #
def stress_noise(bench: StressBench, levels=(0.0, 0.05, 0.10, 0.20, 0.30, 0.50)):
    rng = np.random.default_rng(RNG_SEED)
    runs = []
    for lv in levels:
        d = bench.df.copy()
        n = len(d)
        for ch in C.POLLUTANTS + ["wind_speed"]:
            d[ch] = (d[ch] * (1 + rng.normal(0, lv, n))).clip(lower=0)
        d["temperature"] = d["temperature"] + rng.normal(0, 5 * lv, n)
        d["humidity"] = (d["humidity"] + rng.normal(0, 20 * lv, n)).clip(5, 100)
        runs.append(bench.run(d))
        print(f"  noise {lv:.2f}: ensemble MAE {runs[-1]['ensemble']['MAE']:.2f}")
    return {"levels_pct": [round(l * 100, 1) for l in levels], "runs": runs}


def stress_spikes(bench: StressBench, rates=(0.0, 0.01, 0.02, 0.05, 0.10)):
    rng = np.random.default_rng(RNG_SEED)
    res = {"rates_pct": [round(r * 100, 1) for r in rates], "qc_on": [], "qc_off": []}
    for r in rates:
        d = bench.df.copy()
        for ch in C.POLLUTANTS:
            hit = (rng.random(len(d)) < r) & d[ch].notna()
            d.loc[hit, ch] = d.loc[hit, ch] * rng.uniform(3, 8, hit.sum()) + rng.uniform(20, 80, hit.sum()) * (ch != "co")
        res["qc_on"].append(bench.run(d, models=["ensemble", "lstm", "lightgbm"], use_qc=True))
        res["qc_off"].append(bench.run(d, models=["ensemble", "lstm", "lightgbm"], use_qc=False))
        print(f"  spikes {r:.2f}: ensemble MAE QC on {res['qc_on'][-1]['ensemble']['MAE']:.2f} / off {res['qc_off'][-1]['ensemble']['MAE']:.2f}")
    return res


def stress_missing(bench: StressBench, rates=(0.0, 0.10, 0.20, 0.30, 0.50, 0.70)):
    rng = np.random.default_rng(RNG_SEED)
    res = {"rates_pct": [round(r * 100, 1) for r in rates], "decay_clim": [], "ffill": [], "linear": []}
    for r in rates:
        d = bench.df.copy()
        drop = rng.random(len(d)) < r
        d.loc[drop, C.SENSOR_CHANNELS] = np.nan
        res["decay_clim"].append(bench.run(d, impute_method="decay_clim"))
        res["ffill"].append(bench.run(d, models=["ensemble", "lstm"], impute_method="ffill"))
        res["linear"].append(bench.run(d, models=["ensemble", "lstm"], impute_method="linear"))
        print(f"  missing {r:.2f}: ensemble MAE decay {res['decay_clim'][-1]['ensemble']['MAE']:.2f} | "
              f"ffill {res['ffill'][-1]['ensemble']['MAE']:.2f} | linear {res['linear'][-1]['ensemble']['MAE']:.2f}")
    return res


def stress_outage(bench: StressBench, lengths=(0, 3, 6, 12, 24, 36)):
    """The node goes offline for the k hours immediately before the forecast is issued."""
    origins = bench.pipe.origins(bench.base, "test", stride=72)
    times, stations = bench.base.times[origins], bench.base.station[origins]
    res = {"hours": list(lengths), "runs": [], "n_windows": int(len(origins))}
    key = pd.MultiIndex.from_arrays([bench.df.station_id.values, bench.df.timestamp.values])
    for k in lengths:
        d = bench.df.copy()
        if k > 0:
            lost = pd.MultiIndex.from_arrays([
                np.repeat(stations, k),
                (np.repeat(times.values, k) - np.tile(np.arange(k), len(times)) * np.timedelta64(1, "h"))])
            d.loc[key.isin(lost), C.SENSOR_CHANNELS] = np.nan
        res["runs"].append(bench.run(d, origins=origins))
        print(f"  outage {k:2d} h: ensemble MAE {res['runs'][-1]['ensemble']['MAE']:.2f}")
    return res


def stress_drift(bench: StressBench, gains=(0.0, 0.10, 0.20, 0.30, 0.50)):
    res = {"gain_error_pct": [round(g * 100, 1) for g in gains], "runs": []}
    for g in gains:
        d = bench.df.copy()
        d["pm25"] = d["pm25"] * (1 + g)
        d["pm10"] = d["pm10"] * (1 + g)
        res["runs"].append(bench.run(d))
        print(f"  PM gain error {g:.2f}: ensemble MAE {res['runs'][-1]['ensemble']['MAE']:.2f}")
    return res


# --------------------------------------------------------------------------- #
# F-I  observational analyses on clean test-year forecasts
# --------------------------------------------------------------------------- #
def load_test_frame(df_raw: pd.DataFrame):
    z = np.load(C.RESULTS_DIR / "test_predictions.npz", allow_pickle=True)
    t = pd.to_datetime(z["times"])
    st = z["station"].astype(str)
    raw = df_raw.copy()
    raw["timestamp"] = pd.to_datetime(raw["timestamp"])
    raw = raw.set_index(["station_id", "timestamp"])
    ctx = raw.reindex(pd.MultiIndex.from_arrays([st, t]))
    # label each window with the most severe episode occurring in its forecast horizon
    ev_series = raw["event"].fillna("")
    target_events = np.full(len(t), "", dtype=object)
    for s in np.unique(st):
        sel = st == s
        e = ev_series.xs(s)
        # most severe event label occurring in the 24 h after the origin
        lab = pd.Series(e.values, index=e.index)
        fwd = [lab.shift(-h).reindex(t[sel]).fillna("").values for h in range(1, 25)]
        fwd = np.stack(fwd, axis=1)
        prio = ["Regional haze (unseen)", "Bhogi bonfires", "Diwali fireworks", "New Year fireworks", "Cyclone", "Diesel generator"]
        out = np.full(sel.sum(), "", dtype=object)
        for p in prio[::-1]:
            out[(fwd == p).any(axis=1)] = p
        target_events[sel] = out
    return z, t, st, ctx, target_events


def seasonal_analysis(z, t, models):
    Y = z["Y"]
    month = t.month.values
    seas = season_of(month)
    out = {"seasons": list(C.SEASONS), "by_season": {}, "monthly_mae": {}, "hourly_mae": {}, "coverage_by_season": {}}
    for s in C.SEASONS:
        sel = seas == s
        out["by_season"][s] = {m: metrics(Y[sel], z[f"P_{m}"][sel]) for m in models}
        out["by_season"][s]["_mean_aqi"] = float(np.mean(Y[sel]))
        out["by_season"][s]["_std_aqi"] = float(np.std(Y[sel]))
        out["coverage_by_season"][s] = interval_scores(Y[sel], z["lo"][sel], z["hi"][sel])
    for m in models:
        out["monthly_mae"][m] = [float(np.mean(np.abs(z[f"P_{m}"][month == mo] - Y[month == mo]))) for mo in range(1, 13)]
        hr = (t.hour.values + 1) % 24  # hour of the first target
        out["hourly_mae"][m] = [float(np.mean(np.abs(z[f"P_{m}"][hr == h, 0] - Y[hr == h, 0]))) for h in range(24)]
    return out


def extremes_analysis(z, events, models):
    Y = z["Y"]
    cat = category_index(Y)
    out = {"by_category": {}, "by_event": {}}
    for ci, cname in enumerate(CATEGORY_NAMES):
        sel = cat == ci
        if sel.sum() < 20:
            continue
        out["by_category"][cname] = {"n": int(sel.sum()), **{
            m: {"MAE": float(np.mean(np.abs(z[f"P_{m}"][sel] - Y[sel]))),
                "Bias": float(np.mean(z[f"P_{m}"][sel] - Y[sel]))} for m in models}}
    sse_tot = {m: float(np.sum((z[f"P_{m}"] - Y) ** 2)) for m in models}
    for ev in ["", "Regional haze (unseen)", "Bhogi bonfires", "Diwali fireworks", "New Year fireworks", "Cyclone", "Diesel generator"]:
        sel = events == ev
        if sel.sum() == 0:
            continue
        lab = ev or "Normal conditions"
        out["by_event"][lab] = {"n_windows": int(sel.sum()), "share_windows_pct": float(sel.mean() * 100),
                                "mean_aqi": float(Y[sel].mean()), **{
            m: {"MAE": float(np.mean(np.abs(z[f"P_{m}"][sel] - Y[sel]))),
                "Bias": float(np.mean(z[f"P_{m}"][sel] - Y[sel])),
                "share_sse_pct": float(np.sum((z[f"P_{m}"][sel] - Y[sel]) ** 2) / sse_tot[m] * 100)} for m in models}}
    normal = events != "Regional haze (unseen)"
    out["excluding_haze"] = {m: metrics(Y[normal], z[f"P_{m}"][normal]) for m in models}
    return out


def humidity_analysis(z, ctx):
    """Optical PM sensors over-read in humid air; does the model correct it?"""
    rh = ctx["humidity"].values
    sensor_aqi, _ = aqi_from_arrays({p: ctx[p].values for p in C.POLLUTANTS})
    ref_now = ctx["aqi"].values
    bins = [0, 60, 70, 80, 90, 101]
    labels = ["< 60 %", "60-70 %", "70-80 %", "80-90 %", "> 90 %"]
    out = {"bins": labels, "raw_sensor_bias": [], "raw_sensor_mae": [], "model_h1_mae": [], "model_h1_bias": [],
           "pm25_sensor_ratio": [], "n": []}
    ratio = ctx["pm25"].values / np.maximum(ctx["ref_pm25"].values, 1)
    for lo, hi in zip(bins[:-1], bins[1:]):
        sel = (rh >= lo) & (rh < hi) & np.isfinite(sensor_aqi) & np.isfinite(ref_now)
        out["n"].append(int(sel.sum()))
        out["raw_sensor_bias"].append(float(np.mean(sensor_aqi[sel] - ref_now[sel])))
        out["raw_sensor_mae"].append(float(np.mean(np.abs(sensor_aqi[sel] - ref_now[sel]))))
        out["pm25_sensor_ratio"].append(float(np.nanmedian(ratio[sel])))
        e = z["P_ensemble"][sel, 0] - z["Y"][sel, 0]
        out["model_h1_mae"].append(float(np.mean(np.abs(e))))
        out["model_h1_bias"].append(float(np.mean(e)))
    return out


def drift_observational(z, ctx):
    days = ctx["days_since_calibration"].values
    bins = [0, 30, 60, 90, 130]
    out = {"bins": ["0-30 d", "30-60 d", "60-90 d", "90+ d"], "model_mae": [], "raw_pm25_ratio": [], "n": []}
    ratio = ctx["pm25"].values / np.maximum(ctx["ref_pm25"].values, 1)
    for lo, hi in zip(bins[:-1], bins[1:]):
        sel = (days >= lo) & (days < hi)
        out["n"].append(int(sel.sum()))
        out["model_mae"].append(float(np.mean(np.abs(z["P_ensemble"][sel] - z["Y"][sel]))))
        out["raw_pm25_ratio"].append(float(np.nanmedian(ratio[sel])))
    return out


def worst_cases(z, t, st, ctx, events, n=12, df_raw=None):
    Y, P = z["Y"], z["P_ensemble"]
    err = np.abs(P - Y).mean(axis=1)
    order = []
    used = []
    for i in np.argsort(err)[::-1]:  # one case per station-day
        k = (st[i], t[i].date())
        if k in used:
            continue
        used.append(k)
        order.append(i)
        if len(order) >= n:
            break
    raw = df_raw.copy()
    raw["timestamp"] = pd.to_datetime(raw["timestamp"])
    raw = raw.set_index(["station_id", "timestamp"]).sort_index()
    cases = []
    for i in order:
        win = raw.loc[st[i]].loc[t[i] - pd.Timedelta(hours=47): t[i]]
        miss = float(win[C.SENSOR_CHANNELS].isna().mean().mean() * 100)
        jump = float(np.max(Y[i]) - np.min(Y[i]))
        rh = float(ctx["humidity"].values[i]) if np.isfinite(ctx["humidity"].values[i]) else float("nan")
        bias = float(np.mean(P[i] - Y[i]))
        ev = events[i]
        if ev == "Regional haze (unseen)":
            cause = "Unseen extreme episode (no comparable event in training data)"
        elif ev in ("Bhogi bonfires", "Diwali fireworks", "New Year fireworks"):
            cause = "Festival emission spike - magnitude hard to anticipate"
        elif ev == "Cyclone":
            cause = "Cyclone washout - abrupt regime change"
        elif miss > 25:
            cause = "Sensor data gap in the input window"
        elif jump > 150:
            cause = "Abrupt pollution build-up / clearance within the horizon"
        elif rh > 90:
            cause = "Very high humidity - optical PM sensor bias"
        else:
            cause = "Synoptic (weather-driven) variability not visible in local sensors"
        cases.append({"station": st[i], "origin": str(t[i]), "event": ev or "-", "mean_actual": float(Y[i].mean()),
                      "mean_pred": float(P[i].mean()), "mae": float(err[i]), "bias": bias,
                      "missing_in_window_pct": miss, "humidity": rh, "range_in_horizon": jump, "cause": cause,
                      "actual": Y[i].round(1).tolist(), "pred": P[i].round(1).tolist(),
                      "lo": z["lo"][i].round(1).tolist(), "hi": z["hi"][i].round(1).tolist()})
    return cases


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def _lines(ax, x, series, xlabel, ylabel, title, models=("ensemble", "lstm", "lstm_standard", "transformer", "lightgbm", "persistence")):
    for m in models:
        if m in series:
            lw = 3 if m == "ensemble" else 1.8
            ls = "--" if m in ("persistence", "lstm_standard") else "-"
            ax.plot(x, series[m], color=MODEL_COLORS[m], lw=lw, ls=ls, marker="o", ms=4, label=name(m))
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.set_title(title)


def make_figures(R):
    plot_models = ["ensemble", "lstm", "lstm_standard", "transformer", "lightgbm", "persistence"]

    fig, axes = plt.subplots(1, 3, figsize=(18, 4.8))
    nz = R["noise"]
    _lines(axes[0], nz["levels_pct"], collect(None, nz["runs"], plot_models), "Injected sensor noise (% of reading)",
           "MAE (AQI, 1-24 h)", "A. Sensor noise")
    ms = R["missing"]
    _lines(axes[1], ms["rates_pct"], collect(None, ms["decay_clim"], plot_models), "Random packet loss (%)",
           "MAE (AQI, 1-24 h)", "C. Missing values (decay-to-climatology imputation)")
    og = R["outage"]
    _lines(axes[2], og["hours"], collect(None, og["runs"], plot_models), "Hours offline just before the forecast",
           "MAE (AQI, 1-24 h)", "D. Node outage before forecast")
    axes[2].legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.tight_layout()
    save(fig, "fm_01_noise_missing_outage.png")

    fig, axes = plt.subplots(1, 3, figsize=(18, 4.8))
    sp = R["spikes"]
    axes[0].plot(sp["rates_pct"], [r["ensemble"]["MAE"] for r in sp["qc_on"]], color=MODEL_COLORS["ensemble"], lw=3, marker="o", label="With QC (spike filter)")
    axes[0].plot(sp["rates_pct"], [r["ensemble"]["MAE"] for r in sp["qc_off"]], color=MODEL_COLORS["ensemble"], lw=2, ls="--", marker="o", label="Without QC")
    axes[0].set_title("B. Sensor spikes - value of quality control"); axes[0].set_xlabel("Spike rate (% of readings)")
    axes[0].set_ylabel("Ensemble MAE (AQI)"); axes[0].legend()
    for meth, ls in (("decay_clim", "-"), ("ffill", "--"), ("linear", ":")):
        axes[1].plot(ms["rates_pct"], [r["ensemble"]["MAE"] for r in ms[meth]], color=MODEL_COLORS["ensemble"], ls=ls, lw=2.4, marker="o",
                     label={"decay_clim": "Decay-to-climatology (ours, causal)", "ffill": "Forward fill (causal)", "linear": "Linear interpolation (non-causal)"}[meth])
    axes[1].set_title("C. Imputation strategy under packet loss"); axes[1].set_xlabel("Random packet loss (%)")
    axes[1].set_ylabel("Ensemble MAE (AQI)"); axes[1].legend()
    dr = R["drift"]
    _lines(axes[2], dr["gain_error_pct"], collect(None, dr["runs"], plot_models), "PM sensor gain error (%)",
           "MAE (AQI, 1-24 h)", "E. Uncorrected calibration drift")
    fig.tight_layout()
    save(fig, "fm_02_spikes_imputation_drift.png")

    S = R["seasonal"]
    fig, axes = plt.subplots(1, 2, figsize=(16, 4.8))
    seas = S["seasons"]
    ms_ = ["persistence", "lightgbm", "lstm", "ensemble", "lstm_no_winter"]
    x = np.arange(len(seas))
    w = 0.16
    for i, m in enumerate(ms_):
        axes[0].bar(x + (i - 2) * w, [S["by_season"][s][m]["MAE"] for s in seas], width=w * 0.92, color=MODEL_COLORS[m], label=name(m))
    axes[0].set_xticks(x, seas); axes[0].set_ylabel("MAE (AQI, 1-24 h)")
    axes[0].set_title("F. Error by season (2025)"); axes[0].legend(fontsize=8); axes[0].grid(axis="x", visible=False)
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    for m in ["persistence", "lstm_no_winter", "lstm", "ensemble"]:
        axes[1].plot(months, S["monthly_mae"][m], color=MODEL_COLORS[m], lw=3 if m == "ensemble" else 1.8, marker="o", ms=4, label=name(m))
    axes[1].set_title("F. Monthly error - winter haze & NE-monsoon festivals are hardest"); axes[1].set_ylabel("MAE (AQI, 1-24 h)")
    axes[1].legend()
    fig.tight_layout()
    save(fig, "fm_03_seasonal.png")

    E = R["extremes"]
    fig, axes = plt.subplots(1, 2, figsize=(16, 4.8))
    cats = list(E["by_category"])
    for i, m in enumerate(["lightgbm", "lstm", "ensemble"]):
        axes[0].bar(np.arange(len(cats)) + (i - 1) * 0.26, [E["by_category"][c][m]["Bias"] for c in cats], width=0.24, color=MODEL_COLORS[m], label=name(m))
    axes[0].axhline(0, color=TEXT, lw=1)
    axes[0].set_xticks(range(len(cats)), cats); axes[0].set_ylabel("Mean bias (predicted - actual)")
    axes[0].set_title("G. Systematic under-prediction of high-AQI hours"); axes[0].legend(); axes[0].grid(axis="x", visible=False)
    evs = list(E["by_event"])
    vals = [E["by_event"][e]["ensemble"]["MAE"] for e in evs]
    axes[1].barh(evs, vals, color=MODEL_COLORS["ensemble"], height=0.6)
    for yi, (e, v) in enumerate(zip(evs, vals)):
        axes[1].text(v, yi, f"  {v:.1f}  ({E['by_event'][e]['share_windows_pct']:.1f}% of windows, {E['by_event'][e]['ensemble']['share_sse_pct']:.0f}% of squared error)", va="center", fontsize=8.5, color=TEXT2)
    axes[1].set_xlim(0, max(vals) * 1.9)
    axes[1].set_xlabel("Ensemble MAE (AQI)"); axes[1].set_title("G. Error by episode in the forecast window"); axes[1].grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "fm_04_extremes_events.png")

    Hm = R["humidity"]
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.6))
    x = np.arange(len(Hm["bins"]))
    axes[0].bar(x - 0.2, Hm["raw_sensor_mae"], 0.38, color="#8a8a8a", label="Raw low-cost sensor AQI (now)")
    axes[0].bar(x + 0.2, Hm["model_h1_mae"], 0.38, color=MODEL_COLORS["ensemble"], label="Hybrid Ensemble, 1 h ahead")
    axes[0].set_xticks(x, Hm["bins"]); axes[0].set_xlabel("Relative humidity")
    axes[0].set_ylabel("MAE vs reference AQI"); axes[0].set_title("H. Humid air inflates optical PM readings")
    axes[0].legend(); axes[0].grid(axis="x", visible=False)
    D = R["drift_observed"]
    axes[1].bar(D["bins"], D["raw_pm25_ratio"], color="#8a8a8a", width=0.55)
    axes[1].axhline(1, color=TEXT, lw=1, ls="--")
    axes[1].set_ylabel("Median sensor / reference PM2.5"); axes[1].set_xlabel("Days since last field calibration")
    axes[1].set_title("E. Sensor gain drifts between calibration visits"); axes[1].grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, "fm_05_humidity_drift.png")

    cases = R["worst_cases"][:4]
    fig, axes = plt.subplots(1, len(cases), figsize=(18, 4.2), sharey=False)
    for ax, c in zip(np.atleast_1d(axes), cases):
        h = np.arange(1, 25)
        aqi_bands(ax, max(max(c["actual"]), max(c["hi"])) * 1.08)
        ax.fill_between(h, c["lo"], c["hi"], color=MODEL_COLORS["ensemble"], alpha=0.18, lw=0)
        ax.plot(h, c["actual"], color=TEXT, lw=1.8, label="Actual")
        ax.plot(h, c["pred"], color=MODEL_COLORS["ensemble"], lw=2.2, label="Forecast")
        ax.set_title(f"{c['station']} {c['origin'][:13]}h\n{c['cause'][:48]}", fontsize=9.5)
        ax.set_xlabel("Hours ahead")
    np.atleast_1d(axes)[0].legend(loc="upper left"); np.atleast_1d(axes)[0].set_ylabel("AQI")
    fig.tight_layout()
    save(fig, "fm_06_worst_cases.png")


# --------------------------------------------------------------------------- #
def taxonomy(R, M):
    e = R["extremes"]["by_event"]
    nz, ms, og, dr, sp = R["noise"], R["missing"], R["outage"], R["drift"], R["spikes"]
    pct = lambda a, b: (a / b - 1) * 100
    i20 = nz["levels_pct"].index(20)
    i30 = ms["rates_pct"].index(30)
    i24 = og["hours"].index(24)
    i30d = dr["gain_error_pct"].index(30)
    S = R["seasonal"]["by_season"]
    w = "Winter (Jan-Feb)"
    best_season = min(S, key=lambda s: S[s]["ensemble"]["MAE"])
    hz = e.get("Regional haze (unseen)", {})
    fest = [k for k in ("Bhogi bonfires", "Diwali fireworks", "New Year fireworks") if k in e]
    fest_mae = np.mean([e[k]["ensemble"]["MAE"] for k in fest]) if fest else float("nan")
    hum = R["humidity"]
    return [
        {"mode": "Unseen extreme episode", "category": "Distribution shift",
         "evidence": f"The 2025 regional haze covers {hz.get('share_windows_pct', 0):.1f}% of test windows but causes "
                     f"{hz.get('ensemble', {}).get('share_sse_pct', 0):.0f}% of the ensemble's squared error "
                     f"(MAE {hz.get('ensemble', {}).get('MAE', 0):.1f} vs {e['Normal conditions']['ensemble']['MAE']:.1f} normally); "
                     f"bias {hz.get('ensemble', {}).get('Bias', 0):+.1f} (under-prediction).",
         "mitigation": "Add regional/upwind data (satellite AOD, city CAAQMS feeds) and weather forecasts; trigger an alert when "
                       "inputs leave the training range; retrain as new extremes are observed."},
        {"mode": "Festival emission spikes", "category": "Rare events",
         "evidence": f"Bhogi / Diwali / New-Year windows: ensemble MAE {fest_mae:.1f} - calendar flags tell the model *when*, "
                     f"but the *magnitude* varies from year to year.",
         "mitigation": "Known-future calendar covariates (implemented); event-specific uplift models trained on multi-year history."},
        {"mode": "Sensor noise", "category": "Sensor",
         "evidence": f"20% noise raises ensemble MAE by {pct(nz['runs'][i20]['ensemble']['MAE'], nz['runs'][0]['ensemble']['MAE']):.0f}% "
                     f"(robust-trained LSTM +{pct(nz['runs'][i20]['lstm']['MAE'], nz['runs'][0]['lstm']['MAE']):.0f}% vs "
                     f"standard LSTM +{pct(nz['runs'][i20]['lstm_standard']['MAE'], nz['runs'][0]['lstm_standard']['MAE']):.0f}%).",
         "mitigation": "Noise-augmented (robust) training, Huber loss, multi-sensor fusion (implemented)."},
        {"mode": "Sensor spikes / glitches", "category": "Sensor",
         "evidence": f"At 5% spike rate ensemble MAE is {sp['qc_on'][3]['ensemble']['MAE']:.1f} with QC vs "
                     f"{sp['qc_off'][3]['ensemble']['MAE']:.1f} without; QC detects injected spikes with "
                     f"{M.get('spike_precision', 0):.0f}% precision / {M.get('spike_recall', 0):.0f}% recall.",
         "mitigation": "Cross-sensor-consistent spike filter + stuck-sensor detector (implemented)."},
        {"mode": "Missing values (packet loss)", "category": "Data",
         "evidence": f"30% random loss: MAE {ms['decay_clim'][i30]['ensemble']['MAE']:.1f} with decay-to-climatology vs "
                     f"{ms['ffill'][i30]['ensemble']['MAE']:.1f} forward-fill (clean: {ms['decay_clim'][0]['ensemble']['MAE']:.1f}).",
         "mitigation": "Causal decay-to-climatology imputation + missing-mask features + outage augmentation (implemented)."},
        {"mode": "Node outage before forecast", "category": "Data",
         "evidence": f"Losing the last 24 h raises MAE from {og['runs'][0]['ensemble']['MAE']:.1f} to {og['runs'][i24]['ensemble']['MAE']:.1f} "
                     f"(robust LSTM {og['runs'][i24]['lstm']['MAE']:.1f} vs standard LSTM {og['runs'][i24]['lstm_standard']['MAE']:.1f}).",
         "mitigation": "Fallback to neighbouring stations; widen intervals when the mask fraction is high."},
        {"mode": "Calibration drift", "category": "Sensor",
         "evidence": f"An uncorrected 30% PM gain error raises ensemble MAE from {dr['runs'][0]['ensemble']['MAE']:.1f} to "
                     f"{dr['runs'][i30d]['ensemble']['MAE']:.1f}; field data show sensor/reference PM2.5 ratio drifting from "
                     f"{R['drift_observed']['raw_pm25_ratio'][0]:.2f} to {R['drift_observed']['raw_pm25_ratio'][-1]:.2f} between visits.",
         "mitigation": "Quarterly co-location calibration; online drift correction against the reference super-site."},
        {"mode": "Seasonal variation", "category": "Seasonality",
         "evidence": f"Ensemble MAE {S[w]['ensemble']['MAE']:.1f} in winter vs {S[best_season]['ensemble']['MAE']:.1f} in {best_season}; "
                     f"an LSTM trained without winter months reaches {S[w]['lstm_no_winter']['MAE']:.1f} in winter "
                     f"(+{pct(S[w]['lstm_no_winter']['MAE'], S[w]['lstm']['MAE']):.0f}% vs full-year LSTM).",
         "mitigation": "Train on complete annual cycles; cyclical day-of-year features; seasonal re-training (implemented)."},
        {"mode": "High humidity sensor bias", "category": "Sensor",
         "evidence": f"Raw sensor AQI error grows from {hum['raw_sensor_mae'][0]:.1f} (RH<60%) to {hum['raw_sensor_mae'][-1]:.1f} (RH>90%); "
                     f"the model's 1-h error stays at {hum['model_h1_mae'][0]:.1f}-{hum['model_h1_mae'][-1]:.1f} because humidity is an input.",
         "mitigation": "Humidity as model input (implemented); heated inlets or kappa-Köhler correction on sensor firmware."},
    ]


def run():
    t0 = time.time()
    engine = ForecastEngine()
    df = pd.read_csv(C.RAW_DATA_PATH)
    bench = StressBench(engine, df)
    print(f"[Failure modes] {len(bench.origins):,} stress-test windows (every 6th hour of {C.TEST_YEAR})")
    R = {}
    print("[A] sensor noise"); R["noise"] = stress_noise(bench)
    print("[B] spikes"); R["spikes"] = stress_spikes(bench)
    print("[C] missing values"); R["missing"] = stress_missing(bench)
    print("[D] outage before forecast"); R["outage"] = stress_outage(bench)
    print("[E] calibration drift"); R["drift"] = stress_drift(bench)

    z, t, st, ctx, events = load_test_frame(df)
    models = ["persistence", "seasonal_naive", "ridge", "lightgbm", "lstm", "bilstm_attn", "transformer", "ensemble",
              "lstm_standard", "lstm_no_winter"]
    models = [m for m in models if f"P_{m}" in z.files]
    print("[F] seasonal"); R["seasonal"] = seasonal_analysis(z, t, models)
    print("[G] extremes"); R["extremes"] = extremes_analysis(z, events, models)
    print("[H] humidity"); R["humidity"] = humidity_analysis(z, ctx)
    R["drift_observed"] = drift_observational(z, ctx)
    print("[I] worst cases"); R["worst_cases"] = worst_cases(z, t, st, ctx, events, df_raw=df)

    with open(C.RESULTS_DIR / "dataset_summary.json", encoding="utf-8") as f:
        qc = json.load(f).get("qc_evaluation", {})
    R["taxonomy"] = taxonomy(R, {"spike_precision": qc.get("spike", {}).get("precision", 0),
                                 "spike_recall": qc.get("spike", {}).get("recall", 0)})
    R["meta"] = {"stress_windows": int(len(bench.origins)), "stride_h": 6, "test_year": C.TEST_YEAR,
                 "stress_models": STRESS_MODELS, "runtime_s": time.time() - t0}
    with open(C.RESULTS_DIR / "failure_mode_summary.json", "w", encoding="utf-8") as f:
        json.dump(rounded(R, 3), f, indent=1)
    make_figures(R)
    print(f"[Failure modes] done in {(time.time() - t0) / 60:.1f} min -> results/failure_mode_summary.json")
    for row in R["taxonomy"]:
        print(f"  - {row['mode']}: {row['evidence']}")
    return R


if __name__ == "__main__":
    run()
