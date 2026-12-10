"""
Publication-quality figures (PNG, 200 dpi) for the report, paper and slides.

Colours follow a fixed, colour-blind-validated categorical order and are tied to
the model (entity), never to its rank, so a model keeps its colour everywhere.
"""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src import config as C  # noqa: E402
from src.aqi_calculator import AQI_CATEGORIES  # noqa: E402

MODEL_COLORS = {
    "ensemble": "#257de0", "lstm": "#f47230", "bilstm_attn": "#00b894", "transformer": "#f2a600",
    "lightgbm": "#ee7fac", "ridge": "#008a17", "persistence": "#8a8a8a", "seasonal_naive": "#b5b5b5",
    "lstm_standard": "#6a4ce2", "lstm_no_winter": "#ec4647",
}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
MAIN_ORDER = ["persistence", "seasonal_naive", "ridge", "lightgbm", "lstm", "bilstm_attn", "transformer", "ensemble"]

plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight", "font.family": "DejaVu Sans",
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": "#bdbdbd", "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "lines.linewidth": 2.0, "figure.facecolor": "white", "axes.facecolor": "white",
})


def name(k):
    return C.MODEL_DISPLAY.get(k, k)


def save(fig, fname):
    os.makedirs(C.FIGURES_DIR, exist_ok=True)
    fig.savefig(C.FIGURES_DIR / fname)
    plt.close(fig)


def aqi_bands(ax, ymax, alpha=0.10):
    lo = 0
    for hi, cat, col, _ in AQI_CATEGORIES:
        top = min(hi, 500)
        if lo < ymax:
            ax.axhspan(lo, min(top, ymax), color=col, alpha=alpha, lw=0, zorder=0)
        lo = top


def load():
    with open(C.RESULTS_DIR / "metrics_summary.json", encoding="utf-8") as f:
        m = json.load(f)
    z = np.load(C.RESULTS_DIR / "test_predictions.npz", allow_pickle=True)
    return m, z


# --------------------------------------------------------------------------- #
def fig_model_comparison(m):
    models = [k for k in MAIN_ORDER if k in m["models"]]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, key, title, fmt in zip(axes, ["MAE", "R2", "CatAcc"],
                                   ["MAE (AQI points) - lower is better", "R² - higher is better",
                                    "AQI category accuracy (%) - higher is better"], ["{:.1f}", "{:.3f}", "{:.1f}"]):
        vals = [m["models"][k]["overall"][key] for k in models]
        y = np.arange(len(models))
        ax.barh(y, vals, color=[MODEL_COLORS[k] for k in models], height=0.62)
        for yi, v in zip(y, vals):
            ax.text(v, yi, " " + fmt.format(v), va="center", fontsize=9, color=TEXT)
        ax.set_yticks(y, [name(k) for k in models] if ax is axes[0] else [""] * len(models))
        ax.set_title(title, fontsize=11)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, max(vals) * 1.18)
    fig.suptitle("Test-year (2025) performance, averaged over 1-24 h horizons", x=0.01, ha="left",
                 fontweight="bold", fontsize=13)
    fig.tight_layout()
    save(fig, "01_model_comparison.png")


def fig_horizon(m):
    models = [k for k in MAIN_ORDER if k in m["models"]]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    h = np.arange(1, 25)
    for k in models:
        bh = m["models"][k]["by_horizon"]
        lw, z = (3.0, 5) if k == "ensemble" else (1.8, 3)
        ls = "--" if k in ("persistence", "seasonal_naive") else "-"
        axes[0].plot(h, bh["MAE"], color=MODEL_COLORS[k], lw=lw, ls=ls, zorder=z, label=name(k))
        axes[1].plot(h, bh["R2"], color=MODEL_COLORS[k], lw=lw, ls=ls, zorder=z, label=name(k))
    axes[0].set_title("Forecast error grows with lead time")
    axes[0].set_xlabel("Forecast horizon (hours ahead)"); axes[0].set_ylabel("MAE (AQI)")
    axes[1].set_title("Explained variance by lead time")
    axes[1].set_xlabel("Forecast horizon (hours ahead)"); axes[1].set_ylabel("R²")
    axes[1].legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    for ax in axes:
        ax.set_xticks([1, 3, 6, 12, 18, 24])
    fig.tight_layout()
    save(fig, "02_error_by_horizon.png")


def fig_forecast_example(m, z):
    times = pd.to_datetime(z["times"])
    st = z["station"]
    Y, P, lo, hi = z["Y"], z["P_ensemble"], z["lo"], z["hi"]
    fig, axes = plt.subplots(2, 1, figsize=(15, 7.5), sharex=True)
    sel = (st == "GATE") & (times >= "2025-10-14") & (times < "2025-10-28")
    t = times[sel] + pd.Timedelta(hours=1)
    for ax, h in zip(axes, [1, 24]):
        tt = times[sel] + pd.Timedelta(hours=h)
        aqi_bands(ax, max(Y[sel, h - 1].max(), P[sel, h - 1].max()) * 1.1)
        ax.fill_between(tt, lo[sel, h - 1], hi[sel, h - 1], color=MODEL_COLORS["ensemble"], alpha=0.18, lw=0,
                        label="90 % conformal interval")
        ax.plot(tt, Y[sel, h - 1], color=TEXT, lw=1.6, label="Reference AQI (actual)")
        ax.plot(tt, P[sel, h - 1], color=MODEL_COLORS["ensemble"], lw=2.0, label=f"Hybrid Ensemble, {h} h ahead")
        ax.set_title(f"{h}-hour-ahead forecast - Main Gate station, October 2025 (includes Diwali)")
        ax.set_ylabel("AQI")
        ax.legend(loc="upper left", ncol=3)
    _ = t
    fig.tight_layout()
    save(fig, "03_forecast_example.png")


def fig_scatter(z):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    for ax, h in zip(axes, [1, 6, 24]):
        y, p = z["Y"][:, h - 1], z["P_ensemble"][:, h - 1]
        hb = ax.hexbin(y, p, gridsize=60, cmap="Blues", mincnt=1, bins="log", extent=(0, 500, 0, 500))
        ax.plot([0, 500], [0, 500], color=TEXT2, lw=1, ls="--")
        r2 = 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)
        ax.set_title(f"{h} h ahead  (R² = {r2:.3f})")
        ax.set_xlabel("Actual AQI"); ax.set_ylabel("Predicted AQI")
        ax.set_xlim(0, 500); ax.set_ylim(0, 500); ax.grid(False)
    fig.colorbar(hb, ax=axes, label="windows (log scale)", shrink=0.85)
    save(fig, "04_predicted_vs_actual.png")


def fig_confusion(m):
    cats = m["category_names"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for ax, h in zip(axes, ["h1", "h6", "h24"]):
        cm = np.array(m["confusion"][h], dtype=float)
        keep = cm.sum(1) + cm.sum(0) > 0
        cm = cm[keep][:, keep]
        labels = [c for c, k in zip(cats, keep) if k]
        row = cm / np.maximum(cm.sum(1, keepdims=True), 1) * 100
        ax.imshow(row, cmap="Blues", vmin=0, vmax=100)
        for i in range(len(labels)):
            for j in range(len(labels)):
                if cm[i, j] > 0:
                    ax.text(j, i, f"{row[i, j]:.0f}%", ha="center", va="center", fontsize=8,
                            color="white" if row[i, j] > 55 else TEXT)
        ax.set_xticks(range(len(labels)), labels, rotation=35, ha="right")
        ax.set_yticks(range(len(labels)), labels)
        ax.set_xlabel("Predicted category"); ax.set_ylabel("Actual category")
        acc = np.trace(cm) / cm.sum() * 100
        ax.set_title(f"{h[1:]} h ahead - accuracy {acc:.1f}%")
        ax.grid(False)
    fig.tight_layout()
    save(fig, "05_category_confusion.png")


def fig_training(m):
    hist = m["training_history"]
    keys = [k for k in ["lstm", "bilstm_attn", "transformer", "lstm_standard"] if k in hist]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    for k in keys:
        e = np.arange(1, len(hist[k]["train_loss"]) + 1)
        axes[0].plot(e, hist[k]["train_loss"], color=MODEL_COLORS[k], ls="--", lw=1.4)
        axes[0].plot(e, hist[k]["val_loss"], color=MODEL_COLORS[k], lw=2, label=name(k))
        axes[1].plot(e, hist[k]["val_mae"], color=MODEL_COLORS[k], lw=2, label=name(k))
    axes[0].set_title("Huber loss (dashed = train, solid = validation)")
    axes[0].set_xlabel("Epoch"); axes[0].set_yscale("log"); axes[0].legend()
    axes[1].set_title("Validation MAE (AQI, all horizons)")
    axes[1].set_xlabel("Epoch"); axes[1].legend()
    fig.tight_layout()
    save(fig, "06_training_curves.png")


def fig_attention(m):
    att = m.get("attention")
    if not att:
        return
    fig, ax = plt.subplots(figsize=(13, 4))
    L = len(att["mean"])
    lags = np.arange(-L + 1, 1)
    ax.bar(lags, att["mean"], color=MODEL_COLORS["bilstm_attn"], width=0.8, label="All test windows")
    if att.get("high_aqi"):
        ax.plot(lags, att["high_aqi"], color=TEXT, lw=1.8, marker="o", ms=3, label="Windows before AQI > 200")
    ax.set_xlabel("Hour relative to forecast origin (0 = now)")
    ax.set_ylabel("Mean attention weight")
    ax.set_title("BiLSTM temporal attention - which past hours drive the forecast")
    ax.legend()
    save(fig, "07_attention_profile.png")


def fig_importance(m):
    fi = m.get("feature_importance_lightgbm")
    if not fi:
        return
    fi = fi[:15][::-1]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.barh([f["feature"] for f in fi], [f["gain"] for f in fi], color=MODEL_COLORS["lightgbm"], height=0.6)
    ax.set_xlabel("Share of total split gain (%)")
    ax.set_title("LightGBM - top 15 engineered features")
    ax.grid(axis="y", visible=False)
    save(fig, "08_feature_importance.png")


def fig_ensemble(m):
    e = m["ensemble"]
    W = np.array(e["weights_by_horizon"])
    h = np.arange(1, W.shape[0] + 1)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    axes[0].stackplot(h, W.T * 100, colors=[MODEL_COLORS[k] for k in e["members"]],
                      labels=[name(k) for k in e["members"]], edgecolor="white", linewidth=1.5)
    axes[0].set_xlim(1, 24); axes[0].set_ylim(0, 100)
    axes[0].set_title("Ensemble weight per member and lead time")
    axes[0].set_xlabel("Forecast horizon (h)"); axes[0].set_ylabel("Weight (%)")
    axes[0].legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    axes[1].plot(h, e["coverage_by_horizon"], color=MODEL_COLORS["ensemble"], lw=2.4, label="Empirical coverage, 2025")
    axes[1].axhline((1 - e["conformal_alpha"]) * 100, color=TEXT2, ls="--", lw=1.2, label="Target 90 %")
    axes[1].set_ylim(70, 100)
    axes[1].set_title("Conformal 90 % intervals - coverage on the unseen year")
    axes[1].set_xlabel("Forecast horizon (h)"); axes[1].set_ylabel("Coverage (%)")
    axes[1].legend(loc="lower left")
    fig.tight_layout()
    save(fig, "09_ensemble_weights_and_coverage.png")


def fig_dataset():
    df = pd.read_csv(C.RAW_DATA_PATH, parse_dates=["timestamp"])
    fig, axes = plt.subplots(2, 1, figsize=(15, 7.5))
    daily = df.groupby([pd.Grouper(key="timestamp", freq="D"), "station_id"])["aqi"].mean().unstack()
    cols = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
    for c, st in zip(cols, C.STATION_IDS):
        axes[0].plot(daily.index, daily[st], color=c, lw=1.1, label=st)
    aqi_bands(axes[0], daily.max().max() * 1.05)
    axes[0].axvline(pd.Timestamp("2025-01-01"), color=TEXT, lw=1.2, ls="--")
    axes[0].text(pd.Timestamp("2024-12-20"), daily.max().max() * 0.95, "train / validate  ", ha="right", color=TEXT2)
    axes[0].text(pd.Timestamp("2025-01-12"), daily.max().max() * 0.95, "  unseen test year", ha="left", color=TEXT2)
    axes[0].set_title("Daily mean reference AQI at the five campus stations (2024-2025)")
    axes[0].set_ylabel("AQI"); axes[0].legend(ncol=5, loc="upper center")
    d = df[(df.station_id == "GATE") & (df.timestamp >= "2025-03-03") & (df.timestamp < "2025-03-10")]
    axes[1].plot(d.timestamp, d.pm25, color="#f47230", lw=1.4, label="PM2.5 low-cost sensor (raw)")
    axes[1].plot(d.timestamp, d.ref_pm25, color=TEXT, lw=1.6, label="PM2.5 reference")
    axes[1].set_title("Main Gate - one week of raw sensor vs reference PM2.5 (bus peaks, gaps, noise)")
    axes[1].set_ylabel("µg/m³"); axes[1].legend(loc="upper left")
    fig.tight_layout()
    save(fig, "00_dataset_overview.png")


def make_benchmark_figures():
    m, z = load()
    fig_dataset()
    fig_model_comparison(m)
    fig_horizon(m)
    fig_forecast_example(m, z)
    fig_scatter(z)
    fig_confusion(m)
    fig_training(m)
    fig_attention(m)
    fig_importance(m)
    fig_ensemble(m)


if __name__ == "__main__":
    make_benchmark_figures()
    print(f"Figures written to {C.FIGURES_DIR}")
