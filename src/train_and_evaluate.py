"""
End-to-end training & benchmarking
==================================

1. Load (or generate) the campus sensor dataset.
2. Fit the preprocessing pipeline on the 2024 training split; preprocess everything.
3. Score the QC stage against the ground-truth fault log.
4. Fit baselines: calibrated persistence, seasonal naive, ridge, LightGBM.
5. Train deep models (LSTM, BiLSTM+Attention, Transformer) with robust augmentation,
   plus two ablations (LSTM without augmentation, LSTM trained without winter).
6. Fit the hybrid ensemble + split-conformal intervals on the validation split.
7. Evaluate everything on the full unseen 2025 test year (all 24 horizons).
8. Save artefacts, metrics, predictions and figures.

Run:  python -m src.train_and_evaluate
"""

import json
import os
import sys
import time
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src import config as C  # noqa: E402
from src.aqi_calculator import CATEGORY_NAMES, category_index  # noqa: E402
from src.data_preprocessor import (FEAT_IDX, FEATURE_NAMES, N_FEATURES, QC_SPIKE, QC_STUCK,  # noqa: E402
                                   AirQualityPipeline, tabular_feature_names, tabular_features)
from src.evaluation import by_horizon, confusion, interval_scores, metrics, rounded  # noqa: E402
from src.inference import ForecastEngine  # noqa: E402
from src.models import (DL_CLASSES, HybridEnsemble, LightGBMForecaster, PersistenceForecaster,  # noqa: E402
                        RidgeForecaster)
from src.training import predict_scaled, set_seed, train_dl  # noqa: E402

WINTER_MONTHS = [12, 1, 2]


class Tee:
    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8")

    def __call__(self, *msg):
        line = " ".join(str(m) for m in msg)
        print(line, flush=True)
        self.f.write(line + "\n")
        self.f.flush()


# --------------------------------------------------------------------------- #
def evaluate_qc(data, fault_log: pd.DataFrame) -> dict:
    """Precision / recall of spike and stuck detection against injected faults."""
    out = {}
    for ftype, code in (("spike", QC_SPIKE), ("stuck", QC_STUCK)):
        tp = fp = fn = 0
        per_channel = {}
        for st, fr in data.frames.items():
            fl = fault_log[(fault_log.station_id == st) & (fault_log.fault_type == ftype)]
            for ch in C.SENSOR_CHANNELS:
                truth = pd.Series(False, index=fr.index)
                for _, r in fl[fl.channel == ch].iterrows():
                    truth.loc[pd.Timestamp(r.start):pd.Timestamp(r.end)] = True
                # a fault hidden by a missing reading cannot be detected - exclude those points
                observable = fr[f"raw_{ch}"].notna()
                pred = fr[f"flag_{ch}"] == code
                t, p = truth & observable, pred & observable
                c_tp, c_fp, c_fn = int((t & p).sum()), int((~t & p).sum()), int((t & ~p).sum())
                tp, fp, fn = tp + c_tp, fp + c_fp, fn + c_fn
                pc = per_channel.setdefault(ch, [0, 0, 0])
                pc[0] += c_tp; pc[1] += c_fp; pc[2] += c_fn
        prec = tp / max(tp + fp, 1) * 100
        rec = tp / max(tp + fn, 1) * 100
        out[ftype] = {"precision": prec, "recall": rec, "f1": 2 * prec * rec / max(prec + rec, 1e-9),
                      "tp": tp, "fp": fp, "fn": fn,
                      "per_channel": {ch: {"tp": v[0], "fp": v[1], "fn": v[2]} for ch, v in per_channel.items()
                                      if sum(v) > 0}}
    return out


def dataset_summary(df: pd.DataFrame, data, fault_log: pd.DataFrame) -> dict:
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    miss = df.groupby("station_id")[C.SENSOR_CHANNELS].apply(lambda g: g.isna().mean() * 100)
    flags = {}
    for st, fr in data.frames.items():
        counts = {}
        for ch in C.SENSOR_CHANNELS:
            vc = fr[f"flag_{ch}"].value_counts()
            for code, n in vc.items():
                counts[int(code)] = counts.get(int(code), 0) + int(n)
        flags[st] = counts
    by_month = df.groupby([df.timestamp.dt.year, df.timestamp.dt.month])["aqi"].mean()
    return {
        "rows": int(len(df)), "stations": C.STATION_IDS,
        "start": str(df.timestamp.min()), "end": str(df.timestamp.max()),
        "hours_per_station": int(len(df) / df.station_id.nunique()),
        "missing_pct_by_station": miss.round(2).to_dict(orient="index"),
        "missing_pct_overall": float(df[C.SENSOR_CHANNELS].isna().mean().mean() * 100),
        "qc_flag_counts": flags,
        "fault_counts": fault_log.groupby(["station_id", "fault_type"]).size().unstack(fill_value=0).to_dict(orient="index"),
        "aqi_category_pct": {str(y): g.value_counts(normalize=True).mul(100).reindex(CATEGORY_NAMES).fillna(0).round(2).to_dict()
                             for y, g in df.groupby(df.timestamp.dt.year)["aqi_category"]},
        "aqi_stats_by_station": df.groupby("station_id")["aqi"].describe().round(2).to_dict(orient="index"),
        "monthly_mean_aqi": {f"{y}-{m:02d}": round(v, 2) for (y, m), v in by_month.items()},
        "dominant_pollutant_pct": df["dominant_pollutant"].value_counts(normalize=True).mul(100).round(2).to_dict(),
        "events": df[df.event.fillna("") != ""].groupby("event")["aqi"].agg(["count", "mean", "max"]).round(1).to_dict(orient="index"),
        "pollutant_means_ref": {p: float(df[f"ref_{p}"].mean()) for p in C.POLLUTANTS},
        "pollutant_means_sensor": {p: float(df[p].mean()) for p in C.POLLUTANTS},
    }


# --------------------------------------------------------------------------- #
def run(quick: bool = False):
    t_all = time.time()
    for d in (C.RESULTS_DIR, C.FIGURES_DIR, C.MODELS_DIR):
        os.makedirs(d, exist_ok=True)
    log = Tee(C.RESULTS_DIR / "training_log.txt")
    set_seed()
    log(f"=== AeroSense DL training run  {datetime.now():%Y-%m-%d %H:%M} ===")

    if not C.RAW_DATA_PATH.exists():
        from src.dataset_generator import save_default_datasets
        save_default_datasets()
    df = pd.read_csv(C.RAW_DATA_PATH)
    fault_log = pd.read_csv(C.FAULT_LOG_PATH)
    log(f"[Data] {len(df):,} rows from {df.station_id.nunique()} stations")

    pipe = AirQualityPipeline().fit(df)
    data = pipe.process(df)
    pipe.save(C.MODELS_DIR / "pipeline.joblib")
    tr, va, te = (pipe.origins(data, s) for s in ("train", "val", "test"))
    log(f"[Data] windows  train {len(tr):,} | val {len(va):,} | test {len(te):,}  "
        f"(lookback {pipe.lookback} h, horizon {pipe.horizon} h, {N_FEATURES} features)")

    qc = evaluate_qc(data, fault_log)
    log(f"[QC] spike detection  precision {qc['spike']['precision']:.1f}%  recall {qc['spike']['recall']:.1f}%")
    log(f"[QC] stuck detection  precision {qc['stuck']['precision']:.1f}%  recall {qc['stuck']['recall']:.1f}%")
    summary = dataset_summary(df, data, fault_log)
    summary["qc_evaluation"] = qc
    summary["windows"] = {"train": int(len(tr)), "val": int(len(va)), "test": int(len(te))}
    summary["feature_names"] = FEATURE_NAMES
    with open(C.RESULTS_DIR / "dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump(rounded(summary, 3), f, indent=1)

    wins = lambda o: pipe.windows(data, o)[0]
    manifest = {"created": datetime.now().isoformat(timespec="seconds"), "feature_names": FEATURE_NAMES,
                "lookback": pipe.lookback, "horizon": pipe.horizon, "dl": {}}
    histories, train_times = {}, {}

    # ---------------- baselines ----------------
    j = FEAT_IDX["aqi_sensor"]
    rows_tr = np.concatenate([np.arange(s0, s1) for s0, s1 in data.seg_bounds.values()])
    rows_tr = rows_tr[pipe.split_of(data.times[rows_tr]) == "train"]
    aqi_s_now = data.feats[rows_tr, j] * pipe.sd[j] + pipe.mu[j]
    persist = PersistenceForecaster(False).fit(aqi_s_now, data.target[rows_tr])
    snaive = PersistenceForecaster(True).fit(aqi_s_now, data.target[rows_tr])
    manifest["persistence"] = [float(persist.a), float(persist.b)]
    manifest["seasonal_naive"] = [float(snaive.a), float(snaive.b)]
    log(f"[Baseline] sensor-AQI calibration: ref = {persist.a:.3f} * sensor + {persist.b:.2f}")

    def tab(o):
        return np.concatenate([tabular_features(wins(o[i:i + 4096])) for i in range(0, len(o), 4096)])
    Ttr, Tva = tab(tr), tab(va)
    Ytr, Yva = pipe.target_actual(data, tr), pipe.target_actual(data, va)

    t0 = time.time()
    ridge = RidgeForecaster().fit(Ttr, Ytr)
    train_times["ridge"] = time.time() - t0
    joblib.dump(ridge, C.MODELS_DIR / "ridge.joblib")
    log(f"[Ridge] fitted in {train_times['ridge']:.1f}s")

    t0 = time.time()
    lgbm = LightGBMForecaster(n_estimators=150 if quick else 600).fit(Ttr, Ytr, Tva, Yva)
    train_times["lightgbm"] = time.time() - t0
    joblib.dump(lgbm, C.MODELS_DIR / "lightgbm.joblib")
    log(f"[LightGBM] 24 horizon models fitted in {train_times['lightgbm']:.1f}s "
        f"(median best iteration {int(np.median(lgbm.best_iters))})")
    imp = lgbm.feature_importance()
    names = tabular_feature_names()
    order = np.argsort(imp)[::-1][:20]
    feature_importance = [{"feature": names[i], "gain": float(imp[i] / imp.sum() * 100)} for i in order]
    del Ttr

    # ---------------- deep models ----------------
    cfg = dict(C.TRAIN_CFG)
    if quick:
        cfg.update(max_epochs=3, patience=2)
    dl_jobs = [("lstm", True, None), ("bilstm_attn", True, None), ("transformer", True, None),
               ("lstm_standard", False, None), ("lstm_no_winter", True, WINTER_MONTHS)]
    for name, augment, exclude in dl_jobs:
        tr_o, va_o = tr, va
        if exclude:
            keep = [m for m in range(1, 13) if m not in exclude]
            tr_o = pipe.origins(data, "train", months=keep)
            va_o = pipe.origins(data, "val", months=keep)
        cls = DL_CLASSES[name]
        kwargs = dict(input_dim=N_FEATURES, horizon=pipe.horizon)
        if name == "transformer":
            kwargs["seq_len"] = pipe.lookback
        set_seed()
        model = cls(**kwargs)
        model, hist = train_dl(model, pipe, data, tr_o, va_o, augment=augment, cfg=cfg, name=name, log=log)
        torch.save(model.state_dict(), C.MODELS_DIR / f"{name}.pt")
        manifest["dl"][name] = {"class": cls.__name__, "config": model.config, "file": f"{name}.pt",
                                "augmented": augment, "excluded_months": exclude or []}
        histories[name] = hist
        train_times[name] = hist["train_time_s"]

    # ---------------- ensemble ----------------
    val_preds = {"lightgbm": lgbm.predict(Tva)}
    Xva = wins(va)
    for name in ["lstm", "bilstm_attn", "transformer"]:
        model = DL_CLASSES[name](**manifest["dl"][name]["config"])
        model.load_state_dict(torch.load(C.MODELS_DIR / f"{name}.pt"))
        val_preds[name] = pipe.inverse_y(predict_scaled(model, Xva))
    ens = HybridEnsemble(C.ENSEMBLE_MEMBERS, alpha=C.CONFORMAL_ALPHA).fit(val_preds, Yva)
    manifest["ensemble"] = ens.to_dict()
    with open(C.MODELS_DIR / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1)
    w_mean = dict(zip(ens.members, ens.weights.mean(axis=0).round(3)))
    log(f"[Ensemble] mean convex weights {w_mean} | conformal q(h=1) {ens.q[0]:.3f}, q(h=24) {ens.q[-1]:.3f}")
    del Xva, Tva

    # ---------------- test-year evaluation ----------------
    engine = ForecastEngine()
    log(f"[Eval] forecasting {len(te):,} test windows with {len(engine.available)} models ...")
    preds = engine.predict_chunked(wins, te)
    Yte = pipe.target_actual(data, te)
    lo, hi = engine.interval(preds["ensemble"])
    st_te = data.station[te]

    results = {"models": {}}
    rmse_persist = by_horizon(Yte, preds["persistence"])["RMSE"]
    for name in engine.available:
        P = preds[name]
        bh = by_horizon(Yte, P)
        entry = {
            "display": C.MODEL_DISPLAY[name],
            "family": ("Naive" if name in ("persistence", "seasonal_naive") else
                       "Machine learning" if name in ("ridge", "lightgbm") else
                       "Ensemble" if name == "ensemble" else
                       "Ablation" if name in ("lstm_standard", "lstm_no_winter") else "Deep learning"),
            "overall": metrics(Yte, P),
            "by_horizon": bh,
            "skill_vs_persistence": [1 - a / b for a, b in zip(bh["RMSE"], rmse_persist)],
            "at": {f"h{h}": metrics(Yte[:, h - 1], P[:, h - 1]) for h in C.REPORT_HORIZONS},
            "per_station": {st: metrics(Yte[st_te == st], P[st_te == st]) for st in C.STATION_IDS},
            "train_time_s": train_times.get(name, 0.0),
        }
        if name in histories:
            entry["n_params"] = histories[name]["n_params"]
            entry["best_epoch"] = histories[name]["best_epoch"]
        results["models"][name] = entry
        o = entry["overall"]
        log(f"[Test] {C.MODEL_DISPLAY[name]:<30} MAE {o['MAE']:6.2f}  RMSE {o['RMSE']:6.2f}  R2 {o['R2']:.3f}  "
            f"CatAcc {o['CatAcc']:5.1f}%  h1 MAE {entry['at']['h1']['MAE']:5.2f}  h24 MAE {entry['at']['h24']['MAE']:5.2f}")

    cov_h = [interval_scores(Yte[:, h], lo[:, h], hi[:, h]) for h in range(pipe.horizon)]
    results["ensemble"] = {
        "members": ens.members, "weights_by_horizon": ens.weights.tolist(),
        "mean_weights": {m: float(w) for m, w in w_mean.items()},
        "conformal_alpha": ens.alpha, "conformal_q": ens.q.tolist(),
        "coverage_overall": interval_scores(Yte, lo, hi),
        "coverage_by_horizon": [c["coverage"] for c in cov_h],
        "width_by_horizon": [c["mean_width"] for c in cov_h],
    }
    results["confusion"] = {f"h{h}": confusion(Yte[:, h - 1], preds["ensemble"][:, h - 1]) for h in (1, 6, 24)}
    results["category_names"] = CATEGORY_NAMES
    results["training_history"] = {k: {kk: v[kk] for kk in ("train_loss", "val_loss", "val_mae", "epoch_time")}
                                   for k, v in histories.items()}
    results["feature_importance_lightgbm"] = feature_importance

    # mean BiLSTM attention over test windows (by lag) and by AQI regime
    att = []
    for i in range(0, len(te), 4096):
        att.append(engine.attention(wins(te[i:i + 4096])))
    att = np.concatenate(att)
    high = Yte[:, 0] > 200
    results["attention"] = {"mean": att.mean(0).tolist(),
                            "high_aqi": att[high].mean(0).tolist() if high.any() else None,
                            "low_aqi": att[~high].mean(0).tolist()}
    results["meta"] = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "lookback_h": pipe.lookback, "horizon_h": pipe.horizon, "n_features": N_FEATURES,
        "train_period": f"{C.TRAIN_YEAR} (excluding days {C.VAL_DAYS_OF_MONTH[0]}-{C.VAL_DAYS_OF_MONTH[1]} of each month)",
        "val_period": f"{C.TRAIN_YEAR}, days {C.VAL_DAYS_OF_MONTH[0]}-{C.VAL_DAYS_OF_MONTH[1]} of every month",
        "test_period": f"{C.TEST_YEAR} (entire year, unseen)",
        "windows": summary["windows"], "report_horizons": C.REPORT_HORIZONS,
        "quick_mode": quick, "total_time_s": time.time() - t_all,
    }
    with open(C.RESULTS_DIR / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(rounded(results, 4), f, indent=1)

    np.savez_compressed(
        C.RESULTS_DIR / "test_predictions.npz", origins=te, times=data.times[te].values.astype("int64"),
        station=st_te.astype(str), Y=Yte.astype(np.float32), lo=lo.astype(np.float32), hi=hi.astype(np.float32),
        **{f"P_{k}": v for k, v in preds.items()})
    log(f"[Done] artefacts saved to {C.MODELS_DIR} and {C.RESULTS_DIR}  ({(time.time() - t_all) / 60:.1f} min)")

    try:
        from src.plots import make_benchmark_figures
        make_benchmark_figures()
        log("[Figures] benchmark figures written to results/figures")
    except Exception as e:  # figures are optional
        log(f"[Figures] skipped: {e!r}")
    return results


if __name__ == "__main__":
    run(quick="--quick" in sys.argv)
