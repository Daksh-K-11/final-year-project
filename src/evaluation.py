"""
Forecast evaluation metrics.

MAE, RMSE, R², MAPE, bias, and two "prediction accuracy" measures:
  * AQI category accuracy - share of forecasts falling in the correct CPCB band
  * ±10 % accuracy        - share of forecasts within 10 % of the true AQI
Skill score vs persistence: 1 - RMSE_model / RMSE_persistence.
"""

from typing import Dict, List

import numpy as np

from src.aqi_calculator import category_index


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y, p = np.asarray(y_true, float).ravel(), np.asarray(y_pred, float).ravel()
    ok = np.isfinite(y) & np.isfinite(p)
    y, p = y[ok], p[ok]
    if len(y) == 0:
        return {k: float("nan") for k in ["MAE", "RMSE", "R2", "MAPE", "CatAcc", "Within10", "Bias", "N"]}
    err = p - y
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2)) or 1e-9
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "R2": 1.0 - ss_res / ss_tot,
        "MAPE": float(np.mean(np.abs(err) / np.maximum(y, 1.0)) * 100),
        "CatAcc": float(np.mean(category_index(y) == category_index(p)) * 100),
        "Within10": float(np.mean(np.abs(err) <= 0.10 * y) * 100),
        "Bias": float(np.mean(err)),
        "N": int(len(y)),
    }


def by_horizon(Y: np.ndarray, P: np.ndarray) -> Dict[str, List[float]]:
    rows = [metrics(Y[:, h], P[:, h]) for h in range(Y.shape[1])]
    return {k: [r[k] for r in rows] for k in rows[0] if k != "N"}


def confusion(y_true: np.ndarray, y_pred: np.ndarray, n_cat: int = 6) -> List[List[int]]:
    t, p = category_index(np.ravel(y_true)), category_index(np.ravel(y_pred))
    m = np.zeros((n_cat, n_cat), dtype=int)
    np.add.at(m, (t, p), 1)
    return m.tolist()


def interval_scores(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> Dict[str, float]:
    ok = np.isfinite(y)
    cover = (y >= lo) & (y <= hi)
    return {"coverage": float(cover[ok].mean() * 100), "mean_width": float((hi - lo)[ok].mean())}


def rounded(d, nd: int = 4):
    """Recursively round floats for compact JSON output."""
    if isinstance(d, dict):
        return {k: rounded(v, nd) for k, v in d.items()}
    if isinstance(d, (list, tuple)):
        return [rounded(v, nd) for v in d]
    if isinstance(d, (float, np.floating)):
        return None if not np.isfinite(d) else round(float(d), nd)
    if isinstance(d, np.integer):
        return int(d)
    return d
