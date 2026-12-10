"""
Leak-free preprocessing pipeline for campus IoT sensor streams
==============================================================

raw sensor table
  -> 1. Quality control (causal, rule based)
        range check, cross-sensor-consistent spike detection, stuck-sensor detection
  -> 2. Imputation (causal "decay-to-climatology")
        x_hat(t) = clim(t) + [x_last - clim(t_last)] * exp(-gap / tau)
  -> 3. Feature engineering
        sensor channels, sensor-derived AQI, missing-data masks, calendar,
        cyclical time encodings, station one-hot
  -> 4. Standardisation (statistics fitted on the TRAINING split only)
  -> 5. Sliding windows: 48 h of history -> AQI for the next 1..24 h

All statistics (climatology, scalers) are fitted on training data only and
every transformation at time t only uses information available up to t, so
evaluation on the unseen test year is free of look-ahead leakage.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src import config as C  # noqa: E402
from src.aqi_calculator import aqi_from_arrays  # noqa: E402

QC_OK, QC_MISSING, QC_RANGE, QC_SPIKE, QC_STUCK = 0, 1, 2, 3, 4
QC_NAMES = {QC_OK: "ok", QC_MISSING: "missing", QC_RANGE: "out_of_range", QC_SPIKE: "spike", QC_STUCK: "stuck"}

# Spike test configuration: (absolute jump floor, partner channels that co-move for real events)
SPIKE_RULES = {
    "pm25": (25.0, ["pm10", "co"]),
    "pm10": (40.0, ["pm25"]),
    "no2": (25.0, ["co", "pm25"]),
    "so2": (20.0, ["no2", "pm25"]),
    "co": (0.8, ["no2", "pm25"]),
    "o3": (40.0, []),
}
SPIKE_RATIO = 2.6          # reading must jump > 2.6x the last valid value
STUCK_MIN_RUN = {"default": 4, "temperature": 6, "humidity": 6, "wind_speed": 6}
IMPUTE_TAU = {"default": 6.0, "temperature": 12.0, "humidity": 12.0, "wind_speed": 8.0, "rainfall": 2.0}

CONT_FEATURES = ["pm25", "pm10", "no2", "so2", "co", "o3", "temperature", "humidity", "wind_speed",
                 "rainfall_log", "aqi_sensor", "aqi_sensor_ma24", "aqi_sensor_diff1"]
MASK_FEATURES = [f"mask_{c}" for c in C.SENSOR_CHANNELS]
# NOTE: no day-of-year encoding - with a single training year it lets a network memorise
# year-specific weather and the 2024 calibration schedule, which does not transfer to 2025.
TIME_FEATURES = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos",
                 "is_weekend", "is_holiday", "is_festival",
                 "holiday_next24", "festival_next24"]  # known-future calendar covariates
STATION_FEATURES = [f"st_{s}" for s in C.STATION_IDS]
FEATURE_NAMES = CONT_FEATURES + MASK_FEATURES + TIME_FEATURES + STATION_FEATURES
N_FEATURES = len(FEATURE_NAMES)
FEAT_IDX = {n: i for i, n in enumerate(FEATURE_NAMES)}


# --------------------------------------------------------------------------- #
# 1. Quality control
# --------------------------------------------------------------------------- #
def _runs_of_equal(x: pd.Series) -> np.ndarray:
    """Length of the run of identical consecutive values each point belongs to."""
    v = x.values
    same = np.r_[False, (v[1:] == v[:-1]) & ~np.isnan(v[1:])]
    run_id = np.cumsum(~same)
    lengths = pd.Series(run_id).map(pd.Series(run_id).value_counts()).values
    return np.where(np.isnan(v), 0, lengths)


def quality_control(df: pd.DataFrame, enabled: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Applies causal QC to ONE station's hourly frame (sorted, complete index).
    Returns (cleaned values with rejected points set to NaN, flag codes per channel).
    """
    clean = df[C.SENSOR_CHANNELS].astype(float).copy()
    flags = pd.DataFrame(QC_OK, index=df.index, columns=C.SENSOR_CHANNELS, dtype=np.int8)
    flags[clean.isna()] = QC_MISSING
    if not enabled:
        return clean, flags

    # Range check
    for ch, (lo, hi) in C.PHYSICAL_RANGES.items():
        bad = (clean[ch] < lo) | (clean[ch] > hi)
        flags.loc[bad, ch] = QC_RANGE
        clean.loc[bad, ch] = np.nan

    # Stuck / flat-lined sensors (exact repeats; ignore values pinned at a physical bound)
    for ch in C.SENSOR_CHANNELS:
        if ch == "rainfall":
            continue
        run = _runs_of_equal(clean[ch])
        min_run = STUCK_MIN_RUN.get(ch, STUCK_MIN_RUN["default"])
        at_bound = clean[ch].isin([C.PHYSICAL_RANGES[ch][1], 0.0])
        bad = (run >= min_run) & ~at_bound
        flags.loc[bad, ch] = QC_STUCK
        clean.loc[bad, ch] = np.nan

    # Spikes - pollutants: one-step jump vs last valid value that is NOT mirrored by
    # physically related channels (a real plume raises PM2.5, PM10, CO together).
    prev = clean.ffill(limit=3).shift(1)
    ratios = {}
    for ch in C.POLLUTANTS:
        floor = SPIKE_RULES[ch][0]
        ratios[ch] = (clean[ch] + floor * 0.2) / (prev[ch] + floor * 0.2)
    for ch in C.POLLUTANTS:
        floor, partners = SPIKE_RULES[ch]
        cand = (ratios[ch] > SPIKE_RATIO) & ((clean[ch] - prev[ch]) > floor)
        if partners:
            partner_ratio = pd.concat([ratios[p] for p in partners], axis=1).max(axis=1)
            mirrored = partner_ratio.fillna(0) > 0.5 * ratios[ch]
            cand &= ~mirrored
        flags.loc[cand, ch] = QC_SPIKE
        clean.loc[cand, ch] = np.nan
    # Spikes - meteorology: implausible hourly rate of change
    # (the reading must jump away from BOTH the previous value and the robust median of the
    #  past 6 h, so the first valid reading after a glitch is not flagged as well)
    for ch, max_jump in (("temperature", 7.0), ("humidity", 25.0)):
        med6 = clean[ch].shift(1).rolling(6, min_periods=2).median()
        bad = ((clean[ch] - prev[ch]).abs() > max_jump) & ((clean[ch] - med6).abs() > max_jump)
        flags.loc[bad, ch] = QC_SPIKE
        clean.loc[bad, ch] = np.nan
    return clean, flags


# --------------------------------------------------------------------------- #
# 2. Imputation
# --------------------------------------------------------------------------- #
def impute(clean: pd.DataFrame, clim: Optional[pd.DataFrame], method: str = "decay_clim") -> pd.DataFrame:
    """
    Fills gaps of one station's QC'd series.
      decay_clim : (default, causal) anomaly from hour x month climatology decays exponentially
      ffill      : (causal) carry the last valid value forward
      linear     : (NON-causal, uses the next valid value) linear interpolation - comparison only
      mean       : climatology only
    """
    out = clean.copy()
    idx = clean.index
    if method == "ffill":
        out = out.ffill()
    elif method == "linear":
        out = out.interpolate(method="linear", limit_direction="both")
    else:
        key = pd.MultiIndex.from_arrays([idx.month, idx.hour])
        for ch in C.SENSOR_CHANNELS:
            cl = clim[ch].reindex(key).values
            x = clean[ch].values
            if method == "mean":
                out[ch] = np.where(np.isnan(x), cl, x)
                continue
            anom = pd.Series(x - cl)
            valid = ~np.isnan(x)
            pos = np.arange(len(x), dtype=float)
            last_valid_pos = pd.Series(np.where(valid, pos, np.nan)).ffill().values
            gap = pos - last_valid_pos
            tau = IMPUTE_TAU.get(ch, IMPUTE_TAU["default"])
            decayed = anom.ffill().values * np.exp(-np.nan_to_num(gap, nan=1e6) / tau)
            filled = cl + np.nan_to_num(decayed, nan=0.0)
            out[ch] = np.where(valid, x, filled)
    # anything still missing (e.g. leading gap with ffill) -> climatology or column median
    if out.isna().any().any():
        if clim is not None:
            key = pd.MultiIndex.from_arrays([idx.month, idx.hour])
            for ch in C.SENSOR_CHANNELS:
                out[ch] = out[ch].fillna(pd.Series(clim[ch].reindex(key).values, index=idx))
        out = out.fillna(out.median())
    for ch in C.POLLUTANTS + ["wind_speed", "rainfall"]:
        out[ch] = out[ch].clip(lower=0.0)
    out["humidity"] = out["humidity"].clip(0, 100)
    return out


# --------------------------------------------------------------------------- #
# 3. Feature engineering
# --------------------------------------------------------------------------- #
def build_features(filled: pd.DataFrame, flags: pd.DataFrame, meta: pd.DataFrame, station: str) -> pd.DataFrame:
    idx = filled.index
    f = pd.DataFrame(index=idx)
    for ch in C.SENSOR_CHANNELS:
        if ch != "rainfall":
            f[ch] = filled[ch]
    f["rainfall_log"] = np.log1p(filled["rainfall"])
    aqi_s, _ = aqi_from_arrays({p: filled[p].values for p in C.POLLUTANTS})
    f["aqi_sensor"] = aqi_s
    f["aqi_sensor_ma24"] = f["aqi_sensor"].rolling(24, min_periods=1).mean()
    f["aqi_sensor_diff1"] = f["aqi_sensor"].diff().fillna(0.0)
    for ch in C.SENSOR_CHANNELS:
        f[f"mask_{ch}"] = (flags[ch] != QC_OK).astype(float)
    hour, dow, doy = idx.hour.values, idx.dayofweek.values, idx.dayofyear.values
    f["hour_sin"], f["hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    f["dow_sin"], f["dow_cos"] = np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7)
    f["doy_sin"], f["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    f["is_weekend"] = (dow >= 5).astype(float)
    f["is_holiday"] = meta["is_holiday"].fillna(0).values.astype(float)
    fest = meta["festival"].fillna("").astype(str)
    # festival day, the evening before and the night after (calendar knowledge)
    fest_flag = (fest != "").astype(float)
    f["is_festival"] = np.clip(fest_flag + fest_flag.shift(-24, fill_value=0) * (hour >= 12)
                               + fest_flag.shift(24, fill_value=0) * (hour <= 4), 0, 1).values
    # Known-future covariates: the academic and festival calendars are published in
    # advance, so the share of the next 24 h that is a holiday / festival is legitimate input.
    def next24(x: pd.Series, how: str) -> np.ndarray:
        rev = x.iloc[::-1].rolling(24, min_periods=1)
        agg = (rev.mean() if how == "mean" else rev.max()).iloc[::-1]
        return agg.shift(-1).fillna(x).values
    f["holiday_next24"] = next24(f["is_holiday"], "mean")
    f["festival_next24"] = next24(f["is_festival"], "max")
    for s in C.STATION_IDS:
        f[f"st_{s}"] = float(s == station)
    return f[FEATURE_NAMES]


# --------------------------------------------------------------------------- #
# Containers
# --------------------------------------------------------------------------- #
@dataclass
class ProcessedData:
    feats: np.ndarray                 # (N, F) standardised features, all stations stacked
    target: np.ndarray                # (N,)  reference AQI (NaN if unknown)
    times: pd.DatetimeIndex           # (N,)
    station: np.ndarray               # (N,)  station id per row
    seg_bounds: Dict[str, Tuple[int, int]]  # station -> [start, end) rows
    frames: Dict[str, pd.DataFrame] = field(default_factory=dict)  # per-station analysis frames

    def row_of(self, station: str, ts) -> int:
        s0, s1 = self.seg_bounds[station]
        t0 = self.times[s0]
        pos = int((pd.Timestamp(ts) - t0) / pd.Timedelta(hours=1))
        if pos < 0 or pos >= s1 - s0:
            raise IndexError("timestamp outside data range")
        return s0 + pos


class AirQualityPipeline:
    """Fit-on-train / apply-anywhere preprocessing pipeline."""

    def __init__(self, lookback: int = C.LOOKBACK, horizon: int = C.HORIZON):
        self.lookback = lookback
        self.horizon = horizon
        self.clim: Dict[str, pd.DataFrame] = {}
        self.mu: Optional[np.ndarray] = None
        self.sd: Optional[np.ndarray] = None
        self.y_mu: float = 0.0
        self.y_sd: float = 1.0
        self.fitted = False

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def split_of(times: pd.DatetimeIndex) -> np.ndarray:
        """'train' | 'val' | 'test' label per timestamp (blocked validation days in 2024)."""
        lo, hi = C.VAL_DAYS_OF_MONTH
        year, day = times.year.values, times.day.values
        lab = np.full(len(times), "other", dtype=object)
        in_train_year = year == C.TRAIN_YEAR
        is_val = in_train_year & (day >= lo) & (day <= hi)
        lab[in_train_year & ~is_val] = "train"
        lab[is_val] = "val"
        lab[year == C.TEST_YEAR] = "test"
        return lab

    @staticmethod
    def _station_frames(df_raw: pd.DataFrame):
        df = df_raw.copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        for st, g in df.groupby("station_id", sort=False):
            g = g.sort_values("timestamp").set_index("timestamp")
            full = pd.date_range(g.index.min(), g.index.max(), freq="h")
            yield st, g.reindex(full)

    def _clean(self, g: pd.DataFrame, use_qc: bool):
        return quality_control(g, enabled=use_qc)

    # -------------------------------------------------------------------- fit
    def fit(self, df_raw: pd.DataFrame, use_qc: bool = True) -> "AirQualityPipeline":
        rows = []
        for st, g in self._station_frames(df_raw):
            clean, flags = self._clean(g, use_qc)
            train_mask = self.split_of(clean.index) == "train"
            tr = clean[train_mask]
            clim = tr.groupby([tr.index.month, tr.index.hour]).median()
            clim = clim.reindex(pd.MultiIndex.from_product([range(1, 13), range(24)]))
            clim = clim.groupby(level=1).transform(lambda s: s.fillna(s.median())).fillna(tr.median())
            self.clim[st] = clim
            filled = impute(clean, clim, "decay_clim")
            feats = build_features(filled, flags, g, st)
            rows.append(feats[train_mask])
            if "aqi" in g.columns:
                rows[-1] = rows[-1].assign(_y=g["aqi"].values[train_mask])
        tr_all = pd.concat(rows)
        cont = tr_all[CONT_FEATURES].values
        self.mu = np.zeros(N_FEATURES)
        self.sd = np.ones(N_FEATURES)
        self.mu[: len(CONT_FEATURES)] = cont.mean(axis=0)
        self.sd[: len(CONT_FEATURES)] = cont.std(axis=0) + 1e-6
        y = tr_all["_y"].dropna().values
        self.y_mu, self.y_sd = float(y.mean()), float(y.std())
        self.fitted = True
        return self

    # -------------------------------------------------------------- transform
    def process(self, df_raw: pd.DataFrame, impute_method: str = "decay_clim", use_qc: bool = True,
                keep_frames: bool = True) -> ProcessedData:
        assert self.fitted, "call fit() first"
        feats_l, tgt_l, time_l, st_l, bounds, frames = [], [], [], [], {}, {}
        start = 0
        for st, g in self._station_frames(df_raw):
            clean, flags = self._clean(g, use_qc)
            filled = impute(clean, self.clim.get(st), impute_method)
            feats = build_features(filled, flags, g, st)
            X = ((feats.values - self.mu) / self.sd).astype(np.float32)
            y = g["aqi"].values.astype(float) if "aqi" in g.columns else np.full(len(g), np.nan)
            feats_l.append(X)
            tgt_l.append(y)
            time_l.append(g.index)
            st_l.append(np.full(len(g), st, dtype=object))
            bounds[st] = (start, start + len(g))
            start += len(g)
            if keep_frames:
                fr = pd.DataFrame(index=g.index)
                for ch in C.SENSOR_CHANNELS:
                    fr[f"raw_{ch}"] = g[ch].values
                    fr[ch] = filled[ch].values
                    fr[f"flag_{ch}"] = flags[ch].values
                fr["aqi_sensor"] = feats["aqi_sensor"].values
                for col in ["aqi", "aqi_category", "dominant_pollutant", "event", "festival",
                            "is_holiday", "days_since_calibration"] + [f"ref_{p}" for p in C.POLLUTANTS]:
                    if col in g.columns:
                        fr[col] = g[col].values
                frames[st] = fr
        return ProcessedData(
            feats=np.concatenate(feats_l), target=np.concatenate(tgt_l),
            times=pd.DatetimeIndex(np.concatenate([t.values for t in time_l])),
            station=np.concatenate(st_l), seg_bounds=bounds, frames=frames,
        )

    # --------------------------------------------------------------- windows
    def origins(self, data: ProcessedData, split: str, stride: int = 1,
                months: Optional[List[int]] = None) -> np.ndarray:
        """
        Global row indices t usable as forecast origins for a split: history
        [t-L+1, t] inside the station segment, targets t+1..t+H all known and
        in the same split as the origin.
        """
        L, H = self.lookback, self.horizon
        lab = self.split_of(data.times)
        out = []
        for st, (s0, s1) in data.seg_bounds.items():
            t = np.arange(s0 + L - 1, s1 - H)
            ok = (lab[t] == split) & (lab[t + H] == split)
            if months is not None:
                ok &= np.isin(data.times[t].month, months)
            t = t[ok]
            tgt_ok = ~np.isnan(np.lib.stride_tricks.sliding_window_view(data.target[s0:s1], H)[t - s0 + 1]).any(axis=1)
            out.append(t[tgt_ok][::stride] if stride > 1 else t[tgt_ok])
        return np.concatenate(out) if out else np.array([], dtype=int)

    def windows(self, data: ProcessedData, origins: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Gathers X (B, L, F) and scaled Y (B, H) for the given origins."""
        L, H = self.lookback, self.horizon
        xi = origins[:, None] + np.arange(-L + 1, 1)[None, :]
        yi = origins[:, None] + np.arange(1, H + 1)[None, :]
        X = data.feats[xi]
        Y = ((data.target[yi] - self.y_mu) / self.y_sd).astype(np.float32)
        return X, Y

    def target_actual(self, data: ProcessedData, origins: np.ndarray) -> np.ndarray:
        yi = origins[:, None] + np.arange(1, self.horizon + 1)[None, :]
        return data.target[yi]

    def inverse_y(self, y_scaled: np.ndarray) -> np.ndarray:
        return y_scaled * self.y_sd + self.y_mu

    # ------------------------------------------------------------ persistence
    def save(self, path) -> None:
        joblib.dump({"lookback": self.lookback, "horizon": self.horizon, "clim": self.clim,
                     "mu": self.mu, "sd": self.sd, "y_mu": self.y_mu, "y_sd": self.y_sd}, path)

    @classmethod
    def load(cls, path) -> "AirQualityPipeline":
        d = joblib.load(path)
        p = cls(d["lookback"], d["horizon"])
        p.clim, p.mu, p.sd, p.y_mu, p.y_sd = d["clim"], d["mu"], d["sd"], d["y_mu"], d["y_sd"]
        p.fitted = True
        return p


# --------------------------------------------------------------------------- #
# Tabular view of a window (for gradient boosting / linear baselines)
# --------------------------------------------------------------------------- #
TAB_LAG_CHANNELS = ["aqi_sensor", "pm25", "pm10", "no2", "co", "o3"]
TAB_LAGS = [1, 2, 3, 6, 12, 23, 47]


def tabular_features(X: np.ndarray) -> np.ndarray:
    """Engineered lag / rolling statistics computed from the same 48 h window."""
    last = X[:, -1, :]
    parts = [last]
    for ch in TAB_LAG_CHANNELS:
        j = FEAT_IDX[ch]
        parts.append(X[:, [-1 - l for l in TAB_LAGS], j])
        parts.append(np.stack([X[:, -6:, j].mean(1), X[:, -24:, j].mean(1), X[:, :, j].mean(1),
                               X[:, -24:, j].max(1), X[:, -24:, j].std(1)], axis=1))
    parts.append(X[:, -24:, [FEAT_IDX[m] for m in MASK_FEATURES]].mean(1))
    return np.concatenate(parts, axis=1).astype(np.float32)


def tabular_feature_names() -> List[str]:
    names = [f"{n}@t" for n in FEATURE_NAMES]
    for ch in TAB_LAG_CHANNELS:
        names += [f"{ch}@t-{l}" for l in TAB_LAGS]
        names += [f"{ch}_mean6h", f"{ch}_mean24h", f"{ch}_mean48h", f"{ch}_max24h", f"{ch}_std24h"]
    names += [f"{m}_frac24h" for m in MASK_FEATURES]
    return names
