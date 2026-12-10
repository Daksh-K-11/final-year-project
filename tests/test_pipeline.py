"""
Unit tests for the AQI calculator, preprocessing pipeline (including leakage
checks), models and ensemble.   Run:  python -m pytest -q
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src import config as C  # noqa: E402
from src.aqi_calculator import aqi_from_arrays, calculate_overall_aqi, category_index, sub_index  # noqa: E402
from src.data_preprocessor import (N_FEATURES, QC_SPIKE, QC_STUCK, AirQualityPipeline, impute,  # noqa: E402
                                   quality_control, tabular_feature_names, tabular_features)
from src.evaluation import metrics  # noqa: E402
from src.models import AirQualityBiLSTMAttention, AirQualityLSTM, AirQualityTransformer, HybridEnsemble  # noqa: E402


# ----------------------------------------------------------------------------- AQI
class TestAQI:
    def test_breakpoints(self):
        assert sub_index("pm25", [30])[0] == pytest.approx(50)
        assert sub_index("pm25", [60])[0] == pytest.approx(100)
        assert sub_index("pm10", [250])[0] == pytest.approx(200)
        assert sub_index("co", [2.0])[0] == pytest.approx(100)

    def test_no_gap_between_segments(self):
        # the published table has gaps (30 -> 30.1); old code returned 0 there
        v = sub_index("pm25", [30.05])[0]
        assert 50 < v < 51

    def test_saturates_and_handles_nan(self):
        assert sub_index("pm25", [900])[0] == 500
        assert np.isnan(sub_index("pm25", [np.nan])[0])

    def test_overall_is_max(self):
        aqi, dom = aqi_from_arrays({"pm25": np.array([30.0]), "pm10": np.array([250.0]), "no2": np.array([10.0])})
        assert aqi[0] == pytest.approx(200)
        assert dom[0] == 1  # PM10

    def test_scalar_wrapper(self):
        aqi, dom, cat, *_ = calculate_overall_aqi({"PM2.5": 75, "PM10": 80})
        assert dom == "PM2.5" and cat == "Moderate" and aqi == pytest.approx(150)

    def test_categories(self):
        assert list(category_index([0, 50, 50.5, 100, 150, 250, 350, 450])) == [0, 0, 1, 1, 2, 3, 4, 5]


# ----------------------------------------------------------------------- pipeline
def _toy_station(hours=24 * 60, seed=0, start="2024-01-01"):
    rng = np.random.default_rng(seed)
    ts = pd.date_range(start, periods=hours, freq="h")
    h = ts.hour.values
    df = pd.DataFrame({"timestamp": ts, "station_id": "ACAD"})
    df["pm25"] = 40 + 15 * np.sin(2 * np.pi * h / 24) + rng.normal(0, 2, hours)
    df["pm10"] = df["pm25"] * 1.8 + rng.normal(0, 3, hours)
    df["no2"] = 20 + rng.normal(0, 2, hours)
    df["so2"] = 7 + rng.normal(0, 0.5, hours)
    df["co"] = 0.6 + rng.normal(0, 0.05, hours)
    df["o3"] = 30 + rng.normal(0, 3, hours)
    df["temperature"] = 28 + 3 * np.sin(2 * np.pi * h / 24) + rng.normal(0, 0.3, hours)
    df["humidity"] = 70 + rng.normal(0, 3, hours)
    df["wind_speed"] = 3 + rng.normal(0, 0.3, hours).clip(-2, 2)
    df["rainfall"] = 0.0
    aqi, _ = aqi_from_arrays({p: df[p].values for p in C.POLLUTANTS})
    df["aqi"] = aqi
    df["is_holiday"] = 0
    df["festival"] = ""
    return df


class TestQC:
    def test_spike_detected_but_real_plume_kept(self):
        df = _toy_station().set_index("timestamp")
        df.iloc[100, df.columns.get_loc("pm25")] = 400.0          # isolated glitch
        df.iloc[200:206, df.columns.get_loc("pm25")] *= 4          # real plume: PM2.5 ...
        df.iloc[200:206, df.columns.get_loc("pm10")] *= 4          # ... and PM10 rise together
        _, flags = quality_control(df)
        assert flags["pm25"].iloc[100] == QC_SPIKE
        assert (flags["pm25"].iloc[200:206] != QC_SPIKE).all()

    def test_stuck_detected(self):
        df = _toy_station().set_index("timestamp")
        df.iloc[300:312, df.columns.get_loc("no2")] = 21.7
        _, flags = quality_control(df)
        assert (flags["no2"].iloc[300:312] == QC_STUCK).all()

    def test_range_check(self):
        df = _toy_station().set_index("timestamp")
        df.iloc[50, df.columns.get_loc("temperature")] = 80.0
        clean, flags = quality_control(df)
        assert np.isnan(clean["temperature"].iloc[50]) and flags["temperature"].iloc[50] == 2


class TestImputation:
    def test_decay_to_climatology_is_causal_and_complete(self):
        df = _toy_station().set_index("timestamp")
        clean, _ = quality_control(df)
        clean.iloc[400:430] = np.nan
        clim = clean.groupby([clean.index.month, clean.index.hour]).median()
        clim = clim.reindex(pd.MultiIndex.from_product([range(1, 13), range(24)])).groupby(level=1).transform(lambda s: s.fillna(s.median()))
        out = impute(clean, clim)
        assert not out.isna().any().any()
        # causality: changing data AFTER the gap must not change imputed values inside it
        clean2 = clean.copy()
        clean2.iloc[430:] += 100
        out2 = impute(clean2, clim)
        pd.testing.assert_frame_equal(out.iloc[:430], out2.iloc[:430])


class TestPipeline:
    @pytest.fixture(scope="class")
    def fitted(self):
        df = _toy_station(hours=24 * 400, start="2024-01-01")
        pipe = AirQualityPipeline(lookback=48, horizon=24).fit(df)
        return df, pipe, pipe.process(df)

    def test_shapes(self, fitted):
        df, pipe, data = fitted
        assert data.feats.shape == (len(df), N_FEATURES)
        o = pipe.origins(data, "train")
        X, Y = pipe.windows(data, o[:10])
        assert X.shape == (10, 48, N_FEATURES) and Y.shape == (10, 24)
        assert tabular_features(X).shape[1] == len(tabular_feature_names())

    def test_splits_disjoint_and_targets_in_split(self, fitted):
        _, pipe, data = fitted
        lab = pipe.split_of(data.times)
        for split in ("train", "val", "test"):
            o = pipe.origins(data, split)
            assert (lab[o] == split).all() and (lab[o + 24] == split).all()

    def test_scaler_uses_training_rows_only(self, fitted):
        df, pipe, _ = fitted
        df2 = df.copy()
        df2.loc[pd.to_datetime(df2.timestamp).dt.year == 2025, "pm25"] *= 10  # change only the test year
        pipe2 = AirQualityPipeline(48, 24).fit(df2)
        np.testing.assert_allclose(pipe.mu, pipe2.mu)
        np.testing.assert_allclose(pipe.sd, pipe2.sd)

    def test_features_are_causal(self, fitted):
        df, pipe, data = fitted
        t = 24 * 100
        df2 = df.copy()
        df2.loc[t + 1:, C.SENSOR_CHANNELS] *= 3  # perturb the future
        data2 = pipe.process(df2)
        # calendar look-ahead features are allowed (calendar is known); everything else must match
        from src.data_preprocessor import FEAT_IDX
        keep = [i for n, i in FEAT_IDX.items() if not n.endswith("next24")]
        np.testing.assert_allclose(data.feats[: t + 1, keep], data2.feats[: t + 1, keep], rtol=1e-5, atol=1e-5)


# --------------------------------------------------------------------------- models
@pytest.mark.parametrize("cls", [AirQualityLSTM, AirQualityBiLSTMAttention, AirQualityTransformer])
def test_model_output_shape(cls):
    m = cls(input_dim=N_FEATURES, horizon=24)
    out = m(torch.randn(4, 48, N_FEATURES))
    assert out.shape == (4, 24)


def test_attention_sums_to_one():
    m = AirQualityBiLSTMAttention(input_dim=N_FEATURES)
    _, w = m(torch.randn(3, 48, N_FEATURES), return_attention=True)
    assert torch.allclose(w.sum(1), torch.ones(3), atol=1e-5)


def test_ensemble_weights_convex_and_coverage():
    rng = np.random.default_rng(0)
    y = rng.uniform(30, 200, (2000, 24))
    preds = {"a": y + rng.normal(0, 5, y.shape), "b": y + rng.normal(0, 20, y.shape)}
    ens = HybridEnsemble(["a", "b"], alpha=0.1).fit(preds, y)
    assert np.allclose(ens.weights.sum(1), 1) and (ens.weights >= 0).all()
    assert (ens.weights[:, 0] > ens.weights[:, 1]).all()  # the better member gets more weight
    y2 = rng.uniform(30, 200, (2000, 24))
    p2 = ens.blend({"a": y2 + rng.normal(0, 5, y2.shape), "b": y2 + rng.normal(0, 20, y2.shape)})
    lo, hi = ens.interval(p2)
    cover = ((y2 >= lo) & (y2 <= hi)).mean()
    assert 0.85 < cover < 0.95


def test_metrics():
    m = metrics(np.array([100, 200, 300.0]), np.array([95, 190, 290.0]))
    assert m["MAE"] == pytest.approx(25 / 3)
    assert m["CatAcc"] == pytest.approx(100)
