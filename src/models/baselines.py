"""
Reference forecasters the deep models must beat.

* Persistence      - AQI(t+h) = last sensor AQI, linearly calibrated to reference
* Seasonal naive   - AQI(t+h) = sensor AQI 24 h before the target hour (calibrated)
* Ridge            - multi-output linear model on engineered lag features
* LightGBM         - one gradient-boosted tree model per horizon (strong tabular baseline)
"""

import warnings
from typing import List, Optional

import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    import lightgbm as lgb
except ImportError:  # pragma: no cover
    lgb = None


class PersistenceForecaster:
    """Naive forecasters on the sensor-derived AQI with a train-fitted linear calibration."""

    def __init__(self, seasonal: bool = False):
        self.seasonal = seasonal
        self.a, self.b = 1.0, 0.0

    def fit(self, aqi_sensor_now: np.ndarray, aqi_ref_now: np.ndarray) -> "PersistenceForecaster":
        ok = ~(np.isnan(aqi_sensor_now) | np.isnan(aqi_ref_now))
        self.a, self.b = np.polyfit(aqi_sensor_now[ok], aqi_ref_now[ok], 1)
        return self

    def predict(self, aqi_sensor_window: np.ndarray, horizon: int) -> np.ndarray:
        """aqi_sensor_window: (B, L) unscaled sensor AQI history."""
        L = aqi_sensor_window.shape[1]
        if self.seasonal:
            raw = aqi_sensor_window[:, L - 24: L - 24 + horizon]
        else:
            raw = np.repeat(aqi_sensor_window[:, -1:], horizon, axis=1)
        return self.a * raw + self.b


class RidgeForecaster:
    def __init__(self):
        self.model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 12)))

    def fit(self, X_tab: np.ndarray, Y: np.ndarray) -> "RidgeForecaster":
        self.model.fit(X_tab, Y)
        return self

    def predict(self, X_tab: np.ndarray) -> np.ndarray:
        return self.model.predict(X_tab)


class LightGBMForecaster:
    """Direct strategy: an independent boosted model for each lead time."""

    def __init__(self, n_estimators: int = 600, learning_rate: float = 0.05, num_leaves: int = 31, seed: int = 42):
        if lgb is None:
            raise ImportError("lightgbm is required")
        self.params = dict(n_estimators=n_estimators, learning_rate=learning_rate, num_leaves=num_leaves,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.8, min_child_samples=40,
                           reg_lambda=1.0, random_state=seed, verbose=-1, n_jobs=4)
        self.models: List = []
        self.best_iters: List[int] = []

    def fit(self, X_tab: np.ndarray, Y: np.ndarray, X_val: Optional[np.ndarray] = None,
            Y_val: Optional[np.ndarray] = None) -> "LightGBMForecaster":
        self.models, self.best_iters = [], []
        for h in range(Y.shape[1]):
            m = lgb.LGBMRegressor(**self.params)
            if X_val is not None:
                warnings.filterwarnings("ignore", category=Warning, module="lightgbm")
                m.fit(X_tab, Y[:, h], eval_set=[(X_val, Y_val[:, h])],
                      callbacks=[lgb.early_stopping(50, verbose=False)])
                self.best_iters.append(int(m.best_iteration_ or self.params["n_estimators"]))
            else:
                m.fit(X_tab, Y[:, h])
            self.models.append(m)
        return self

    def predict(self, X_tab: np.ndarray) -> np.ndarray:
        return np.stack([m.predict(X_tab) for m in self.models], axis=1)

    def feature_importance(self) -> np.ndarray:
        return np.mean([m.booster_.feature_importance("gain") for m in self.models], axis=0)
