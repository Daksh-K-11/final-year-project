"""
ForecastEngine - loads every trained artefact and produces 24-hour AQI forecasts
from preprocessed 48-hour windows. Shared by evaluation, the failure-mode suite
and the web server so all three use exactly the same inference code path.
"""

import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import joblib
import numpy as np
import torch

from src import config as C
from src.data_preprocessor import FEAT_IDX, AirQualityPipeline, tabular_features
from src.models import DL_CLASSES, HybridEnsemble, PersistenceForecaster
from src.training import predict_scaled

MAIN_MODELS = ["persistence", "seasonal_naive", "ridge", "lightgbm", "lstm", "bilstm_attn", "transformer", "ensemble"]
ABLATION_MODELS = ["lstm_standard", "lstm_no_winter"]


class ForecastEngine:
    def __init__(self, models_dir: Path = C.MODELS_DIR, load_ablations: bool = True):
        models_dir = Path(models_dir)
        torch.set_num_threads(4)
        with open(models_dir / "manifest.json", encoding="utf-8") as f:
            self.manifest = json.load(f)
        self.pipe = AirQualityPipeline.load(models_dir / "pipeline.joblib")
        self.dl: Dict[str, torch.nn.Module] = {}
        for name, spec in self.manifest["dl"].items():
            if name in ABLATION_MODELS and not load_ablations:
                continue
            model = DL_CLASSES[name](**spec["config"])
            model.load_state_dict(torch.load(models_dir / spec["file"], map_location="cpu"))
            model.eval()
            self.dl[name] = model
        self.persistence = PersistenceForecaster(False)
        self.persistence.a, self.persistence.b = self.manifest["persistence"]
        self.seasonal = PersistenceForecaster(True)
        self.seasonal.a, self.seasonal.b = self.manifest["seasonal_naive"]
        self.ridge = joblib.load(models_dir / "ridge.joblib")
        self.lgbm = joblib.load(models_dir / "lightgbm.joblib")
        self.ensemble = HybridEnsemble.from_dict(self.manifest["ensemble"])
        self.available = MAIN_MODELS + [m for m in ABLATION_MODELS if m in self.dl]

    # ------------------------------------------------------------------ #
    def sensor_aqi_window(self, X: np.ndarray) -> np.ndarray:
        j = FEAT_IDX["aqi_sensor"]
        return X[:, :, j] * self.pipe.sd[j] + self.pipe.mu[j]

    def predict(self, X: np.ndarray, which: Optional[Iterable[str]] = None) -> Dict[str, np.ndarray]:
        """X: (B, L, F) standardised windows -> {model: (B, H) AQI forecasts}."""
        which = list(which) if which is not None else list(self.available)
        need = set(which)
        if "ensemble" in need:
            need |= set(self.ensemble.members)
        H = self.pipe.horizon
        out: Dict[str, np.ndarray] = {}
        if need & {"persistence", "seasonal_naive"}:
            aw = self.sensor_aqi_window(X)
            if "persistence" in need:
                out["persistence"] = self.persistence.predict(aw, H)
            if "seasonal_naive" in need:
                out["seasonal_naive"] = self.seasonal.predict(aw, H)
        if need & {"ridge", "lightgbm"}:
            tab = tabular_features(X)
            if "ridge" in need:
                out["ridge"] = self.ridge.predict(tab)
            if "lightgbm" in need:
                out["lightgbm"] = self.lgbm.predict(tab)
        for name, model in self.dl.items():
            if name in need:
                out[name] = self.pipe.inverse_y(predict_scaled(model, X))
        if "ensemble" in need:
            out["ensemble"] = self.ensemble.blend(out)
        out = {k: np.clip(v, 0, 500).astype(np.float32) for k, v in out.items()}
        return {k: out[k] for k in which if k in out}

    def predict_chunked(self, X_fn, origins: np.ndarray, which=None, chunk: int = 4096) -> Dict[str, np.ndarray]:
        """X_fn(origins_chunk) -> X ; avoids materialising every window at once."""
        parts: Dict[str, List[np.ndarray]] = {}
        for i in range(0, len(origins), chunk):
            for k, v in self.predict(X_fn(origins[i:i + chunk]), which).items():
                parts.setdefault(k, []).append(v)
        return {k: np.concatenate(v) for k, v in parts.items()}

    def interval(self, p: np.ndarray):
        return self.ensemble.interval(p)

    def attention(self, X: np.ndarray) -> np.ndarray:
        m = self.dl["bilstm_attn"]
        with torch.no_grad():
            _, w = m(torch.from_numpy(np.ascontiguousarray(X)), return_attention=True)
        return w.numpy()
