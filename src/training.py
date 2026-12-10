"""
Deep-learning training loop with robustness augmentation.

Robust training simulates the IoT faults the model will meet in deployment, on
the fly, inside each mini-batch (in standardised feature space):
  * sensor noise  - Gaussian noise on the continuous sensor channels
  * outages       - a contiguous span of one channel (or the whole node) is
                    replaced by a decaying carry-forward and its missing-mask
                    feature is set to 1, exactly as the imputer would do
Optimisation: AdamW, one-cycle learning-rate schedule, Huber loss, gradient
clipping, early stopping on validation MAE with best-weight restore.
"""

import random
import time
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from src import config as C
from src.data_preprocessor import AirQualityPipeline, ProcessedData, CONT_FEATURES, FEAT_IDX

SENSOR_FEAT_IDX = [FEAT_IDX[c] for c in ["pm25", "pm10", "no2", "so2", "co", "o3", "temperature",
                                         "humidity", "wind_speed", "rainfall_log"]]
MASK_FEAT_IDX = [FEAT_IDX[f"mask_{c}"] for c in C.SENSOR_CHANNELS]
AQI_FEAT_IDX = [FEAT_IDX["aqi_sensor"], FEAT_IDX["aqi_sensor_ma24"]]
NOISE_FEAT_IDX = [FEAT_IDX[c] for c in CONT_FEATURES if c != "days_since_cal"]  # leading columns


def set_seed(seed: int = C.SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class FaultAugmenter:
    def __init__(self, cfg: dict = C.AUGMENT_CFG):
        self.cfg = cfg

    def __call__(self, X: torch.Tensor) -> torch.Tensor:
        X = X.clone()
        B, L, _ = X.shape
        cfg = self.cfg
        # 1. sensor noise
        sel = (torch.rand(B, 1, 1) < cfg["p_noise"]).float()
        sigma = torch.rand(B, 1, 1) * cfg["noise_max"] * sel
        n_cont = len(NOISE_FEAT_IDX)  # continuous features occupy the first columns
        X[:, :, :n_cont] += torch.randn(B, L, n_cont) * sigma
        # 2. simulated outages (decaying carry-forward + mask flag)
        sel = (torch.rand(B) < cfg["p_mask"]).nonzero(as_tuple=True)[0].tolist()
        for b in sel:
            length = random.randint(1, cfg["mask_max_len"])
            end = random.randint(L - 24, L - 1)  # outage ends somewhere in the last 24 h (often "now")
            start = max(1, end - length + 1)
            whole_node = random.random() < 0.5
            chans = list(range(len(SENSOR_FEAT_IDX))) if whole_node else [random.randrange(len(SENSOR_FEAT_IDX))]
            decay = torch.exp(-torch.arange(1, end - start + 2, dtype=torch.float32) / 6.0)
            for c in chans:
                f = SENSOR_FEAT_IDX[c]
                X[b, start:end + 1, f] = X[b, start - 1, f] * decay
                X[b, start:end + 1, MASK_FEAT_IDX[c]] = 1.0
            if whole_node:
                for f in AQI_FEAT_IDX:
                    X[b, start:end + 1, f] = X[b, start - 1, f] * decay
                X[b, start:end + 1, FEAT_IDX["aqi_sensor_diff1"]] = 0.0
        return X


def predict_scaled(model: nn.Module, X: np.ndarray, batch: int = 2048) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            out.append(model(torch.from_numpy(np.ascontiguousarray(X[i:i + batch]))).numpy())
    return np.concatenate(out) if out else np.zeros((0, 0), dtype=np.float32)


def train_dl(model: nn.Module, pipe: AirQualityPipeline, data: ProcessedData, train_origins: np.ndarray,
             val_origins: np.ndarray, augment: bool = True, cfg: dict = C.TRAIN_CFG,
             name: str = "model", seed: int = C.SEED, log=print) -> Tuple[nn.Module, Dict]:
    set_seed(seed)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    aug = FaultAugmenter() if augment else None
    Xv, Yv = pipe.windows(data, val_origins)
    Yv_aqi = pipe.inverse_y(Yv)
    Xv_t, Yv_t = torch.from_numpy(Xv), torch.from_numpy(Yv)

    bs = cfg["batch_size"]
    n_epoch = int(len(train_origins) * cfg.get("epoch_fraction", 1.0))
    steps_per_epoch = int(np.ceil(n_epoch / bs))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    total = cfg["max_epochs"] * steps_per_epoch
    warm = steps_per_epoch  # 1 epoch linear warm-up, then cosine decay to 10 % of the peak LR
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                              0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * (s - warm) / max(1, total - warm))))
    # Exponential moving average of the weights (Polyak averaging): smoother, better-generalising model
    ema_decay = cfg.get("ema_decay", 0.995)
    ema = {k: v.detach().clone() for k, v in model.state_dict().items()}
    crit = nn.HuberLoss(delta=cfg["huber_delta"])
    hist = {"train_loss": [], "val_loss": [], "val_mae": [], "epoch_time": []}
    best, best_state, best_epoch, bad = np.inf, None, 0, 0
    t_start = time.time()
    n_params = sum(p.numel() for p in model.parameters())
    log(f"[{name}] {n_params:,} parameters | {len(train_origins):,} train / {len(val_origins):,} val windows"
        f" | robust augmentation: {'on' if augment else 'off'}")

    rng = np.random.default_rng(seed)
    for epoch in range(cfg["max_epochs"]):
        t0 = time.time()
        model.train()
        perm = rng.permutation(train_origins)[:n_epoch]
        tot = 0.0
        for i in range(steps_per_epoch):
            o = perm[i * bs:(i + 1) * bs]
            X, Y = pipe.windows(data, o)
            X, Y = torch.from_numpy(X), torch.from_numpy(Y)
            if aug is not None:
                X = aug(X)
            opt.zero_grad(set_to_none=True)
            loss = crit(model(X), Y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            opt.step()
            sched.step()
            with torch.no_grad():
                for k, v in model.state_dict().items():
                    if v.dtype.is_floating_point:
                        ema[k].mul_(ema_decay).add_(v.detach(), alpha=1 - ema_decay)
                    else:
                        ema[k].copy_(v)
            tot += loss.item() * len(o)
        train_loss = tot / n_epoch

        live = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(ema)
        pv = predict_scaled(model, Xv)
        model.load_state_dict(live)
        val_loss = float(crit(torch.from_numpy(pv), Yv_t).item())
        val_mae = float(np.nanmean(np.abs(pipe.inverse_y(pv) - Yv_aqi)))
        hist["train_loss"].append(train_loss)
        hist["val_loss"].append(val_loss)
        hist["val_mae"].append(val_mae)
        hist["epoch_time"].append(time.time() - t0)
        improved = val_mae < best - 1e-3
        if improved:
            best, best_epoch, bad = val_mae, epoch, 0
            best_state = {k: v.clone() for k, v in ema.items()}
        else:
            bad += 1
        log(f"[{name}] epoch {epoch + 1:02d}  train {train_loss:.4f}  val {val_loss:.4f}  "
            f"val MAE {val_mae:6.2f}  ({time.time() - t0:4.1f}s){'  *' if improved else ''}")
        if bad >= cfg["patience"]:
            log(f"[{name}] early stopping at epoch {epoch + 1}")
            break
    model.load_state_dict(best_state)
    hist.update(best_epoch=best_epoch + 1, best_val_mae=best, train_time_s=time.time() - t_start,
                n_params=n_params)
    return model, hist
