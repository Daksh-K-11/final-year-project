"""
Hybrid ensemble with calibrated uncertainty.

1. Per-horizon convex blending: for every lead time h, non-negative weights
   (summing to 1) over the member forecasts are fitted on the validation split
   by minimising squared error.
2. Split-conformal prediction intervals: normalised residual scores
   s = |y - y_hat| / (y_hat + kappa) on the validation split give a quantile
   q_h such that  [y_hat - q_h (y_hat + kappa), y_hat + q_h (y_hat + kappa)]
   covers the truth with probability >= 1 - alpha (distribution-free guarantee
   when validation and test are exchangeable; the test year checks this).
"""

from typing import Dict, List

import numpy as np
from scipy.optimize import minimize


class HybridEnsemble:
    def __init__(self, members: List[str], alpha: float = 0.10, kappa: float = 30.0):
        self.members = members
        self.alpha = alpha
        self.kappa = kappa
        self.weights: np.ndarray = np.full((0, len(members)), 1.0 / len(members))  # (H, M)
        self.q: np.ndarray = np.zeros(0)  # (H,)

    @staticmethod
    def _convex_weights(P: np.ndarray, y: np.ndarray) -> np.ndarray:
        M = P.shape[1]
        loss = lambda w: np.mean((P @ w - y) ** 2)
        grad = lambda w: 2 * P.T @ (P @ w - y) / len(y)
        res = minimize(loss, np.full(M, 1.0 / M), jac=grad, method="SLSQP", bounds=[(0, 1)] * M,
                       constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones(M)}])
        w = np.clip(res.x, 0, None)
        return w / w.sum()

    def fit(self, member_preds: Dict[str, np.ndarray], y: np.ndarray) -> "HybridEnsemble":
        """member_preds[m]: (N, H) validation forecasts in AQI units; y: (N, H) truth."""
        H = y.shape[1]
        self.weights = np.stack([
            self._convex_weights(np.stack([member_preds[m][:, h] for m in self.members], axis=1), y[:, h])
            for h in range(H)
        ])
        p = self.blend(member_preds)
        scores = np.abs(y - p) / (np.clip(p, 0, None) + self.kappa)
        n = len(y)
        level = min(1.0, np.ceil((n + 1) * (1 - self.alpha)) / n)
        self.q = np.quantile(scores, level, axis=0)
        return self

    def blend(self, member_preds: Dict[str, np.ndarray]) -> np.ndarray:
        P = np.stack([member_preds[m] for m in self.members], axis=2)  # (N, H, M)
        return np.einsum("nhm,hm->nh", P, self.weights)

    def interval(self, p: np.ndarray):
        half = self.q[None, :] * (np.clip(p, 0, None) + self.kappa)
        return np.clip(p - half, 0, None), p + half

    def to_dict(self) -> dict:
        return {"members": self.members, "alpha": self.alpha, "kappa": self.kappa,
                "weights": self.weights.round(5).tolist(), "q": self.q.round(5).tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "HybridEnsemble":
        e = cls(d["members"], d["alpha"], d["kappa"])
        e.weights, e.q = np.array(d["weights"]), np.array(d["q"])
        return e
