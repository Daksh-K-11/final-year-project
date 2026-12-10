"""
Bidirectional LSTM with additive temporal attention.

    x (B, 48, F) -> BiLSTM x2 -> H (B, 48, 2d)
    e_t = v^T tanh(W h_t),  a = softmax(e)  ,  c = sum_t a_t h_t
    [c ; h_T] -> MLP -> AQI(t+1 .. t+24)   (+ linear highway)

The attention weights a_t are returned for interpretability: they show which
hours of the 48-hour history the model relied on for a forecast.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalAttention(nn.Module):
    def __init__(self, dim: int, attn_dim: int = 64):
        super().__init__()
        self.proj = nn.Linear(dim, attn_dim)
        self.v = nn.Linear(attn_dim, 1, bias=False)

    def forward(self, h: torch.Tensor):
        scores = self.v(torch.tanh(self.proj(h))).squeeze(-1)   # (B, T)
        weights = F.softmax(scores, dim=1)
        context = torch.bmm(weights.unsqueeze(1), h).squeeze(1)  # (B, dim)
        return context, weights


class AirQualityBiLSTMAttention(nn.Module):
    def __init__(self, input_dim: int, horizon: int = 24, hidden_dim: int = 48,
                 num_layers: int = 2, dropout: float = 0.35):
        super().__init__()
        self.config = dict(input_dim=input_dim, horizon=horizon, hidden_dim=hidden_dim,
                           num_layers=num_layers, dropout=dropout)
        self.bilstm = nn.LSTM(input_dim, hidden_dim, num_layers=num_layers, batch_first=True,
                              bidirectional=True, dropout=dropout if num_layers > 1 else 0.0)
        self.attention = TemporalAttention(2 * hidden_dim)
        self.head = nn.Sequential(
            nn.LayerNorm(4 * hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(4 * hidden_dim, 128),
            nn.GELU(),
            nn.Linear(128, horizon),
        )
        self.highway = nn.Linear(input_dim, horizon)

    def forward(self, x: torch.Tensor, return_attention: bool = False):
        h, _ = self.bilstm(x)
        context, weights = self.attention(h)
        out = self.head(torch.cat([context, h[:, -1, :]], dim=-1)) + self.highway(x[:, -1, :])
        return (out, weights) if return_attention else out
