"""
Stacked LSTM for direct multi-horizon AQI forecasting.

    x (B, 48, F) -> LSTM x2 -> h_T -> MLP -> AQI(t+1 .. t+24)
                          + linear "highway" from the last time step (LSTNet-style)

The highway gives the network an explicit linear/persistence path so the
recurrent part only has to learn the non-linear correction.
"""

import torch
import torch.nn as nn


class AirQualityLSTM(nn.Module):
    def __init__(self, input_dim: int, horizon: int = 24, hidden_dim: int = 64,
                 num_layers: int = 2, dropout: float = 0.35):
        super().__init__()
        self.config = dict(input_dim=input_dim, horizon=horizon, hidden_dim=hidden_dim,
                           num_layers=num_layers, dropout=dropout)
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=num_layers, batch_first=True,
                            dropout=dropout if num_layers > 1 else 0.0)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 128),
            nn.GELU(),
            nn.Linear(128, horizon),
        )
        self.highway = nn.Linear(input_dim, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]) + self.highway(x[:, -1, :])
