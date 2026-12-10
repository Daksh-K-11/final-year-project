"""
Time-series Transformer encoder for multi-horizon AQI forecasting.

    x (B, 48, F) -> Linear(F, d) + learned positional embedding
                 -> 3 x pre-norm TransformerEncoderLayer (4 heads, GELU)
                 -> [last token ; attention-weighted pool] -> MLP -> AQI(t+1 .. t+24)
                 + linear highway from the last time step
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class AirQualityTransformer(nn.Module):
    def __init__(self, input_dim: int, horizon: int = 24, seq_len: int = 48, d_model: int = 64,
                 nhead: int = 4, num_layers: int = 3, dim_feedforward: int = 128, dropout: float = 0.35):
        super().__init__()
        self.config = dict(input_dim=input_dim, horizon=horizon, seq_len=seq_len, d_model=d_model,
                           nhead=nhead, num_layers=num_layers, dim_feedforward=dim_feedforward, dropout=dropout)
        self.embed = nn.Linear(input_dim, d_model)
        self.pos = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        # encoder-internal dropout disabled (regularised by weight decay, noise augmentation
        # and the dropout head) - it is ~10x slower than the rest of the layer on CPU
        layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward, 0.0,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.pool_score = nn.Linear(d_model, 1)
        self.head = nn.Sequential(
            nn.Linear(2 * d_model, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, horizon),
        )
        self.highway = nn.Linear(input_dim, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        T = x.size(1)
        z = self.embed(x) + self.pos[:, -T:, :]
        z = self.norm(self.encoder(z))
        w = F.softmax(self.pool_score(z).squeeze(-1), dim=1)
        pooled = torch.bmm(w.unsqueeze(1), z).squeeze(1)
        return self.head(torch.cat([z[:, -1, :], pooled], dim=-1)) + self.highway(x[:, -1, :])
