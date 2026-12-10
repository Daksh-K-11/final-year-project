"""Forecasting models: deep sequence networks, baselines and the hybrid ensemble."""

from src.models.lstm_model import AirQualityLSTM
from src.models.bilstm_model import AirQualityBiLSTMAttention
from src.models.transformer_model import AirQualityTransformer
from src.models.baselines import PersistenceForecaster, RidgeForecaster, LightGBMForecaster
from src.models.ensemble import HybridEnsemble

DL_CLASSES = {
    "lstm": AirQualityLSTM,
    "lstm_standard": AirQualityLSTM,
    "lstm_no_winter": AirQualityLSTM,
    "bilstm_attn": AirQualityBiLSTMAttention,
    "transformer": AirQualityTransformer,
}
