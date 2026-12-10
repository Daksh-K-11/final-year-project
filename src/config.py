"""
Central configuration for the AeroSense DL air-quality forecasting project.

Every path, constant and hyper-parameter used by the pipeline lives here so the
experiment is fully reproducible from a single place.
"""

from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
MODELS_DIR = ROOT_DIR / "saved_models"
WEB_DIR = ROOT_DIR / "web"

RAW_DATA_PATH = DATA_DIR / "campus_air_quality_raw.csv"
FAULT_LOG_PATH = DATA_DIR / "sensor_fault_log.csv"
STATION_META_PATH = DATA_DIR / "station_metadata.json"

# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
SEED = 42

# --------------------------------------------------------------------------- #
# Campus monitoring network
#   x / y are coordinates (0-100) on the schematic campus map in the dashboard.
# --------------------------------------------------------------------------- #
STATIONS = [
    {
        "id": "ACAD",
        "name": "Academic Block",
        "role": "Reference super-site",
        "description": "Central academic quadrangle. Mixed pedestrian activity and light vehicle traffic.",
        "x": 50, "y": 46,
    },
    {
        "id": "GATE",
        "name": "Main Gate & Bus Bay",
        "role": "Traffic hotspot",
        "description": "Entry gate where the college bus fleet arrives (07:30-08:45) and departs (16:15-17:30). Diesel exhaust and road dust.",
        "x": 16, "y": 84,
    },
    {
        "id": "HOSTEL",
        "name": "Hostel & Mess Block",
        "role": "Residential node",
        "description": "Student residences and kitchens. Cooking emissions at meal times and a diesel generator during power cuts.",
        "x": 82, "y": 20,
    },
    {
        "id": "WORKSHOP",
        "name": "Workshop & Construction Zone",
        "role": "Coarse-dust node",
        "description": "Mechanical workshops and an active construction site. Strong coarse-particle (PM10) emissions on working days.",
        "x": 83, "y": 74,
    },
    {
        "id": "SPORTS",
        "name": "Sports Complex & Green Belt",
        "role": "Urban-background node",
        "description": "Playing fields and tree cover. Lowest local emissions; highest ozone (little NO titration).",
        "x": 20, "y": 22,
    },
]
STATION_IDS = [s["id"] for s in STATIONS]

# --------------------------------------------------------------------------- #
# Sensor channels
# --------------------------------------------------------------------------- #
POLLUTANTS = ["pm25", "pm10", "no2", "so2", "co", "o3"]
MET_CHANNELS = ["temperature", "humidity", "wind_speed", "rainfall"]
SENSOR_CHANNELS = POLLUTANTS + MET_CHANNELS

CHANNEL_UNITS = {
    "pm25": "µg/m³", "pm10": "µg/m³", "no2": "µg/m³", "so2": "µg/m³",
    "co": "mg/m³", "o3": "µg/m³", "temperature": "°C", "humidity": "%",
    "wind_speed": "m/s", "rainfall": "mm/h",
}
CHANNEL_LABELS = {
    "pm25": "PM2.5", "pm10": "PM10", "no2": "NO₂", "so2": "SO₂", "co": "CO",
    "o3": "O₃", "temperature": "Temperature", "humidity": "Humidity",
    "wind_speed": "Wind speed", "rainfall": "Rainfall",
}

# Physically plausible measurement range per channel (values outside -> invalid)
PHYSICAL_RANGES = {
    "pm25": (0.0, 999.0), "pm10": (0.0, 1500.0), "no2": (0.0, 1000.0),
    "so2": (0.0, 1500.0), "co": (0.0, 50.0), "o3": (0.0, 800.0),
    "temperature": (5.0, 50.0), "humidity": (5.0, 100.0),
    "wind_speed": (0.0, 40.0), "rainfall": (0.0, 150.0),
}

# --------------------------------------------------------------------------- #
# Experimental design
# --------------------------------------------------------------------------- #
DATA_START = "2024-01-01 00:00:00"
DATA_END = "2025-12-31 23:00:00"
TRAIN_YEAR = 2024          # models are fitted on this year ...
TEST_YEAR = 2025           # ... and evaluated on the complete unseen next year
VAL_DAYS_OF_MONTH = (22, 28)  # inclusive day range of each 2024 month held out for validation

LOOKBACK = 48              # hours of history fed to the models
HORIZON = 24               # forecast 1..24 hours ahead (direct multi-horizon)
REPORT_HORIZONS = [1, 3, 6, 12, 24]

SEASONS = {  # Chennai / Tamil Nadu climatological seasons
    "Winter (Jan-Feb)": [1, 2],
    "Summer (Mar-May)": [3, 4, 5],
    "SW Monsoon (Jun-Sep)": [6, 7, 8, 9],
    "NE Monsoon (Oct-Dec)": [10, 11, 12],
}

# --------------------------------------------------------------------------- #
# Deep-learning hyper-parameters
# --------------------------------------------------------------------------- #
TRAIN_CFG = {
    "batch_size": 256,
    "max_epochs": 20,
    "patience": 5,
    "epoch_fraction": 0.5,  # each epoch trains on a random half of the (highly overlapping) windows
    "lr": 1e-3,
    "weight_decay": 1e-2,
    "ema_decay": 0.995,
    "huber_delta": 1.0,
    "grad_clip": 1.0,
}
AUGMENT_CFG = {            # "robust training" augmentation applied on the fly
    "p_noise": 0.5,        # probability a sample receives Gaussian sensor noise
    "noise_max": 0.30,     # max noise std (standardised units)
    "p_mask": 0.4,         # probability a sample receives a simulated outage
    "mask_max_len": 12,    # longest simulated outage (hours)
}
CONFORMAL_ALPHA = 0.10     # 90 % prediction intervals

MODEL_DISPLAY = {
    "persistence": "Persistence (naive)",
    "seasonal_naive": "Seasonal naive (24 h)",
    "ridge": "Ridge regression",
    "lightgbm": "LightGBM",
    "lstm": "LSTM",
    "bilstm_attn": "BiLSTM + Attention",
    "transformer": "Transformer",
    "ensemble": "Hybrid Ensemble",
    "lstm_standard": "LSTM (no robust training)",
    "lstm_no_winter": "LSTM (trained without winter)",
}
DL_MODELS = ["lstm", "bilstm_attn", "transformer"]
ENSEMBLE_MEMBERS = ["lstm", "bilstm_attn", "transformer", "lightgbm"]
