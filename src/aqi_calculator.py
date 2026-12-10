"""
CPCB National Air Quality Index (India) calculator.

Sub-index for pollutant p with concentration C inside breakpoint segment
[B_lo, B_hi] -> [I_lo, I_hi]:

    I_p = (I_hi - I_lo) / (B_hi - B_lo) * (C - B_lo) + I_lo

Overall AQI = max_p(I_p); the pollutant attaining the maximum is "dominant".

Breakpoints are applied to hourly concentrations (hourly AQI). Segments are
treated as contiguous (30 -> 30.1 gaps of the published table are closed) so
every concentration maps to a valid index. Both scalar and fully vectorised
(numpy) implementations are provided.
"""

from typing import Dict, Optional, Tuple

import numpy as np

# Concentration breakpoints -> index breakpoints (0, 50, 100, 200, 300, 400, 500)
# Units: µg/m³ for all pollutants except CO (mg/m³)
_INDEX_BP = np.array([0, 50, 100, 200, 300, 400, 500], dtype=float)
CPCB_BREAKPOINTS: Dict[str, np.ndarray] = {
    "pm25": np.array([0, 30, 60, 90, 120, 250, 500], dtype=float),
    "pm10": np.array([0, 50, 100, 250, 350, 430, 600], dtype=float),
    "no2": np.array([0, 40, 80, 180, 280, 400, 600], dtype=float),
    "so2": np.array([0, 40, 80, 380, 800, 1600, 2000], dtype=float),
    "co": np.array([0, 1.0, 2.0, 10.0, 17.0, 34.0, 50.0], dtype=float),
    "o3": np.array([0, 50, 100, 168, 208, 748, 1000], dtype=float),
}
POLLUTANT_ORDER = ["pm25", "pm10", "no2", "so2", "co", "o3"]
POLLUTANT_LABEL = {"pm25": "PM2.5", "pm10": "PM10", "no2": "NO2", "so2": "SO2", "co": "CO", "o3": "O3"}
_ALIASES = {"PM2.5": "pm25", "PM25": "pm25", "PM10": "pm10", "NO2": "no2",
            "SO2": "so2", "CO": "co", "O3": "o3"}

# (upper bound, name, colour, health advisory)  -- CPCB colour scheme
AQI_CATEGORIES = [
    (50, "Good", "#2E9E4F", "Minimal impact. Ideal for all outdoor activity."),
    (100, "Satisfactory", "#8BC34A", "Minor breathing discomfort to sensitive people."),
    (200, "Moderate", "#E6B800", "Breathing discomfort to people with lung disease, asthma or heart disease."),
    (300, "Poor", "#F08C00", "Breathing discomfort to most people on prolonged exposure."),
    (400, "Very Poor", "#E03131", "Respiratory illness on prolonged exposure. Limit outdoor activity."),
    (np.inf, "Severe", "#7B1E3A", "Affects healthy people; serious impact on those with existing disease."),
]
CATEGORY_NAMES = [c[1] for c in AQI_CATEGORIES]
_CAT_EDGES = np.array([c[0] for c in AQI_CATEGORIES[:-1]], dtype=float)


def _key(pollutant: str) -> Optional[str]:
    if pollutant in CPCB_BREAKPOINTS:
        return pollutant
    return _ALIASES.get(pollutant, _ALIASES.get(pollutant.upper()))


# --------------------------------------------------------------------------- #
# Vectorised API
# --------------------------------------------------------------------------- #
def sub_index(pollutant: str, conc) -> np.ndarray:
    """Vectorised CPCB sub-index. NaN / negative concentrations -> NaN."""
    key = _key(pollutant)
    if key is None:
        raise KeyError(f"Unknown pollutant '{pollutant}'")
    c = np.asarray(conc, dtype=float)
    out = np.interp(c, CPCB_BREAKPOINTS[key], _INDEX_BP)  # saturates at 500 above the table
    out = np.where(np.isnan(c) | (c < 0), np.nan, out)
    return out


def aqi_from_arrays(concs: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """
    Vectorised overall AQI.
    concs: dict pollutant -> array (same length). Returns (aqi, dominant_index)
    where dominant_index indexes POLLUTANT_ORDER (-1 if no valid pollutant).
    """
    keys = [k for k in POLLUTANT_ORDER if k in concs]
    subs = np.vstack([sub_index(k, concs[k]) for k in keys])  # (P, N)
    all_nan = np.all(np.isnan(subs), axis=0)
    filled = np.where(np.isnan(subs), -np.inf, subs)
    aqi = np.max(filled, axis=0)
    dom = np.argmax(filled, axis=0)
    aqi = np.where(all_nan, np.nan, aqi)
    dom_idx = np.array([POLLUTANT_ORDER.index(keys[d]) for d in dom])
    dom_idx = np.where(all_nan, -1, dom_idx)
    return aqi, dom_idx


def category_index(aqi) -> np.ndarray:
    """Maps AQI value(s) to an integer category 0 (Good) .. 5 (Severe)."""
    a = np.asarray(aqi, dtype=float)
    return np.searchsorted(_CAT_EDGES, a, side="left")


def category_names(aqi) -> np.ndarray:
    return np.array(CATEGORY_NAMES)[category_index(aqi)]


# --------------------------------------------------------------------------- #
# Scalar API (used by the web server and kept for backward compatibility)
# --------------------------------------------------------------------------- #
def calculate_sub_index(pollutant: str, concentration: Optional[float]) -> Optional[float]:
    if concentration is None:
        return None
    v = float(sub_index(pollutant, [concentration])[0])
    return None if np.isnan(v) else round(v, 2)


def categorize_aqi_value(aqi: float) -> Tuple[str, str, str]:
    """Returns (category, colour, advisory) for one AQI value."""
    _, name, colour, advice = AQI_CATEGORIES[int(category_index([aqi])[0])]
    return name, colour, advice


def calculate_overall_aqi(pollutants: Dict[str, float]):
    """
    Scalar convenience wrapper.
    Returns (aqi, dominant_pollutant, category, colour, advisory, sub_indices).
    """
    subs = {}
    for name, val in pollutants.items():
        key = _key(name)
        if key is None:
            continue
        si = calculate_sub_index(key, val)
        if si is not None:
            subs[POLLUTANT_LABEL[key]] = si
    if not subs:
        return 0.0, "Unknown", "#888888", "Insufficient data", {}
    aqi = max(subs.values())
    dominant = max(subs, key=subs.get)
    cat, colour, advice = categorize_aqi_value(aqi)
    return round(aqi, 2), dominant, cat, colour, advice, subs
