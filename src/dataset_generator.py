"""
Campus IoT Air-Quality Sensor Network - physics-informed data generator
=======================================================================

Builds a two-year (2024-2025), hourly, five-station dataset for a university
campus in the Chennai metropolitan region. The generator has two layers:

1. TRUE ATMOSPHERE (reference-grade concentrations)
   * Chennai climatology: monthly normals of temperature, humidity, rainfall
     and wind; diurnal cycles; multi-day synoptic weather (AR processes);
     a sea-breeze wind cycle; NE-monsoon rain with a Markov wet/dry process
     and one cyclone per year.
   * Dispersion: boundary-layer mixing (sun, temperature, wind) controls how
     strongly local emissions accumulate; rain washes particles out.
   * Regional background PM transported over the city (seasonal + synoptic).
   * Station-specific local sources: college-bus peaks at the gate, kitchens
     and a diesel generator at the hostel, construction dust at the workshop,
     etc., modulated by the academic calendar (semesters, vacations, weekends).
   * Episodic events: Bhogi bonfires, Diwali fireworks, New-Year fireworks,
     cyclones, and an UNSEEN regional haze episode that only occurs in 2025
     (used to probe distribution-shift failure modes).
   * Photochemical ozone with NO titration.
   The reference AQI label is computed from these true concentrations
   (CPCB breakpoints, hourly).

2. LOW-COST IoT SENSOR LAYER (what the models actually see)
   * Optical PM sensors: proportional noise, hygroscopic over-reading at high
     relative humidity, slowly drifting gain reset at each calibration visit.
   * Electrochemical gas sensors: noise floor, baseline drift, NO2/O3
     cross-sensitivity.
   * Faults: random spikes, stuck (flat-lined) channels, channel failures,
     single-packet loss and multi-hour node outages.
   Every injected fault is written to a ground-truth fault log so the quality
   control (QC) stage can be scored objectively.

Outputs
-------
data/campus_air_quality_raw.csv   long-format hourly table (all stations)
data/sensor_fault_log.csv         ground-truth list of injected faults
data/station_metadata.json        station descriptions and sensor-kit specs
"""

from __future__ import annotations

import json
import os
import sys
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.signal import lfilter, lfilter_zi

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src import config as C  # noqa: E402
from src.aqi_calculator import CATEGORY_NAMES, POLLUTANT_LABEL, POLLUTANT_ORDER, aqi_from_arrays, category_index  # noqa: E402

# --------------------------------------------------------------------------- #
# Chennai monthly climatology (approximate long-term normals)
# --------------------------------------------------------------------------- #
T_MEAN = [24.8, 26.2, 28.4, 30.8, 33.0, 32.6, 31.2, 30.6, 30.0, 28.6, 26.6, 25.2]
T_AMP = [4.0, 4.5, 4.5, 4.0, 4.5, 4.5, 4.0, 4.0, 3.8, 3.2, 2.8, 3.2]
RH_MEAN = [72, 70, 70, 71, 64, 58, 62, 66, 70, 78, 82, 78]
RAIN_MM = [25, 5, 5, 15, 50, 55, 95, 125, 120, 280, 350, 140]
WIND_MEAN = [2.4, 2.4, 2.8, 3.3, 3.6, 3.8, 3.6, 3.3, 3.0, 2.5, 2.8, 2.7]
PM25_BG = [50, 44, 37, 31, 27, 23, 21, 22, 25, 33, 42, 52]

FESTIVALS = {  # date -> name   (calendar knowledge, available in advance)
    "2024-01-14": "Bhogi", "2025-01-13": "Bhogi",
    "2024-10-31": "Diwali", "2025-10-20": "Diwali",
    "2024-12-31": "New Year's Eve", "2025-12-31": "New Year's Eve",
}
HOLIDAYS = [  # campus closed / vacation periods (start, end inclusive)
    ("2024-01-01", "2024-01-02"), ("2024-01-13", "2024-01-17"),
    ("2024-05-11", "2024-07-14"), ("2024-10-30", "2024-11-01"),
    ("2024-12-16", "2024-12-31"),
    ("2025-01-01", "2025-01-02"), ("2025-01-12", "2025-01-16"),
    ("2025-05-10", "2025-07-13"), ("2025-10-19", "2025-10-21"),
    ("2025-12-15", "2025-12-31"),
]
CYCLONES = [("2024-11-29 06:00", "2024-12-01 18:00"), ("2025-11-26 12:00", "2025-11-28 20:00")]
HAZE_EPISODE = ("2025-01-21 00:00", "2025-01-28 23:00")  # present only in the test year
CONSTRUCTION = [("2024-03-01", "2024-09-30"), ("2025-06-01", "2025-12-12")]

# Low-cost sensor kit characteristics per station
SENSOR_KITS = {
    "ACAD": dict(pm_noise=0.05, hum_coef=0.035, gain_drift=0.020, gas_noise=0.8, spike_rate=0.002,
                 packet_loss=0.010, outages=4, stuck=3, cal_days=90),
    "GATE": dict(pm_noise=0.08, hum_coef=0.050, gain_drift=0.035, gas_noise=1.2, spike_rate=0.005,
                 packet_loss=0.020, outages=7, stuck=4, cal_days=100),
    "HOSTEL": dict(pm_noise=0.07, hum_coef=0.045, gain_drift=0.030, gas_noise=1.0, spike_rate=0.004,
                   packet_loss=0.035, outages=9, stuck=4, cal_days=110),
    "WORKSHOP": dict(pm_noise=0.09, hum_coef=0.060, gain_drift=0.045, gas_noise=1.1, spike_rate=0.006,
                     packet_loss=0.025, outages=8, stuck=6, cal_days=120),
    "SPORTS": dict(pm_noise=0.06, hum_coef=0.040, gain_drift=0.025, gas_noise=0.9, spike_rate=0.003,
                   packet_loss=0.015, outages=5, stuck=3, cal_days=95),
}


# --------------------------------------------------------------------------- #
# Small signal-processing helpers
# --------------------------------------------------------------------------- #
def ar1(n: int, tau: float, sd: float, rng: np.random.Generator) -> np.ndarray:
    """Stationary AR(1) process with e-folding time tau (hours) and std sd."""
    a = np.exp(-1.0 / tau)
    e = rng.normal(0.0, sd * np.sqrt(1 - a * a), n)
    x0 = rng.normal(0.0, sd)
    y, _ = lfilter([1.0], [1.0, -a], e, zi=[a * x0])
    return y


def smooth(x: np.ndarray, a: float) -> np.ndarray:
    """Exponential smoothing y_t = a*y_{t-1} + (1-a)*x_t (atmospheric memory)."""
    b, den = [1.0 - a], [1.0, -a]
    y, _ = lfilter(b, den, x, zi=lfilter_zi(b, den) * x[0])
    return y


def gauss(h: np.ndarray, mu: float, sigma: float) -> np.ndarray:
    return np.exp(-0.5 * ((h - mu) / sigma) ** 2)


def monthly_to_hourly(values: List[float], doy: np.ndarray) -> np.ndarray:
    """Smooth periodic interpolation of 12 monthly normals onto day-of-year."""
    mid = np.array([15, 46, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349], dtype=float)
    return np.interp(doy, mid, np.asarray(values, dtype=float), period=365.0)


def in_ranges(ts: pd.DatetimeIndex, ranges) -> np.ndarray:
    mask = np.zeros(len(ts), dtype=bool)
    for start, end in ranges:
        end_ts = pd.Timestamp(end)
        if len(end) <= 10:  # date only -> include the whole day
            end_ts = end_ts + pd.Timedelta(hours=23)
        mask |= (ts >= pd.Timestamp(start)) & (ts <= end_ts)
    return mask


# --------------------------------------------------------------------------- #
# Calendar
# --------------------------------------------------------------------------- #
def campus_calendar(ts: pd.DatetimeIndex) -> pd.DataFrame:
    """Academic calendar features that are known in advance."""
    holiday = in_ranges(ts, HOLIDAYS)
    dates = ts.strftime("%Y-%m-%d")
    festival = np.array([FESTIVALS.get(d, "") for d in dates])
    # Diwali / Bhogi effects begin the evening before
    eve = np.array([FESTIVALS.get((t + pd.Timedelta(days=1)).strftime("%Y-%m-%d"), "") for t in ts])
    dow = ts.dayofweek.values
    return pd.DataFrame({
        "is_holiday": holiday.astype(int),
        "festival": festival,
        "festival_eve": eve,
        "is_weekend": (dow >= 5).astype(int),
        "dow": dow,
    }, index=ts)


# --------------------------------------------------------------------------- #
# True atmosphere
# --------------------------------------------------------------------------- #
def regional_meteorology(ts: pd.DatetimeIndex, rng: np.random.Generator) -> pd.DataFrame:
    n = len(ts)
    h = ts.hour.values.astype(float)
    doy = ts.dayofyear.values.astype(float)
    month = ts.month.values

    # Rainfall: Markov wet/dry chain calibrated to monthly totals
    hours_in_month = np.array([744, 696, 744, 720, 744, 720, 744, 744, 720, 744, 720, 744])
    mean_int = np.array([2.0, 2.0, 2.0, 2.5, 3.0, 3.0, 3.0, 3.0, 3.0, 4.0, 4.5, 3.5])
    p_wet = np.array(RAIN_MM) / (hours_in_month * mean_int)
    p_stop = 0.20
    p_start = p_wet * p_stop / (1 - p_wet)
    wet = np.zeros(n, dtype=bool)
    u = rng.random(n)
    for t in range(1, n):
        m = month[t] - 1
        wet[t] = (u[t] > p_stop) if wet[t - 1] else (u[t] < p_start[m])
    rain = np.where(wet, rng.gamma(0.8, mean_int[month - 1] / 0.8), 0.0)

    cyclone = in_ranges(ts, CYCLONES)
    rain = np.where(cyclone, rain + rng.gamma(2.0, 5.0, n), rain)
    rain_smooth = smooth(rain, 0.80)

    # Temperature
    t_mean = monthly_to_hourly(T_MEAN, doy)
    t_amp = monthly_to_hourly(T_AMP, doy)
    temp = (t_mean + t_amp * np.sin(2 * np.pi * (h - 9) / 24) + ar1(n, 72, 1.0, rng)
            - 1.8 * np.clip(rain_smooth, 0, 3) + rng.normal(0, 0.3, n))

    # Relative humidity (anti-correlated with the diurnal temperature anomaly)
    rh = (monthly_to_hourly(RH_MEAN, doy) - 2.6 * (temp - t_mean) + 10 * np.clip(rain_smooth, 0, 2)
          + ar1(n, 48, 4.5, rng) + rng.normal(0, 1.0, n))
    rh = np.clip(rh, 25, 99)

    # Wind: afternoon sea breeze, calm nights, synoptic variability, cyclones
    breeze = 0.65 + 0.75 * gauss(h, 15.0, 3.2)
    wind = monthly_to_hourly(WIND_MEAN, doy) * breeze * np.exp(ar1(n, 24, 0.30, rng))
    wind = np.where(cyclone, wind + rng.uniform(7, 13, n), wind)
    wind = np.clip(wind + rng.normal(0, 0.15, n), 0.2, 25.0)

    # Solar elevation proxy & boundary-layer mixing -> dispersion factor D
    solar = np.clip(np.sin(np.pi * (h - 6) / 12), 0, 1) * np.exp(-0.25 * np.clip(rain_smooth, 0, 4))
    mixing = (0.30 + 1.25 * solar) * (0.75 + 0.25 * (temp - 22) / 10) * (0.55 + wind / 4.0)
    dispersion = np.clip(1.0 / mixing, 0.25, 5.0)
    dispersion = dispersion / np.median(dispersion)

    haze = in_ranges(ts, [HAZE_EPISODE])
    # haze episode: stagnant air (ramp in/out over ~1.5 days)
    haze_strength = smooth(haze.astype(float), 0.97)
    dispersion = dispersion * (1 + 0.6 * haze_strength)

    washout_fine = np.exp(-0.18 * rain_smooth)
    washout_coarse = np.exp(-0.30 * rain_smooth)

    bg_pm25 = (monthly_to_hourly(PM25_BG, doy) * np.exp(ar1(n, 60, 0.30, rng))
               * dispersion ** 0.45 * washout_fine * (1 + 1.7 * haze_strength))

    return pd.DataFrame({
        "temperature": temp, "humidity": rh, "wind_speed": wind, "rainfall": rain,
        "solar": solar, "dispersion": dispersion, "washout_fine": washout_fine,
        "washout_coarse": washout_coarse, "bg_pm25": bg_pm25, "haze": haze_strength,
        "cyclone": cyclone.astype(float),
    }, index=ts)


def activity_profiles(ts: pd.DatetimeIndex, cal: pd.DataFrame) -> Dict[str, np.ndarray]:
    h = ts.hour.values + ts.minute.values / 60.0
    dow = cal["dow"].values
    holiday = cal["is_holiday"].values.astype(bool)
    session = (~holiday).astype(float)
    day_factor = np.where(dow == 6, 0.30, np.where(dow == 5, 0.60, 1.0))
    workday = session * day_factor

    general = (0.15 + 0.85 * (gauss(h, 10.5, 2.8) + 0.7 * gauss(h, 15.5, 2.5)).clip(0, 1)) * (0.35 + 0.65 * workday)
    bus = workday * (gauss(h, 8.1, 0.55) + gauss(h, 16.9, 0.6))
    occupancy = np.where(holiday, 0.35, 1.0)
    cooking = occupancy * (gauss(h, 7.0, 0.9) + gauss(h, 12.6, 0.9) + 0.85 * gauss(h, 20.0, 1.1))
    construction_period = in_ranges(ts, CONSTRUCTION).astype(float)
    works = session * (dow < 6) * ((h >= 9) & (h <= 17)).astype(float) * (0.25 + 0.75 * construction_period)
    morning_sport = session * gauss(h, 6.4, 0.8)
    return dict(general=general, bus=bus, cooking=cooking, works=works, sport=morning_sport)


def festival_profiles(ts: pd.DatetimeIndex, cal: pd.DataFrame) -> Dict[str, np.ndarray]:
    h = ts.hour.values.astype(float)
    fest, eve = cal["festival"].values, cal["festival_eve"].values
    bhogi = (fest == "Bhogi") * gauss(h, 5.5, 2.0)
    # Diwali: modest the evening before, intense on the night itself (spills past midnight)
    diwali = (eve == "Diwali") * 0.45 * gauss(h, 21.0, 2.0) + (fest == "Diwali") * gauss(h, 21.5, 2.3)
    prev_day_diwali = np.array([FESTIVALS.get((t - pd.Timedelta(days=1)).strftime("%Y-%m-%d"), "") == "Diwali" for t in ts])
    diwali = diwali + prev_day_diwali * gauss(h, -1.0, 2.0) * 0.7
    nye = (fest == "New Year's Eve") * gauss(h, 23.8, 0.8)
    return dict(bhogi=bhogi, diwali=diwali, nye=nye)


def true_concentrations(station: str, met: pd.DataFrame, act: Dict[str, np.ndarray],
                        fest: Dict[str, np.ndarray], rng: np.random.Generator) -> Tuple[pd.DataFrame, np.ndarray]:
    n = len(met)
    D = met["dispersion"].values
    wf, wc = met["washout_fine"].values, met["washout_coarse"].values
    wind, temp, solar = met["wind_speed"].values, met["temperature"].values, met["solar"].values
    g, bus, cook, works, sport = act["general"], act["bus"], act["cooking"], act["works"], act["sport"]
    dg = np.zeros(n)  # diesel generator running (hostel)

    loc = {p: np.zeros(n) for p in ["pm25", "pm10", "no2", "co", "so2"]}
    o3_factor = 1.0
    if station == "ACAD":
        loc["pm25"] += 7 * g + 4 * bus; loc["pm10"] += 16 * g + 8 * bus
        loc["no2"] += 9 * g + 9 * bus; loc["co"] += 0.25 * g + 0.25 * bus
    elif station == "GATE":
        loc["pm25"] += 11 * g + 30 * bus; loc["pm10"] += 26 * g + 62 * bus
        loc["no2"] += 22 * g + 62 * bus; loc["co"] += 0.55 * g + 1.6 * bus; loc["so2"] += 4 * bus
        o3_factor = 0.85
    elif station == "HOSTEL":
        loc["pm25"] += 4 * g + 21 * cook; loc["pm10"] += 9 * g + 25 * cook
        loc["no2"] += 5 * g + 8 * cook; loc["co"] += 0.15 * g + 0.75 * cook
        # Diesel generator during power cuts (~4 per month, 1-3 h)
        starts = np.flatnonzero(rng.random(n) < 4 / 720)
        for s in starts:
            dg[s:s + rng.integers(1, 4)] = 1.0
        loc["so2"] += 26 * dg; loc["no2"] += 34 * dg; loc["pm25"] += 14 * dg; loc["co"] += 0.6 * dg
    elif station == "WORKSHOP":
        dust = works * (0.7 + 0.12 * np.clip(wind, 0, 6))
        loc["pm25"] += 5 * g + 17 * dust; loc["pm10"] += 12 * g + 95 * dust
        loc["no2"] += 4 * g + 10 * works; loc["co"] += 0.12 * g + 0.2 * works
    elif station == "SPORTS":
        loc["pm25"] += 2.5 * g; loc["pm10"] += 6 * g + 16 * sport
        loc["no2"] += 3 * g; loc["co"] += 0.08 * g
        o3_factor = 1.18

    bh, dw, ny = fest["bhogi"], fest["diwali"], fest["nye"]
    pm25 = (met["bg_pm25"].values + loc["pm25"] * D * wf + 230 * bh * wf + 175 * dw * wf + 45 * ny)
    pm10_ratio = {"ACAD": 1.75, "GATE": 1.9, "HOSTEL": 1.6, "WORKSHOP": 2.1, "SPORTS": 1.7}[station]
    resusp = np.clip(wind - 4.5, 0, None) * 6.0 * (met["rainfall"].values < 0.1)
    pm10 = (met["bg_pm25"].values * pm10_ratio * (wc / np.maximum(wf, 1e-3)) ** 0.5
            + loc["pm10"] * D * wc + resusp + 270 * bh * wc + 220 * dw * wc + 55 * ny)
    no2 = 13 * D ** 0.7 + loc["no2"] * D + 14 * bh + 26 * dw + 6 * ny
    co = 0.42 * D ** 0.6 + loc["co"] * D + 2.4 * bh + 1.4 * dw + 0.3 * ny
    so2 = 6.5 * np.exp(ar1(n, 36, 0.25, rng)) + loc["so2"] * D + 4 * bh + 48 * dw + 8 * ny

    # Atmospheric memory (particles linger longer than reactive gases)
    pm25 = smooth(pm25, 0.62) * np.exp(rng.normal(0, 0.04, n))
    pm10 = smooth(pm10, 0.58) * np.exp(rng.normal(0, 0.05, n))
    no2 = smooth(no2, 0.45) * np.exp(rng.normal(0, 0.05, n))
    co = smooth(co, 0.45) * np.exp(rng.normal(0, 0.05, n))
    so2 = smooth(so2, 0.45) * np.exp(rng.normal(0, 0.05, n))

    # Photochemical ozone with NO titration
    o3 = (14 + 78 * solar * np.clip((temp - 20) / 14, 0.15, 1.3)) * o3_factor * np.exp(ar1(n, 48, 0.15, rng))
    o3 = smooth(o3, 0.55) - 0.25 * (no2 - 13)
    o3 = np.clip(o3 + rng.normal(0, 1.5, n), 3, None)

    pm10 = np.maximum(pm10, pm25 * 1.15)
    df = pd.DataFrame({"pm25": pm25, "pm10": pm10, "no2": no2, "so2": so2, "co": co, "o3": o3}, index=met.index)
    return df.clip(lower=0.05), dg


# --------------------------------------------------------------------------- #
# Low-cost sensor layer + fault injection
# --------------------------------------------------------------------------- #
def simulate_sensors(station: str, true: pd.DataFrame, met: pd.DataFrame,
                     rng: np.random.Generator) -> Tuple[pd.DataFrame, List[dict]]:
    kit = SENSOR_KITS[station]
    ts = true.index
    n = len(ts)
    faults: List[dict] = []

    def log(channel, ftype, i0, i1, detail=""):
        faults.append({"station_id": station, "channel": channel, "fault_type": ftype,
                       "start": ts[i0], "end": ts[min(i1, n - 1)], "detail": detail})

    # Calibration schedule (gain and baseline drift reset at each visit)
    cal_idx = list(range(int(rng.integers(0, kit["cal_days"] * 24)), n, kit["cal_days"] * 24))
    for i in cal_idx:
        log("*", "calibration", i, i, "field calibration visit")
    since_cal = np.zeros(n)
    last = -int(rng.integers(0, kit["cal_days"] * 24))
    j = 0
    for t in range(n):
        if j < len(cal_idx) and t == cal_idx[j]:
            last = t
            j += 1
        since_cal[t] = (t - last) / 24.0  # days
    months_since = since_cal / 30.0
    gain_sign = 1.0 if rng.random() < 0.8 else -1.0
    pm_gain = 1 + gain_sign * kit["gain_drift"] * months_since

    rh = met["humidity"].values
    hygro = kit["hum_coef"] * (rh / 100) ** 2 / np.clip(1 - rh / 100, 0.03, None)
    hygro = np.where(rh > 55, hygro, 0.0)

    s = pd.DataFrame(index=ts)
    s["pm25"] = true["pm25"] * pm_gain * (1 + hygro) * (1 + rng.normal(0, kit["pm_noise"], n)) + rng.normal(0, 1.2, n)
    s["pm10"] = true["pm10"] * pm_gain * (1 + 0.6 * hygro) * (1 + rng.normal(0, kit["pm_noise"] * 1.2, n)) + rng.normal(0, 2.0, n)
    gn = kit["gas_noise"]
    base_drift = {p: rng.normal(0, 1) * months_since for p in ["no2", "so2", "co", "o3"]}
    s["no2"] = true["no2"] + 0.15 * true["o3"] + 1.2 * base_drift["no2"] + rng.normal(0, 3.0 * gn, n) + true["no2"] * rng.normal(0, 0.05, n)
    s["so2"] = true["so2"] + 0.8 * base_drift["so2"] + rng.normal(0, 1.8 * gn, n) + true["so2"] * rng.normal(0, 0.08, n)
    s["co"] = true["co"] + 0.03 * base_drift["co"] + rng.normal(0, 0.07 * gn, n) + true["co"] * rng.normal(0, 0.05, n)
    s["o3"] = true["o3"] + 1.0 * base_drift["o3"] - 0.02 * (met["temperature"].values - 28) * 3 + rng.normal(0, 2.5 * gn, n)
    s["temperature"] = met["temperature"].values + rng.normal(0, 0.3, n)
    s["humidity"] = np.clip(met["humidity"].values + rng.normal(0, 2.0, n), 5, 100)
    s["wind_speed"] = np.clip(met["wind_speed"].values + rng.normal(0, 0.25, n), 0, None)
    s["rainfall"] = np.round(met["rainfall"].values / 0.2) * 0.2  # tipping-bucket resolution

    for p in C.POLLUTANTS:
        s[p] = s[p].clip(lower=0.0)

    # --- Spikes (single-hour glitches on one channel) ---
    for ch in C.POLLUTANTS + ["temperature", "humidity"]:
        idx = np.flatnonzero(rng.random(n) < kit["spike_rate"])
        for i in idx:
            if ch in C.POLLUTANTS:
                s.iloc[i, s.columns.get_loc(ch)] = s[ch].iat[i] * rng.uniform(3.0, 8.0) + rng.uniform(20, 80) * (ch != "co")
            elif ch == "temperature":
                s.iloc[i, s.columns.get_loc(ch)] = s[ch].iat[i] + rng.choice([-1, 1]) * rng.uniform(12, 20)
            else:
                s.iloc[i, s.columns.get_loc(ch)] = rng.choice([5.0, 100.0])
            log(ch, "spike", i, i)

    # --- Stuck sensors (flat-line at last value) ---
    for _ in range(kit["stuck"]):
        ch = rng.choice(C.POLLUTANTS + ["temperature", "humidity", "wind_speed"])
        i0 = int(rng.integers(24, n - 60))
        dur = int(rng.integers(6, 49))
        s.iloc[i0:i0 + dur, s.columns.get_loc(ch)] = s[ch].iat[i0 - 1]
        log(ch, "stuck", i0, i0 + dur - 1, f"{dur} h")

    # --- Channel failures (one sensor dead for 1-5 days) ---
    for _ in range(int(rng.integers(1, 3))):
        ch = rng.choice(C.POLLUTANTS)
        i0 = int(rng.integers(0, n - 130))
        dur = int(rng.integers(24, 121))
        s.iloc[i0:i0 + dur, s.columns.get_loc(ch)] = np.nan
        log(ch, "channel_failure", i0, i0 + dur - 1, f"{dur} h")

    # --- Node outages (power / network; whole row missing) ---
    for _ in range(kit["outages"]):
        i0 = int(rng.integers(0, n - 80))
        dur = int(np.clip(rng.lognormal(np.log(5), 0.9), 1, 72))
        s.iloc[i0:i0 + dur] = np.nan
        log("*", "outage", i0, i0 + dur - 1, f"{dur} h")

    # --- Random packet loss (single rows) ---
    idx = np.flatnonzero(rng.random(n) < kit["packet_loss"])
    s.iloc[idx] = np.nan
    for i in idx:
        log("*", "packet_loss", i, i)

    # Realistic transmission precision
    for ch in s.columns:
        s[ch] = s[ch].round(2 if ch == "co" else 1)
    s["days_since_calibration"] = np.round(since_cal, 2)
    return s, faults


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def event_labels(ts: pd.DatetimeIndex, cal: pd.DataFrame, met: pd.DataFrame, dg: np.ndarray, fest) -> np.ndarray:
    lab = np.full(len(ts), "", dtype=object)
    lab[met["cyclone"].values > 0] = "Cyclone"
    lab[(fest["bhogi"] > 0.05)] = "Bhogi bonfires"
    lab[(fest["diwali"] > 0.05)] = "Diwali fireworks"
    lab[(fest["nye"] > 0.05)] = "New Year fireworks"
    lab[met["haze"].values > 0.15] = "Regional haze (unseen)"
    lab[(dg > 0) & (lab == "")] = "Diesel generator"
    return lab


def generate_campus_dataset(seed: int = C.SEED) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    ts = pd.date_range(C.DATA_START, C.DATA_END, freq="h")
    cal = campus_calendar(ts)
    met = regional_meteorology(ts, rng)
    act = activity_profiles(ts, cal)
    fest = festival_profiles(ts, cal)

    # small micro-climate offsets per station
    micro = {"ACAD": (0.0, 0.0, 1.0), "GATE": (0.6, -2.5, 1.1), "HOSTEL": (-0.3, 2.0, 0.9),
             "WORKSHOP": (0.4, -1.0, 1.05), "SPORTS": (-0.8, 4.0, 1.2)}

    frames, all_faults = [], []
    for st in C.STATION_IDS:
        dt, drh, fw = micro[st]
        met_s = met.copy()
        met_s["temperature"] = met["temperature"] + dt
        met_s["humidity"] = np.clip(met["humidity"] + drh, 25, 99)
        met_s["wind_speed"] = met["wind_speed"] * fw
        true, dg = true_concentrations(st, met_s, act, fest, rng)
        aqi, dom = aqi_from_arrays({p: true[p].values for p in POLLUTANT_ORDER})
        sens, faults = simulate_sensors(st, true, met_s, rng)
        all_faults += faults

        df = pd.DataFrame({"timestamp": ts, "station_id": st})
        for ch in C.SENSOR_CHANNELS:
            df[ch] = sens[ch].values
        df["days_since_calibration"] = sens["days_since_calibration"].values
        for p in C.POLLUTANTS:
            df[f"ref_{p}"] = true[p].round(2 if p == "co" else 1).values
        df["aqi"] = np.round(aqi, 1)
        df["aqi_category"] = np.array(CATEGORY_NAMES)[category_index(aqi)]
        df["dominant_pollutant"] = [POLLUTANT_LABEL[POLLUTANT_ORDER[d]] for d in dom]
        df["is_holiday"] = cal["is_holiday"].values
        df["festival"] = cal["festival"].values
        df["event"] = event_labels(ts, cal, met_s, dg, fest)
        frames.append(df)

    data = pd.concat(frames, ignore_index=True)
    faults = pd.DataFrame(all_faults).sort_values(["station_id", "start"]).reset_index(drop=True)
    return data, faults


def save_default_datasets(output_dir: str = str(C.DATA_DIR), seed: int = C.SEED) -> str:
    os.makedirs(output_dir, exist_ok=True)
    print("[Data] Generating 2-year, 5-station campus IoT dataset ...")
    data, faults = generate_campus_dataset(seed)
    raw_path = os.path.join(output_dir, os.path.basename(C.RAW_DATA_PATH))
    data.to_csv(raw_path, index=False)
    faults.to_csv(os.path.join(output_dir, os.path.basename(C.FAULT_LOG_PATH)), index=False)
    meta = {"stations": C.STATIONS, "sensor_kits": SENSOR_KITS, "festivals": FESTIVALS,
            "holidays": HOLIDAYS, "cyclones": CYCLONES, "haze_episode": HAZE_EPISODE,
            "construction_periods": CONSTRUCTION, "seed": seed}
    with open(os.path.join(output_dir, os.path.basename(C.STATION_META_PATH)), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    miss = data[C.SENSOR_CHANNELS].isna().mean().mean() * 100
    print(f"[Data] {len(data):,} rows | {data['station_id'].nunique()} stations | "
          f"{miss:.1f}% missing sensor values | {len(faults):,} logged faults")
    print("[Data] AQI category distribution:\n" + data["aqi_category"].value_counts(normalize=True).mul(100).round(1).to_string())
    return raw_path


if __name__ == "__main__":
    save_default_datasets()
