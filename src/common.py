"""Shared settings and helpers for the synthetic flat bed dryer study.

All sensor readings are simulated. No physical IoT device was used.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"

# Reference dryer and drying model (Newton thin-layer model, finite differences)
ME_WB = 10.0       # equilibrium moisture content, % wet basis
K70 = 0.00140      # drying constant at 70 C drying air, per minute (Equation 4, rounded)
H_HEAT = 0.00032   # grain heating constant, per minute (Equation 5, rounded)
TARGET = 14.0      # target moisture content, % wet basis
A_TEMP = 0.035     # k = K70 * exp(A_TEMP * (T_air - 70))
DT = 1 / 12        # time step, minutes (5 seconds)
TMAX = 2400        # maximum simulated time, minutes

FEATURES = ["mc", "tg", "troom", "tair"]


def db(wb):
    """Wet basis (%) to dry basis (kg water per kg dry matter)."""
    return wb / (100 - wb)


def wb(x):
    """Dry basis to wet basis (%)."""
    return 100 * x / (1 + x)


def k70_for(me_wb):
    """Closed-form calibration (Equation 4): 28% -> 14% w.b. in 1,200 min at 70 C."""
    x0, xf, xe = db(28), db(14), db(me_wb)
    n = int(1200 / DT)
    return round((1 - ((xf - xe) / (x0 - xe)) ** (1 / n)) / DT, 5)


def sessions():
    """50 in-range sessions (seed 2026) and 6 extrapolation sessions."""
    rng = np.random.default_rng(2026)
    s = [("I%02d" % i, rng.uniform(24, 30), rng.uniform(60, 80), rng.uniform(25, 27), "in")
         for i in range(50)]
    s += [("E01", 31.5, 70, 26, "ext"), ("E02", 33.0, 70, 26, "ext"), ("E03", 27, 55, 26, "ext"),
          ("E04", 27, 85, 26, "ext"), ("E05", 32.0, 58, 26, "ext"), ("E06", 23.0, 82, 26, "ext")]
    return s


def simulate_session(sid, m0, tair, tg0, rng, shape, me_wb=ME_WB, k70=K70):
    """5-second rows of one session until the true moisture content reaches 14%.

    shape='nonlinear': Newton model; shape='linear': straight lines over the same duration.
    Sensor readings = true value + per-session bias + per-reading noise (Table 1 of the article).
    """
    k = k70 * np.exp(A_TEMP * (tair - 70))
    n = int(TMAX / DT) + 1
    t = np.arange(n) * DT
    xe = db(me_wb)
    x = np.empty(n); x[0] = db(m0)
    tg = np.empty(n); tg[0] = tg0
    for i in range(1, n):
        x[i] = x[i - 1] - k * (x[i - 1] - xe) * DT
        tg[i] = tg[i - 1] + H_HEAT * (tair - tg[i - 1]) * DT
    mc = wb(x)
    end = int(np.argmax(mc <= TARGET))
    t, mc, tg = t[:end + 1], mc[:end + 1], tg[:end + 1]
    dur = t[-1]
    if shape == "linear":
        mc = m0 + (TARGET - m0) * t / dur
        tg = tg0 + (tg[-1] - tg0) * t / dur
    m = len(t)
    phase = rng.uniform(0, 2 * np.pi)
    room_true = 30 + 1.0 * np.sin(2 * np.pi * t / 1440 + phase)          # 24-h drift
    phi = np.exp(-DT / 10)                                                # AR(1), ~10-min memory
    e = rng.normal(0, 0.5 * np.sqrt(1 - phi ** 2), m)
    f = np.empty(m); f[0] = rng.normal(0, 0.5)
    for i in range(1, m):
        f[i] = phi * f[i - 1] + e[i]
    air_true = tair + f
    rec = pd.DataFrame({
        "session": sid, "shape": shape, "t_min": t,
        "mc": mc + rng.uniform(-0.5, 0.5) + rng.normal(0, 0.3, m),          # moisture sensor
        "tg": tg + rng.uniform(-0.5, 0.5) + rng.normal(0, 0.3, m),          # grain temperature
        "troom": room_true + rng.uniform(-0.2, 0.2) + rng.normal(0, 0.05, m),
        "tair": air_true + rng.uniform(-0.65, 0.65) + rng.normal(0, 0.1, m),
        "remaining": dur - t,
        "mc_true": mc, "tg_true": tg,
    })
    meta = dict(session=sid, m0=m0, tair=tair, tg0=tg0, k=k, duration=dur)
    return rec, meta


def minute_rows(d5):
    """Keep one row per minute (every 12th 5-second row)."""
    return d5[np.isclose(d5.t_min % 1, 0) | np.isclose(d5.t_min % 1, 1)].copy()


def load_minute_rows():
    d5 = pd.read_csv(DATA / "sessions_5s.csv.gz")
    meta = pd.read_csv(DATA / "sessions_meta.csv")
    return minute_rows(d5), meta


def metrics(y, p):
    p = np.maximum(p, 0)
    return dict(rmse=float(np.sqrt(mean_squared_error(y, p))),
                mae=float(mean_absolute_error(y, p)), r2=float(r2_score(y, p)))


def rmse(y, p):
    return float(np.sqrt(mean_squared_error(y, np.maximum(p, 0))))


def xgb(n_estimators, max_depth):
    return XGBRegressor(n_estimators=n_estimators, max_depth=max_depth, learning_rate=0.05,
                        subsample=0.8, random_state=42, n_jobs=2)


def tune_xgb(X, y, groups):
    """Grid of depth {3,5,7} x trees {200,500}, 5-fold GroupKFold by session. Returns (cv_rmse, depth, trees)."""
    best = None
    for md in [3, 5, 7]:
        for ne in [200, 500]:
            sc = [rmse(y[va], xgb(ne, md).fit(X[tr], y[tr]).predict(X[va]))
                  for tr, va in GroupKFold(5).split(X, y, groups)]
            if best is None or np.mean(sc) < best[0]:
                best = (float(np.mean(sc)), md, ne)
    return best
