"""Canonical physiological channel schema, artifact bounds, horizons, and quantiles for icpig."""
from __future__ import annotations

import numpy as np

# Canonical 1-minute multivariate channels (Track A)
# Index 0 is ALWAYS ICP (the forecast target).
BASE_CHANNELS = [
    "ICP",       # 0: Intracranial Pressure (mmHg) [TARGET]
    "ABPMean",   # 1: Mean Arterial Blood Pressure (mmHg)
    "ABPSys",    # 2: Systolic Arterial Blood Pressure (mmHg)
    "ABPDias",   # 3: Diastolic Arterial Blood Pressure (mmHg)
    "HR",        # 4: Heart Rate (bpm)
    "RESP",      # 5: Respiratory Rate (breaths/min)
    "SpO2",      # 6: Oxygen Saturation (%)
    "CVP",       # 7: Central Venous Pressure (mmHg)
]

DERIVED_CHANNELS = [
    "CPP",       # 8: Cerebral Perfusion Pressure = ABPMean - ICP (mmHg)
    "PP",        # 9: Arterial Pulse Pressure = ABPSys - ABPDias (mmHg)
    "PRx10",     # 10: Causal 10-min rolling Pearson corr(ABPMean, ICP) in [-1, 1]
    "ICP_std10", # 11: Causal 10-min rolling std of ICP (mmHg)
    "ICP_d1",    # 12: Causal 1-min delta ICP[t] - ICP[t-1] (mmHg/min)
    "ICP_d5",    # 13: Causal 5-min delta ICP[t] - ICP[t-5] (mmHg)
]

ALL_CHANNELS = BASE_CHANNELS + DERIVED_CHANNELS
N_BASE = len(BASE_CHANNELS)
N_CHANNELS = len(ALL_CHANNELS)
ICP_IDX = 0
EXTRACRANIAL_IDX = [1, 2, 3, 4, 5, 6, 7, 9]  # No ICP, CPP, PRx10, ICP_std10, ICP_d1, ICP_d5

# Track B: High-resolution 10-second canonical waveform-derived channels
HR_CHANNELS = [
    "ICP_mean",   # 0: 10s mean ICP (mmHg) [TARGET]
    "ICP_amp",    # 1: 10s p95-p05 ICP pulse amplitude (compliance proxy, mmHg)
    "ICP_std",    # 2: 10s ICP std (mmHg)
    "ABP_mean",   # 3: 10s mean ABP (mmHg)
    "ABP_sys",    # 4: 10s p95 ABP (mmHg)
    "ABP_dias",   # 5: 10s p05 ABP (mmHg)
    "ABP_pp",     # 6: 10s ABP pulse pressure (mmHg)
    "HR_est",     # 7: 10s heart rate / pulse rate (bpm)
    "Pleth_amp",  # 8: 10s PPG perfusion amplitude (normalized)
    "Resp_amp",   # 9: 10s Resp amplitude / rate proxy
    "CPP",        # 10: ABP_mean - ICP_mean (mmHg)
    "PRx_5m",     # 11: Causal 30-bin (5-min) corr(ABP_mean, ICP_mean) — clinical PRx!
]

# Physiological valid bounds (values outside are masked as NaN artifacts)
PHYS_BOUNDS: dict[str, tuple[float, float]] = {
    "ICP": (-5.0, 100.0),
    "ABPMean": (25.0, 220.0),
    "ABPSys": (35.0, 300.0),
    "ABPDias": (10.0, 180.0),
    "HR": (20.0, 250.0),
    "RESP": (2.0, 80.0),
    "SpO2": (50.0, 100.0),
    "CVP": (-10.0, 50.0),
    "CPP": (-20.0, 200.0),
    "PP": (5.0, 200.0),
}

# Standardization defaults (robust clinical scale; refined on train split during training)
DEFAULT_CENTER = np.array(
    [12.0, 82.0, 122.0, 62.0, 82.0, 18.0, 97.5, 9.0, 70.0, 60.0, 0.0, 1.5, 0.0, 0.0],
    dtype=np.float32,
)
DEFAULT_SCALE = np.array(
    [10.0, 18.0, 25.0, 15.0, 18.0, 6.0, 3.5, 6.0, 18.0, 20.0, 0.5, 2.5, 2.5, 4.0],
    dtype=np.float32,
)

# Forecast geometry (1-minute canonical track)
CONTEXT_LEN = 120   # 2 hours default (also test 240 = 4 hours)
HORIZON_LEN = 60    # 60 minutes forecast
EVAL_HORIZONS = (5, 15, 30, 60, 120, 180, 240)

# Probabilistic quantiles (subset of Timestral's 21 quantiles!)
QUANTILES = np.array([0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95], dtype=np.float32)
N_QUANTILES = len(QUANTILES)
Q_MEDIAN_IDX = 3  # 0.50
Q_LOW_IDX = 0     # 0.05
Q_HIGH_IDX = 6    # 0.95

# Clinical intracranial hypertension (IH) thresholds
# 15 mmHg: Gulamali et al., npj Digital Medicine 2024 (s41746-024-01227-0)
# 20 mmHg: Brain Trauma Foundation severe intracranial hypertension threshold
IH_THRESHOLDS = (15.0, 20.0)
IH_HORIZONS = (15, 30, 60)


def clean_icp_series(icp: np.ndarray, max_step: float = 30.0, flat_run: int = 5) -> np.ndarray:
    """Strictly causal physiological + zeroing/flatline artifact cleaning for 1-min ICP."""
    x = np.asarray(icp, dtype=np.float32).copy()
    lo, hi = PHYS_BOUNDS["ICP"]
    x[~np.isfinite(x) | (x < lo) | (x > hi)] = np.nan

    # Mask exact flatline runs (e.g., transducer disconnected / EVD open / stuck zero)
    n = len(x)
    if n >= flat_run:
        run_len = 1
        for i in range(1, n):
            if np.isfinite(x[i]) and np.isfinite(x[i - 1]) and abs(x[i] - x[i - 1]) < 1e-4:
                run_len += 1
                if run_len >= flat_run:
                    x[i] = np.nan
            else:
                run_len = 1

    # Mask isolated single-step impossible spikes (causal: compare to causal median of last 5 valid pts)
    last_valid = np.nan
    for i in range(n):
        if not np.isfinite(x[i]):
            continue
        if np.isfinite(last_valid) and abs(x[i] - last_valid) > max_step:
            # Check if it's an extreme artifact jump (e.g., line flush to 0 or >60)
            if x[i] <= 0.5 or x[i] >= 75.0:
                x[i] = np.nan
                continue
        last_valid = x[i]
    return x


def causal_rolling_std(x: np.ndarray, win: int, min_count: int = 3) -> np.ndarray:
    """O(T) vectorized strictly causal rolling std ignoring NaNs."""
    x64 = np.asarray(x, dtype=np.float64)
    v = np.isfinite(x64)
    xv = np.where(v, x64, 0.0)
    c = np.cumsum(v, dtype=np.int64)
    s1 = np.cumsum(xv)
    s2 = np.cumsum(xv * xv)
    if len(x64) > win:
        c[win:] -= c[:-win]
        s1[win:] -= s1[:-win]
        s2[win:] -= s2[:-win]
    out = np.full(len(x64), np.nan, dtype=np.float32)
    ok = c >= min_count
    if ok.any():
        mu = s1[ok] / c[ok]
        var = np.maximum(s2[ok] / c[ok] - mu * mu, 0.0)
        out[ok] = np.sqrt(var).astype(np.float32)
    return out


def causal_rolling_corr(x: np.ndarray, y: np.ndarray, win: int, min_count: int = 5) -> np.ndarray:
    """O(T) vectorized strictly causal rolling Pearson correlation (PRx) ignoring NaNs."""
    x64 = np.asarray(x, dtype=np.float64)
    y64 = np.asarray(y, dtype=np.float64)
    v = np.isfinite(x64) & np.isfinite(y64)
    xv = np.where(v, x64, 0.0)
    yv = np.where(v, y64, 0.0)
    c = np.cumsum(v, dtype=np.int64)
    sx = np.cumsum(xv)
    sy = np.cumsum(yv)
    sxx = np.cumsum(xv * xv)
    syy = np.cumsum(yv * yv)
    sxy = np.cumsum(xv * yv)
    if len(x64) > win:
        c[win:] -= c[:-win]
        sx[win:] -= sx[:-win]
        sy[win:] -= sy[:-win]
        sxx[win:] -= sxx[:-win]
        syy[win:] -= syy[:-win]
        sxy[win:] -= sxy[:-win]
    out = np.full(len(x64), np.nan, dtype=np.float32)
    ok = c >= min_count
    if ok.any():
        cnt = c[ok].astype(np.float64)
        mx = sx[ok] / cnt
        my = sy[ok] / cnt
        vx = np.maximum(sxx[ok] / cnt - mx * mx, 0.0)
        vy = np.maximum(syy[ok] / cnt - my * my, 0.0)
        denom = np.sqrt(vx * vy)
        good = denom > 1e-4
        vals = np.full(cnt.shape, np.nan, dtype=np.float32)
        cov = sxy[ok] / cnt - mx * my
        vals[good] = np.clip(cov[good] / denom[good], -1.0, 1.0).astype(np.float32)
        out[ok] = vals
    return out


def compute_causal_derived(base: np.ndarray) -> np.ndarray:
    """Compute strictly causal derived channels from base [T, 8] array -> full [T, 14] array."""
    t = base.shape[0]
    out = np.full((t, N_CHANNELS), np.nan, dtype=np.float32)
    out[:, :N_BASE] = base

    icp = base[:, 0]
    abpm = base[:, 1]
    abps = base[:, 2]
    abpd = base[:, 3]

    # CPP = ABPMean - ICP
    cpp = abpm - icp
    cpp[(cpp < PHYS_BOUNDS["CPP"][0]) | (cpp > PHYS_BOUNDS["CPP"][1])] = np.nan
    out[:, 8] = cpp

    # PP = ABPSys - ABPDias
    pp = abps - abpd
    pp[(pp < PHYS_BOUNDS["PP"][0]) | (pp > PHYS_BOUNDS["PP"][1])] = np.nan
    out[:, 9] = pp

    # O(T) vectorized causal 10-min rolling PRx and ICP_std10
    out[:, 10] = causal_rolling_corr(abpm, icp, win=10, min_count=5)
    out[:, 11] = causal_rolling_std(icp, win=10, min_count=3)

    # Causal deltas (ICP_d1, ICP_d5)
    d1 = np.full(t, np.nan, dtype=np.float32)
    if t > 1:
        d1[1:] = icp[1:] - icp[:-1]
    d5 = np.full(t, np.nan, dtype=np.float32)
    if t > 5:
        d5[5:] = icp[5:] - icp[:-5]
    out[:, 12] = np.clip(d1, -30.0, 30.0)
    out[:, 13] = np.clip(d5, -40.0, 40.0)
    return out
