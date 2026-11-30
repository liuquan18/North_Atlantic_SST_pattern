"""
Daily anomalies against a smoothed calendar-day climatology.

    clim(d)   = mean over the reference years (CLIM_PERIOD, 1991-2020) of all
                values on calendar day d (365-day calendar, heatwave.noleap_doy),
                then smoothed over a centred SMOOTH_DAYS window of calendar
                days by a local quadratic fit (smooth_doy, Savitzky-Golay order 2)
    anom(t)   = x(t) - clim(doy(t))

The seasonal cycle goes; interannual variability and the trend stay. Nothing
else is removed: no year mean (unlike fig34, which drops each April-October
mean to keep only the intra-seasonal signal), so a JJA mean of these daily
anomalies is comparable with the JJA-mean anomaly fields of data/sst_anomaly/.

Why smooth: 30 samples per calendar day leave the raw calendar-day mean with
weather noise of ~1/sqrt(30) of the daily spread, which would otherwise be
imprinted on every year's anomaly. 31 days is the window of fig34. Why a
quadratic and not fig34's running mean: the summer maximum of the seasonal
cycle is curved, and a running mean cuts it (Z300: +2.9 gpm, SST: +0.04 degC
mean anomaly over JJA 1991-2020, which should be 0); a local quadratic keeps it.

The smoothing does not wrap around the year: the products are April-October
records, and a day whose window reaches past the calendar days with data is
averaged over the days it has, as long as that is more than half the window.
That leaves 1 May .. 30 Sep (the stored May-Sep anomalies) fully covered.

All functions take numpy arrays (time, point) or (time, ...); the drivers do
the xarray bookkeeping -- except `synoptic`, which works on the stored
xarray products.

Synoptic band
-------------
`synoptic` is the 2-10 day Lanczos band-pass of src/eddy.py applied to these
anomalies, one summer at a time. From the anomaly, not the raw series: the
filter is linear, bp(raw) = bp(anom) + bp(clim), and its response to the
seasonal cycle is small but not zero where the cycle is steep (May, September);
filtering the anomaly makes it exactly zero. No year mean needs removing
first: the band-pass rejects the mean of each summer, its interannual signal
and the trend along with everything slower than ~10 days.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import xarray as xr

from src import eddy as ed
from src import heatwave as hw

PROJECT_ROOT = Path("/work/mh0033/m300883/North_Atlantic_SST_pattern")
DATA_DIR = PROJECT_ROOT / "data" / "daily_anomaly"
CLIM_PERIOD = (1991, 2020)
SMOOTH_DAYS = 31


def running_mean_doy(clim: np.ndarray, window: int = SMOOTH_DAYS) -> np.ndarray:
    """
    Centred running mean along axis 0 (calendar day) of a (366, ...) array,
    NaN-aware and without wrap-around. A day keeps a value only if more than
    half of its window has data; otherwise NaN.

    Not used for the climatology: it flattens the summer peak of the seasonal
    cycle (bias A k^2 (L^2-1)/24, ~3 gpm for Z300 in JJA); see smooth_doy.
    """
    if window % 2 != 1:
        raise ValueError("window must be odd (centred)")
    h = window // 2
    valid = ~np.isnan(clim)
    pad = [(h + 1, h)] + [(0, 0)] * (clim.ndim - 1)
    s = np.cumsum(np.pad(np.where(valid, clim, 0.0), pad), axis=0)
    n = np.cumsum(np.pad(valid.astype(np.int64), pad), axis=0)
    tot = s[window:] - s[:-window]
    cnt = n[window:] - n[:-window]
    with np.errstate(invalid="ignore", divide="ignore"):
        out = tot / cnt
    return np.where(cnt > h, out, np.nan)


def smooth_doy(clim: np.ndarray, window: int = SMOOTH_DAYS) -> np.ndarray:
    """
    Local quadratic least-squares fit over a centred `window` of calendar
    days, evaluated at the centre (Savitzky-Golay, order 2, where the window
    is complete), along axis 0 of a (366, ...) array; NaN-aware, no
    wrap-around, NaN where no more than half the window has data.

    Why not a running mean: a running mean of the seasonal cycle is biased
    low at its summer maximum by A k^2 (L^2-1)/24 (A amplitude, k = 2 pi/365,
    L window): +2.9 gpm in the 1991-2020 JJA mean of the Z300 anomaly and
    +0.04 degC of SST in the first version of these files. A quadratic is
    reproduced exactly, so the bias drops to the quartic term (< 1% of that).
    Weather noise is still averaged over the same 31 x 30 days.
    """
    if window % 2 != 1:
        raise ValueError("window must be odd (centred)")
    h = window // 2
    x = clim.reshape(clim.shape[0], -1)
    valid = ~np.isnan(x)
    xv = np.where(valid, x, 0.0)
    v = valid.astype(np.float64)
    n = x.shape[0]
    # moments S_k = sum m^k v(i+m), T_k = sum m^k x(i+m) over offsets m = -h..h
    S = np.zeros((5,) + x.shape)
    T = np.zeros((3,) + x.shape)
    for m in range(-h, h + 1):
        lo, hi = max(0, -m), min(n, n - m)          # i with 0 <= i+m < n
        vs, xs = v[lo + m:hi + m], xv[lo + m:hi + m]
        for k in range(5):
            S[k, lo:hi] += m ** k * vs
        for k in range(3):
            T[k, lo:hi] += m ** k * xs
    # value at m = 0 of the fit a + b m + c m^2: Cramer's rule for a
    det = (S[0] * (S[2] * S[4] - S[3] ** 2) - S[1] * (S[1] * S[4] - S[2] * S[3])
           + S[2] * (S[1] * S[3] - S[2] ** 2))
    num = (T[0] * (S[2] * S[4] - S[3] ** 2) - S[1] * (T[1] * S[4] - S[3] * T[2])
           + S[2] * (T[1] * S[3] - S[2] * T[2]))
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / det
    return np.where(S[0] > h, out, np.nan).reshape(clim.shape)


def climatology(x: np.ndarray, doy: np.ndarray, ref: np.ndarray,
                window: int = SMOOTH_DAYS) -> np.ndarray:
    """
    Smoothed calendar-day climatology (366, ...) of x (time, ...) over the
    time steps where `ref` is True; NaN on calendar days without data.
    Points that are always NaN (land in an SST field) stay NaN, silently.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)     # all-NaN land columns
        raw = hw.daily_climatology(x, doy, ref)
    return smooth_doy(raw, window)


def daily_anomaly(x: np.ndarray, doy: np.ndarray, ref: np.ndarray,
                  window: int = SMOOTH_DAYS) -> tuple[np.ndarray, np.ndarray]:
    """Anomaly x - clim(doy), float32, and the climatology (366, ...)."""
    clim = climatology(x, doy, ref, window)
    return (x - clim[doy]).astype(np.float32), clim


def ref_mask(years: np.ndarray, period=CLIM_PERIOD) -> np.ndarray:
    """True on the time steps of the reference years; raises if one is missing."""
    years = np.asarray(years)
    ref = (years >= period[0]) & (years <= period[1])
    have = np.unique(years[ref])
    if len(have) != period[1] - period[0] + 1:
        raise ValueError(f"reference period {period} incomplete: have {have}")
    return ref


def synoptic(da: xr.DataArray, nwts: int = ed.NWTS, long_period: float = 10.0) -> xr.DataArray:
    """
    2-10 day (default) Lanczos band-pass (ed.bandpass) of a daily anomaly
    product, each year's segment separately.

    Why per year: the products store 1 May - 30 Sep of every year, so the time
    axis jumps from 30 September to 1 May of the next year. Filtered along the
    whole axis, the days within nwts // 2 of that jump would be computed from two
    different summers and look valid. Per year they are NaN instead: 1-30 May and
    1-30 Sep with 61 weights, which leaves 31 May - 31 August complete. Each segment must be gap-free daily; a missing day raises.
    """
    parts = []
    for year, seg in da.groupby("time.year"):
        step = np.diff(seg.indexes["time"].values).astype("timedelta64[D]").astype(int)
        if np.any(step != 1):
            raise ValueError(f"{year}: time axis is not gap-free daily")
        parts.append(ed.bandpass(seg, "time", nwts, long_period))
    out = xr.concat(parts, "time")
    out.attrs = dict(parts[0].attrs, removed="seasonal cycle, then band-passed per year (synoptic band)")
    return out
