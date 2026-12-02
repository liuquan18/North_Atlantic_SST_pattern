"""
European summer heatwaves, following the definition of Xu et al. (2026,
Nature Climate Change, doi:10.1038/s41558-026-02762-2):

    "A heatwave was defined as a period of at least three consecutive days
    during which daily maximum temperature anomalies -- calculated relative to
    the multi-year mean for each Julian day -- exceeded the calendar-day-specific
    90th-percentile threshold calculated using a 15-day moving window."

Differences from the paper:

  * Reference period 1991-2020 (the paper uses 1979-2023, its full record).
    Neither the km-scale runs nor EPOC reach back to 1979, and 1991-2020 is the
    climatology the SST anomalies in src/pattern_2026.py are taken against.
  * Each dataset is referenced to its *own* 1991-2020 climatology and
    threshold, exactly as each dataset's SST anomaly is.

Everything else follows the paper: the climatology is the raw (unsmoothed)
calendar-day mean; the threshold is the 90th percentile of the *anomalies*
pooled over the reference years and a centred 15-day window (+-7 days, so
30 x 15 = 450 samples per calendar day); heatwaves are only detected inside
the Northern Hemisphere warm-season window, May-September, so an event is cut
at the window edges.

The JJA metrics are then taken from the days of those events that fall in
June-August.

All functions work on plain numpy arrays shaped (time, point) so that the
land-only grid can be packed into one dimension; the driver script handles the
xarray bookkeeping.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path("/work/mh0033/m300883/North_Atlantic_SST_pattern")
DATA_DIR = PROJECT_ROOT / "data" / "heatwave"

REF_PERIOD = (1991, 2020)
#: Control runs (constant forcing): for the regional heatwave days of the model
#: composites (european_heatwave/09_heatwave_boxmean.py, figs 46-47) the climatology and
#: threshold are taken over ALL their model years, not REF_PERIOD -- a stationary
#: run has no reason to single out 30 nominal years (user choice, 2026-12-01). The
#: grid-point metrics of 05 (data/heatwave/*_heatwave_eu025.nc) still use REF_PERIOD.
CONTROL_RUNS = {"EERIE-ctrl", "ICON-sap-ctrl", "ICON-EPOC-ctrl"}
PERCENTILE = 90.0
HALF_WINDOW = 7          # 15-day centred window
MIN_DURATION = 3         # days

# day-of-year on a 365-day calendar (Feb 29 never enters: only Apr-Oct is used)
DETECT_DOY = (121, 273)  # 1 May .. 30 Sep
JJA_DOY = (152, 243)     # 1 Jun .. 31 Aug

#: Europe domain of the common 0.25 deg grid (nodes on multiples of 0.25 deg,
#: coincident with the EERIE `gr` grid). Must match GRID_EU025 in
#: scripts/european_heatwave/hw_config.sh.
REGION = {"lon": (-15.0, 45.0), "lat": (30.0, 72.0)}

#: Land box every heatwave area mean is taken over (scatter plots, map tags):
#: southern Europe, where the 2003 and 2026 heatwaves were strongest. The
#: southern edge at 35N keeps out nearly all of North Africa.
MEAN_BOX = {"lon": (-10.0, 30.0), "lat": (35.0, 60.0)}
MEAN_BOX_LABEL = "35–60°N, 10°W–30°E"

#: A day is a heatwave day of the MEAN_BOX region when at least this share of
#: its land area (cos-latitude weighted) is inside a heatwave
#: (`heatwave_days`). One grid-point heatwave is too local to call a regional
#: event; 20% of the box is ~ the area of Italy.
BOX_FRACTION = 0.20
BOX_DATA_DIR = PROJECT_ROOT / "data" / "heatwave_boxmean"

#: dataset key (as in src/pattern_2026.py) -> file stem.
DATASETS = {
    "ERA5": "era5",
    "MPI-GE": "mpige",
    "MPI-ER": "mpier",                     # daily t2max from the tape archive (08_mpi_er_tmax.sh)
    "ICON-EPOC-hist": "epoc2_020",
    "EERIE": "eerie_hist_ssp245",
    # control runs (constant forcing)
    "EERIE-ctrl": "eerie_control",
    "ICON-sap-ctrl": "sap0006",            # Tmax = max of 3-hourly instantaneous values
    # EPOC control: its daily-max files are on tape only, so these heatwaves are
    # detected in daily MEAN temperature (07_epoc_tmean.sh); the transient run's
    # Tmean version exists to show what that substitution does
    "ICON-EPOC-ctrl": "epoc2_010_tmean",
    "ICON-EPOC-hist-tmean": "epoc2_020_tmean",
}

#: Datasets with several realizations on the common grid, each read from its
#: own r<m>/ subdirectory of the daily Tmax work dir; their metrics carry a
#: `member` dimension, NaN in years a member was not run.
#: MPI-ER r1 (ER) has daily output only from 2014 (1950-2013 was archived as
#: monthly means), so it has no 1991-2020 reference period and is left out.
MEMBERS = {"EERIE": [1, 2, 3], "MPI-ER": [2, 3]}

#: Datasets kept on their native grid (cropped to Europe) instead of the common
#: 0.25 deg one, with (member, year, lat, lon) metrics and their own land mask.
NATIVE = {"MPI-GE"}


def grid_tag(key: str) -> str:
    return "native" if key in NATIVE else "eu025"


def metrics_file(key: str) -> Path:
    return DATA_DIR / f"{DATASETS[key]}_heatwave_{grid_tag(key)}.nc"


def landmask_file(key: str) -> Path:
    return DATA_DIR / (f"landmask_{DATASETS[key]}_native.nc" if key in NATIVE
                       else "landmask_eu025.nc")


# --------------------------------------------------------------------------
# calendar
# --------------------------------------------------------------------------
def noleap_doy(times) -> np.ndarray:
    """Day of year on a 365-day calendar: 1 Mar is always 60, 1 May always 121."""
    t = pd.DatetimeIndex(times)
    doy = t.dayofyear.values.copy()
    doy[t.is_leap_year & (t.month > 2)] -= 1
    return doy


# --------------------------------------------------------------------------
# climatology and threshold
# --------------------------------------------------------------------------
def daily_climatology(tmax: np.ndarray, doy: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """
    Mean Tmax for each calendar day over the reference years.

    Returns an array (366, point) indexed by doy; calendar days without
    reference data are NaN.
    """
    clim = np.full((366,) + tmax.shape[1:], np.nan, dtype=np.float64)
    for d in np.unique(doy[ref]):
        clim[d] = np.nanmean(tmax[ref & (doy == d)], axis=0)
    return clim


def percentile_threshold(anom: np.ndarray, doy: np.ndarray, ref: np.ndarray,
                         doys, q: float = PERCENTILE,
                         half_window: int = HALF_WINDOW) -> np.ndarray:
    """
    Calendar-day q-th percentile of the anomalies, pooled over the reference
    years and the days within +-half_window of that calendar day.

    Only the calendar days in `doys` are filled (the detection window); the
    window around them must be covered by the data, which is why the
    pre-processing keeps April-October rather than just May-September.
    Returns (366, point), NaN outside `doys`.
    """
    thr = np.full((366,) + anom.shape[1:], np.nan, dtype=np.float64)
    for d in doys:
        sel = ref & (np.abs(doy - d) <= half_window)
        thr[d] = np.nanpercentile(anom[sel], q, axis=0)
    return thr


# --------------------------------------------------------------------------
# event detection
# --------------------------------------------------------------------------
def run_length(mask: np.ndarray) -> np.ndarray:
    """
    For every True element, the length of the consecutive run (along axis 0)
    it belongs to; 0 where False.
    """
    mask = np.asarray(mask, dtype=bool)
    n = mask.shape[0]
    fwd = np.zeros(mask.shape, dtype=np.int32)
    bwd = np.zeros(mask.shape, dtype=np.int32)
    for t in range(n):
        fwd[t] = np.where(mask[t], (fwd[t - 1] if t else 0) + 1, 0)
    for t in range(n - 1, -1, -1):
        bwd[t] = np.where(mask[t], (bwd[t + 1] if t < n - 1 else 0) + 1, 0)
    return np.where(mask, fwd + bwd - 1, 0)


def heatwave_days(anom: np.ndarray, thr: np.ndarray, doy: np.ndarray,
                  min_duration: int = MIN_DURATION) -> np.ndarray:
    """
    True on every day (of one year's consecutive record) that belongs to a
    heatwave, False outside the May-Sep detection window -- the same events
    as `season_metrics`, so summing over the JJA days gives its `hwd`
    (checked in test_heatwave.py: the two must not drift apart). An event is
    cut at the window edges, exactly as there.

    anom, thr : (day, point); doy : (day,). Returns bool (day, point).
    """
    win = (doy >= DETECT_DOY[0]) & (doy <= DETECT_DOY[1])
    if np.any(np.diff(doy[win]) != 1):
        raise ValueError("detection window is not a consecutive daily series")
    out = np.zeros(anom.shape, dtype=bool)
    out[win] = run_length(anom[win] > thr[win]) >= min_duration   # NaN compares False
    return out


#: days relative to heatwave onset averaged for the composite maps of figs 42 (`onset`),
#: 45 and 46: the maps show the onset itself, the same events as the onset lines
ONSET_MAP_LAGS = (-2, 2)


def onsets(frac: pd.Series, fraction: float = BOX_FRACTION, months=(6, 7, 8)) -> pd.DatetimeIndex:
    """
    Onsets of the regional heatwaves in a daily box-fraction series (May-Sep of each
    year, NaN days dropped): the first day of every run of days with frac >= fraction,
    kept when it falls in `months`. A run is never carried across the gap between two
    seasons, so a heatwave already under way on 1 May counts as starting then (and,
    being in May, is dropped) rather than on 1 June.
    """
    f = frac.dropna()
    above = f >= fraction
    gap = f.index.to_series().diff().dt.days.ne(1).values      # new season: no carry-over
    start = above & (~above.shift(1, fill_value=False) | gap)
    t = f.index[start.values]
    return t[t.month.isin(months)]


def onset_window_days(on: pd.DatetimeIndex, lags=ONSET_MAP_LAGS) -> pd.DatetimeIndex:
    """Every day onset + lag, lag in lags[0]..lags[1], for every onset (a day in the
    windows of two onsets is listed twice: each onset weighs the same)."""
    off = pd.to_timedelta(np.arange(lags[0], lags[1] + 1), "D")
    return pd.DatetimeIndex(np.concatenate([np.asarray(t + off) for t in on])) if len(on) else \
        pd.DatetimeIndex([])


def area_fraction(flags: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """
    Area-weighted share of the points that are True, per day.

    flags : (day, point) bool; weights : (point,), e.g. cos(lat) of the land
    points of a box. Returns (day,), in [0, 1].
    """
    w = np.asarray(weights, dtype=np.float64)
    return flags.astype(np.float64) @ w / w.sum()


def season_metrics(anom: np.ndarray, thr: np.ndarray, doy: np.ndarray,
                   min_duration: int = MIN_DURATION) -> dict[str, np.ndarray]:
    """
    Heatwave metrics for one year.

    anom, thr : (day, point) daily Tmax anomaly and its threshold for every
                day of that year's data (any calendar days; only those inside
                the detection window are used).
    doy       : (day,) 365-day-calendar day of year, consecutive.

    Returns per point:
      hwd   number of JJA days that belong to a heatwave
      hwn   number of heatwave events with at least one day in JJA
      hwcum cumulative heat: sum of the Tmax anomaly over JJA heatwave days (degC day)
      hwmax longest heatwave (full length, days) with at least one day in JJA
      hwpeak hottest JJA heatwave day: its Tmax anomaly (degC; NaN if none)
      hwexcess excess heat: sum over JJA heatwave days of the anomaly ABOVE the
            threshold (degC day) -- the cumulative-heat definition of
            Perkins-Kirkpatrick & Lewis (2020), counting only heat beyond the
            90th percentile rather than beyond the climatological mean
      onset first heatwave day in the May-Sep detection window (day of year; NaN if none)
    """
    win = (doy >= DETECT_DOY[0]) & (doy <= DETECT_DOY[1])
    if np.any(np.diff(doy[win]) != 1):
        raise ValueError("detection window is not a consecutive daily series")
    a, th, d = anom[win], thr[win], doy[win]

    hot = a > th                          # NaN compares False
    rl = run_length(hot)
    hw = rl >= min_duration

    jja = (d >= JJA_DOY[0]) & (d <= JJA_DOY[1])
    hw_jja = hw[jja]

    # an event is counted for JJA if it starts in JJA, or is already running on 1 June
    start = hw & ~np.vstack([np.zeros((1,) + hw.shape[1:], bool), hw[:-1]])
    start_jja = start[jja]
    hwn = start_jja.sum(0) + (hw_jja[0] & ~start_jja[0])

    any_hw = hw.any(0)
    onset = np.where(any_hw, d[np.argmax(hw, axis=0)], np.nan)

    return {
        "hwd": hw_jja.sum(0).astype(np.int16),
        "hwn": hwn.astype(np.int16),
        "hwcum": np.where(hw_jja, a[jja], 0.0).sum(0),
        "hwmax": np.where(hw_jja, rl[jja], 0).max(0).astype(np.int16),
        "hwpeak": np.where(hw_jja.any(0), np.where(hw_jja, a[jja], -np.inf).max(0), np.nan),
        "hwexcess": np.where(hw_jja, a[jja] - th[jja], 0.0).sum(0),
        "onset": onset,
    }
