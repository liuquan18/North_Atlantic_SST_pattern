"""Tests for src/daily_anomaly.py: smoothed calendar-day climatology."""
import sys

import numpy as np
import pandas as pd
import pytest
import xarray as xr

sys.path.insert(0, "/work/mh0033/m300883/North_Atlantic_SST_pattern")
import src.daily_anomaly as da
import src.heatwave as hw


def _record(years=range(1985, 2027)):
    """April-October days of each year, as the daily products hold them."""
    t = pd.DatetimeIndex(np.concatenate(
        [pd.date_range(f"{y}-04-01", f"{y}-10-31", freq="D") for y in years]))
    return t, hw.noleap_doy(t)


def test_running_mean_keeps_a_linear_ramp():
    """A linear seasonal ramp passes a centred running mean unchanged, so
    smoothing does not bias the steep part of the seasonal cycle."""
    c = np.full((366, 1), np.nan)
    c[91:305, 0] = 0.1 * np.arange(91, 305)
    out = da.running_mean_doy(c, 31)
    assert np.allclose(out[121:274, 0], c[121:274, 0]), "1 May..30 Sep exact for a ramp"


def test_running_mean_edges_need_half_window():
    c = np.full((366, 1), np.nan)
    c[91:305] = 1.0
    out = da.running_mean_doy(c, 31)
    # doy 91 has days 91..106 in its window: 16 of 31 > half -> kept
    assert out[91, 0] == 1.0 and np.isnan(out[90, 0]) and np.isnan(out[76, 0])


def test_smooth_doy_keeps_a_parabola_and_averages_noise():
    """The summer peak (locally a parabola) must survive the smoothing exactly;
    a running mean would cut it by c (L^2-1)/12."""
    d = np.arange(366, dtype=float)
    c = np.full((366, 2), np.nan)
    c[91:305, 0] = 20 - 1e-3 * (d[91:305] - 210) ** 2
    rng = np.random.default_rng(0)
    c[91:305, 1] = rng.normal(size=214)
    out = da.smooth_doy(c, 31)
    assert np.allclose(out[121:274, 0], c[121:274, 0]), "parabola exact on 1 May..30 Sep"
    # SG order 2 over 31 points keeps ~ (3(3L^2-7)/(4L(L^2-4)))^.5 ~ 0.27 of white noise
    assert out[121:274, 1].std() < 0.4, "noise reduced"
    assert np.isnan(out[90]).all() and np.isnan(out[:, 1][:76]).all()


def test_anomaly_removes_seasonal_cycle_keeps_year_offsets():
    """Seasonal cycle out, interannual signal in: a year shifted by +2 keeps
    +2 everywhere (it is not in the reference period)."""
    t, doy = _record()
    season = 15 + 8 * np.sin(2 * np.pi * (doy - 110) / 365)
    x = np.repeat(season[:, None], 3, axis=1)
    x[t.year == 2026] += 2.0
    x[:, 2] = np.nan                                   # an all-land column
    anom, clim = da.daily_anomaly(x, doy, da.ref_mask(t.year))
    may_sep = (doy >= 121) & (doy <= 273)
    # a running mean would leak A k^2 (L^2-1)/24 = 0.095 here (8 degC swing);
    # the local quadratic leaves only the quartic term, < 0.002
    ref = (t.year >= 1991) & (t.year <= 2020)
    assert np.abs(anom[ref & may_sep, :2]).max() < 0.002, "curvature leak below 0.002"
    assert np.allclose(anom[(t.year == 2026) & may_sep, :2], 2.0, atol=0.002)
    assert np.isnan(anom[:, 2]).all() and np.isnan(clim[:, 2]).all()


def test_ref_mask_requires_complete_period():
    t, _ = _record(range(1995, 2021))
    try:
        da.ref_mask(t.year)
    except ValueError:
        return
    raise AssertionError("1991-1994 missing must raise")


def _may_sep(years, *waves):
    """1 May - 30 Sep of each year, as the stored products; one column per wave."""
    t = pd.DatetimeIndex(np.concatenate(
        [pd.date_range(f"{y}-05-01", f"{y}-09-30", freq="D") for y in years]))
    n = np.arange(len(t))
    x = np.stack([w(t, n) for w in waves], axis=1)
    return xr.DataArray(x, dims=("time", "lon"), coords=dict(time=t, lon=np.arange(len(waves))))


def test_synoptic_passes_weather_removes_summer_means():
    """A 5-day wave passes, a 30-day wave and each summer's own offset (an
    interannual step of 10) are removed; Lanczos 61 weights: response 0.99..1.01
    at 5 days, < 0.02 beyond 30 days (test_eddy), weight sum < 0.01."""
    x = _may_sep([2000, 2001, 2002],
                 lambda t, n: np.sin(2 * np.pi * n / 5),
                 lambda t, n: np.sin(2 * np.pi * n / 30),
                 lambda t, n: 10.0 * (t.year == 2001))
    y = da.synoptic(x)
    jja = y.time.dt.month.isin([6, 7, 8])
    np.testing.assert_allclose(y[jja, 0], x[jja, 0], atol=0.05, err_msg="5-day wave passes")
    assert float(np.abs(y[jja, 1]).max()) < 0.05, "30-day wave removed"
    assert float(np.abs(y[jja, 2]).max()) < 0.1, "summer offset of 10 removed (weight sum < 0.01)"


def test_synoptic_filters_each_summer_alone():
    """JJA complete; the 30 days at each end of every summer are NaN rather than
    computed across the 30 Sep -> 1 May jump into the neighbouring summer."""
    x = _may_sep([2000, 2001], lambda t, n: np.sin(2 * np.pi * n / 5))
    y = da.synoptic(x)
    jja = y.time.dt.month.isin([6, 7, 8])
    assert not bool(y[jja].isnull().any()), "June-August complete"
    edge = ((y.time.dt.month == 5) & (y.time.dt.day <= 30)) | (y.time.dt.month == 9)
    assert bool(y[edge].isnull().all()) and int(edge.sum()) == 2 * (30 + 30)
    assert not bool(y[~edge].isnull().any())
    assert bool(y.sel(time="2001-05-31").notnull().all()), "31 May is 30 days in: kept"


def test_synoptic_rejects_a_gap():
    x = _may_sep([2000], lambda t, n: np.sin(2 * np.pi * n / 5)).drop_sel(time="2000-07-04")
    with pytest.raises(ValueError):
        da.synoptic(x)
