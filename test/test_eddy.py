"""Tests for the band-pass filter, EKE and Eady growth rate in src/eddy.py."""
import sys

import numpy as np
import pandas as pd
import pytest
import xarray as xr

sys.path.insert(0, "/work/mh0033/m300883/North_Atlantic_SST_pattern")
import src.eddy as ed


def test_bandpass_weights_response():
    w = ed.lanczos_bandpass_weights()
    assert len(w) == 61
    assert abs(w.sum()) < 0.01  # rejects the mean
    r = ed.response(w, [3.0, 5.0, 10.0, 30.0, 90.0])
    assert np.all(np.abs(r[:2] - 1) < 0.05)  # synoptic periods pass
    assert abs(r[2] - 0.5) < 0.05  # half power... half amplitude at the cutoff
    assert np.all(np.abs(r[3:]) < 0.02)  # low frequencies are removed


def _series(period, n=153):
    t = pd.date_range("2003-05-01", periods=n, freq="D")
    x = np.sin(2 * np.pi * np.arange(n) / period)
    return xr.DataArray(np.stack([x, 2 * x + 5])[..., None], dims=("lat", "time", "lon"),
                        coords=dict(time=t, lat=[40.5, 50.5], lon=[0.0]))


def test_bandpass_on_series():
    hi = ed.bandpass(_series(5.0))
    lo = ed.bandpass(_series(30.0))
    assert hi.dims == ("lat", "time", "lon")
    assert hi.isel(time=slice(0, 30)).isnull().all() and hi.isel(time=slice(-30, None)).isnull().all()
    inner = slice(30, -30)
    x = _series(5.0).isel(time=inner)
    # the 5-day wave passes (the constant offset of row 2 is removed), the 30-day one does not
    np.testing.assert_allclose(hi.isel(time=inner, lat=0), x.isel(lat=0), atol=0.05)
    np.testing.assert_allclose(hi.isel(time=inner, lat=1), 2 * x.isel(lat=0), atol=0.1)
    assert float(np.abs(lo.isel(time=inner)).max()) < 0.05


def test_eke():
    u = xr.DataArray(3.0); v = xr.DataArray(4.0)
    assert float(ed.eke(u, v)) == 12.5


def _profile(lat=45.0, shear=3e-3, n=1.2e-2, theta850=300.0, u850=10.0):
    """
    Three levels (925, 850, 700 hPa) of a profile with constant shear dU/dz and
    constant N: theta = theta850 exp(N^2 (z - z850) / g).
    """
    plev = np.array([92500.0, 85000.0, 70000.0])
    z = np.array([800.0, 1500.0, 3100.0])
    u = u850 + shear * (z - 1500.0)
    theta = theta850 * np.exp(n ** 2 * (z - 1500.0) / ed.G)
    t = theta * (plev / ed.P0) ** ed.KAPPA
    da = lambda x: xr.DataArray(x[:, None, None], dims=("plev", "lat", "lon"),
                                coords=dict(plev=plev, lat=[lat], lon=[0.0]))
    return da(u), da(z), da(t)


def test_eady_growth_rate_analytic():
    shear, n, lat = 3e-3, 1.2e-2, 45.0
    u, z, t = _profile(lat, shear, n)
    out = ed.eady_growth_rate(u, z, t).squeeze()
    f = 2 * ed.OMEGA * np.sin(np.deg2rad(lat))
    want = 0.3098 * f * shear / n
    got = float(out.eady_growth_rate.sel(plev=85000.0))
    # exact for U; for theta the 925-700 hPa secant of an exponential, on a
    # layer asymmetric about 850 hPa (-700 m / +1600 m), overestimates N^2 by
    # ~N^2/g * 900 m / 2 = 0.66 %, so the rate is ~0.33 % low
    assert got == pytest.approx(want, rel=1e-2)
    assert float(out.dudz.sel(plev=85000.0)) == pytest.approx(shear, rel=1e-12)


def test_eady_matches_easyclimate_discretisation():
    """At 850 hPa: (u700 - u925) / (z700 - z925), N from (theta700 - theta925)."""
    rng = np.random.default_rng(0)
    u, z, t = _profile()
    u = u + rng.normal(0, 1, u.shape)
    t = t + rng.normal(0, 0.3, t.shape)
    out = ed.eady_growth_rate(u, z, t).sel(plev=85000.0).squeeze()
    th = t * (ed.P0 / t.plev) ** ed.KAPPA
    dzv = float(z[2, 0, 0] - z[0, 0, 0])
    dudz = float(u[2, 0, 0] - u[0, 0, 0]) / dzv
    n2 = ed.G / float(th[1, 0, 0]) * float(th[2, 0, 0] - th[0, 0, 0]) / dzv
    f = 2 * ed.OMEGA * np.sin(np.deg2rad(45.0))
    want = 0.3098 * abs(f) * abs(dudz) / np.sqrt(n2)
    assert float(out.eady_growth_rate) == pytest.approx(want, rel=1e-12)


def test_eady_unstable_is_nan():
    u, z, t = _profile(n=1.2e-2)
    # make theta decrease with height: a superadiabatic 925-700 hPa layer
    th = xr.DataArray([305.0, 302.0, 300.0], dims="plev", coords=dict(plev=t.plev))
    t = (th * (t.plev / ed.P0) ** ed.KAPPA).broadcast_like(t)
    out = ed.eady_growth_rate(u, z, t).sel(plev=85000.0).squeeze()
    assert bool(out.eady_growth_rate.isnull().all())
    assert float(out.n2) < 0
