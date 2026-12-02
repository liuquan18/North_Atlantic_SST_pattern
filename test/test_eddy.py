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


def _grid(field):
    lat = np.arange(10.5, 80, 1.0)
    lon = np.arange(-100.0, 61.0, 1.0)
    lat2, lon2 = np.meshgrid(np.deg2rad(lat), np.deg2rad(lon), indexing="ij")
    return xr.DataArray(field(lat2, lon2), dims=("lat", "lon"), coords=dict(lat=lat, lon=lon))


def _ep(uu=None, vv=None, uv=None, vth=None, theta_p=None):
    zero = _grid(lambda p, l: 0 * p)
    plev = xr.DataArray([25000.0, 30000.0, 40000.0], dims="plev", coords=dict(plev=[25000.0, 30000.0, 40000.0]))
    vth = (0 * plev + zero) if vth is None else vth
    theta_p = (0 * plev + zero - 1e-3) if theta_p is None else theta_p
    return ed.ep_flux_divergence(zero if uu is None else uu, zero if vv is None else vv,
                                 zero if uv is None else uv, vth, theta_p, level=30000.0)


def test_ep_divergence_meridional():
    """E_y = c: div_y = (1 / (a cos^2)) d(c cos^2)/dphi = -2 c tan(phi) / a."""
    c = 20.0
    out = _ep(uv=_grid(lambda p, l: -c + 0 * p))
    want = _grid(lambda p, l: -2 * c * np.tan(p) / ed.A_EARTH * 86400)
    inner = dict(lat=slice(12, 78))
    np.testing.assert_allclose(out.div_y.sel(inner), want.sel(inner), rtol=1e-3)
    # cos^-2 profile carries no divergence
    out = _ep(uv=_grid(lambda p, l: -c / np.cos(p) ** 2))
    assert float(np.abs(out.div_y.sel(inner)).max()) < 1e-3 * c / ed.A_EARTH * 86400 * 10


def test_ep_divergence_zonal():
    """E_x = sin(lambda): div_x = cos(lambda) / (a cos phi)."""
    out = _ep(vv=_grid(lambda p, l: 2 * np.sin(l)))
    want = _grid(lambda p, l: np.cos(l) / (ed.A_EARTH * np.cos(p)) * 86400)
    inner = dict(lon=slice(-98, 58))
    np.testing.assert_allclose(out.div_x.sel(inner), want.sel(inner), rtol=1e-3, atol=1e-8)
    np.testing.assert_allclose(out.ex, 0.5 * 2 * np.sin(np.deg2rad(out.lon)).broadcast_like(out.ex))


def test_ep_divergence_vertical():
    """v'theta' = alpha p, constant dtheta/dp: E_p = f alpha p / theta_p, div_p = f alpha / theta_p."""
    alpha, thp = 2e-5, -5e-4
    plev = xr.DataArray([25000.0, 30000.0, 40000.0], dims="plev", coords=dict(plev=[25000.0, 30000.0, 40000.0]))
    zero = _grid(lambda p, l: 0 * p)
    out = _ep(vth=alpha * plev + zero, theta_p=thp + 0 * plev + zero)
    f = 2 * ed.OMEGA * np.sin(np.deg2rad(out.lat))
    np.testing.assert_allclose(out.div_p, (f * alpha / thp * 86400).broadcast_like(out.div_p), rtol=1e-10)
    np.testing.assert_allclose(out.div, out.div_p)
    np.testing.assert_allclose(out.ep, (f * alpha * 30000.0 / thp).broadcast_like(out.ep), rtol=1e-10)


# --- eddy heat flux: d2/dy2, running mean, zonal anomaly, theta_e ---

def _lat_field(lat, f):
    """f(y) on `lat` (deg), y = a phi, with a dummy lon axis: (lat, lon)."""
    y = ed.A_EARTH * np.deg2rad(np.asarray(lat, float))
    return xr.DataArray(np.repeat(f(y)[:, None], 3, axis=1), dims=("lat", "lon"),
                        coords=dict(lat=lat, lon=[0.0, 1.0, 2.0]))


@pytest.mark.parametrize("lat", [np.arange(0.5, 90, 1.0), np.array([10.0, 11.0, 13.0, 16.5, 20.0, 21.0]),
                                 np.arange(89.5, 0, -1.0)])
def test_d2dy2_quadratic_exact(lat):
    """f = c y^2 has d2f/dy2 = 2c exactly, also on uneven and descending latitudes."""
    c = 3e-12
    out = ed.d2dy2(_lat_field(lat, lambda y: c * y ** 2))
    assert out.dims == ("lat", "lon")
    assert out.isel(lat=[0, -1]).isnull().all()
    np.testing.assert_allclose(out.isel(lat=slice(1, -1)), 2 * c, rtol=1e-9)


def test_d2dy2_sine():
    """f = sin(phi) = sin(y / a): d2f/dy2 = -sin(phi) / a^2."""
    lat = np.arange(0.5, 90, 1.0)
    out = ed.d2dy2(_lat_field(lat, lambda y: np.sin(y / ed.A_EARTH)))
    want = -np.sin(np.deg2rad(lat))[:, None] / ed.A_EARTH ** 2
    np.testing.assert_allclose(out.isel(lat=slice(1, -1)), np.broadcast_to(want, out.shape)[1:-1],
                               rtol=1e-3)


def test_d2dy2_linear_in_time():
    """d2/dy2 of the time mean = time mean of d2/dy2 (the shortcut taken for JJA means)."""
    rng = np.random.default_rng(1)
    da = xr.DataArray(rng.normal(size=(10, 20, 4)), dims=("time", "lat", "lon"),
                      coords=dict(lat=np.arange(30.5, 50, 1.0)))
    np.testing.assert_allclose(ed.d2dy2(da.mean("time")), ed.d2dy2(da).mean("time"), rtol=1e-10)


def test_running_mean():
    n = 153
    t = pd.date_range("2003-05-01", periods=n, freq="D")
    const = xr.DataArray(np.full(n, 4.0), dims="time", coords=dict(time=t))
    rm = ed.running_mean(const)
    assert rm.isel(time=slice(0, 15)).isnull().all() and rm.isel(time=slice(-14, None)).isnull().all()
    assert rm.isel(time=slice(15, -14)).notnull().all()
    np.testing.assert_allclose(rm.isel(time=slice(15, -14)), 4.0)
    # a 30-day wave averages out over exactly one period; June-August is whole
    wave = const.copy(data=np.sin(2 * np.pi * np.arange(n) / 30.0))
    rw = ed.running_mean(wave)
    jja = rw.sel(time=rw.time.dt.month.isin([6, 7, 8]))
    assert jja.notnull().all()
    assert float(np.abs(jja).max()) < 1e-10


def _zonal(field, lat=(40.5, 50.5)):
    lon = np.arange(-179.5, 180, 1.0)
    lam = np.deg2rad(lon)
    return xr.DataArray(np.stack([field(lam)] * len(lat)), dims=("lat", "lon"),
                        coords=dict(lat=list(lat), lon=lon))


def test_zonal_anomaly_and_stationary_flux():
    """v = A cos(k lambda) + c, theta = B cos(k lambda) + d: [v* theta*] = A B / 2."""
    A, B, k = 3.0, 2.0, 4
    v = _zonal(lambda l: A * np.cos(k * l) + 1.5)
    th = _zonal(lambda l: B * np.cos(k * l) + 300.0)
    vs, ths = ed.zonal_anomaly(v), ed.zonal_anomaly(th)
    np.testing.assert_allclose(vs.mean("lon"), 0, atol=1e-12)
    np.testing.assert_allclose(ths.mean("lon"), 0, atol=1e-10)
    np.testing.assert_allclose((vs * ths).mean("lon"), A * B / 2, rtol=1e-10)


def test_zonal_anomaly_mask():
    """Masked cells are NaN and do not enter the zonal mean."""
    x = _zonal(lambda l: 1.0 + 0 * l)
    x[0, 10] = 1e6  # below ground, e.g. an extrapolated value
    mask = xr.zeros_like(x, dtype=bool)
    mask[0, 10] = True
    out = ed.zonal_anomaly(x, mask=mask)
    assert np.isnan(out[0, 10])
    assert int(out.isnull().sum()) == 1
    np.testing.assert_allclose(out.fillna(0), 0, atol=1e-12)


def test_equivalent_potential_temperature():
    plev = [85000.0]
    da = lambda x: xr.DataArray([x], dims="plev", coords=dict(plev=plev))
    t = da(290.0)
    theta = ed.potential_temperature(t)
    np.testing.assert_allclose(ed.equivalent_potential_temperature(t, da(0.0)), theta, rtol=1e-12)
    want = 290.0 * (1e5 / 85000.0) ** (287.0 / 1005.7) * np.exp(2.5e6 * (0.01 / 0.99) / (1004.67 * 290.0))
    got = float(ed.equivalent_potential_temperature(t, da(0.01))[0])
    np.testing.assert_allclose(got, want, rtol=1e-12)
    assert 330 < got < 340  # ~ theta + L r / cp ~ 303.6 + 25 K
