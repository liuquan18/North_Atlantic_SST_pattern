"""
Synoptic eddy diagnostics on daily pressure-level data: the 2-10 day band-pass
filter, eddy kinetic energy, the maximum Eady growth rate, and the 3-D
localized Eliassen-Palm flux of transient eddies and its divergence
(ep_flux_divergence, Trenberth 1986).

Eady growth rate
----------------
The formula and its discretisation follow `easyclimate.core.eddy.
calc_eady_growth_rate`, which the reference script
(liuquan18/NAO_eddy_mean_flow_feedback, script/1large_scale_flow/
4eady_growth_rate.py) applies to daily MPI-GE u, zg and ta on CMIP6 plev19
(easyclimate is not in this project's environment, so it is reimplemented):

    sigma = 0.3098 |f| |dU/dz| / N,   N^2 = (g / theta) dtheta/dz,
    theta = T (p0 / p)^kappa,          kappa = 287 / 1005.7,  p0 = 1000 hPa

Vertical derivatives are `np.gradient` over the level *index* (second-order
centred inside, edge_order=2 at the ends) of both the field and z, so that
d/dz = (d/di) / (dz/di): at an inner level k, dU/dz = (U[k+1] - U[k-1]) /
(z[k+1] - z[k-1]). With the levels 925, 850 and 700 hPa that is the 925-700
hPa layer at 850 hPa, exactly the reference on plev19. Lindzen and Farrell
(1980); Hoskins and Valdes (1990). As easyclimate stresses, the rate is
non-linear and must be computed from daily (not time-mean) fields and then
averaged. Where N^2 <= 0 (dry-adiabatic or unstable layer) N is undefined and
the rate is NaN, as `np.sqrt` makes it in easyclimate.

Band-pass filter
----------------
A Lanczos filter (Duchon 1979) with 61 weights (30 days each side). The pass
band is periods of 2-10 days; with daily data 2 days is the Nyquist period, so
the filter is in effect a 10-day high-pass. The first and last 30 days of the
input are NaN: filtering 1 May - 30 September leaves June-August whole.

Eddy heat flux and its second meridional derivative
---------------------------------------------------
As script/1large_scale_flow/7second_derivative_heat.py of the reference, for
transient eddies (2-10 day band-pass, above) and stationary eddies: the zonal
anomaly (`zonal_anomaly`, over the full latitude circle) of the 30-day
centred running mean (`running_mean`; the reference low-passes at 30 days).
`d2dy2` is metpy's `second_derivative` along y = a phi; being linear, it may be
applied to the time-mean flux instead of each day. With the flux convergence
alone, d/dt(dtheta/dy) = -d2(v'theta')/dy2, so by thermal wind a positive value
means the eddies sharpen the westerly shear. `equivalent_potential_temperature`
is the reference's theta exp(L r / (cp T)) (src/dynamics/EP_flux.py there).
"""

from __future__ import annotations

import numpy as np
import xarray as xr
from scipy.ndimage import convolve1d

OMEGA = 7.292e-5
A_EARTH = 6371000.0  # m, as a0 in liuquan18/NAO_eddy_mean_flow_feedback EP_flux.py
G = 9.81  # as passed to calc_eady_growth_rate by the reference script
KAPPA = 287.0 / 1005.7
P0 = 100000.0  # Pa
EADY_FACTOR = 0.3098
NWTS = 61


def lanczos_lowpass_weights(nwts: int, cutoff: float) -> np.ndarray:
    """
    Lanczos low-pass weights (Duchon 1979), `nwts` odd, `cutoff` in cycles per
    time step (0 < cutoff <= 0.5). The weights sum to ~1.
    """
    if nwts % 2 != 1:
        raise ValueError("nwts must be odd")
    half = nwts // 2
    n = half + 1  # the sigma factor vanishes at |k| = n, just outside the window
    k = np.arange(1, half + 1)
    sigma = np.sin(np.pi * k / n) / (np.pi * k / n)
    wk = np.sin(2 * np.pi * cutoff * k) / (np.pi * k) * sigma
    return np.r_[wk[::-1], 2 * cutoff, wk]


def lanczos_bandpass_weights(nwts: int = NWTS, long_period: float = 10.0,
                             short_period: float = 2.0) -> np.ndarray:
    """
    Lanczos band-pass weights passing periods between `short_period` and
    `long_period` (in time steps): the difference of two low-pass filters.
    For short_period = 2 (Nyquist) the first is the identity, so this is a
    high-pass at `long_period`.
    """
    return (lanczos_lowpass_weights(nwts, 1.0 / short_period)
            - lanczos_lowpass_weights(nwts, 1.0 / long_period))


def response(weights: np.ndarray, period: np.ndarray | float) -> np.ndarray:
    """Amplitude response of symmetric weights at `period` (time steps)."""
    half = len(weights) // 2
    k = np.arange(-half, half + 1)
    f = 1.0 / np.atleast_1d(np.asarray(period, float))
    return (weights[None, :] * np.cos(2 * np.pi * f[:, None] * k[None, :])).sum(1)


def bandpass(da: xr.DataArray, dim: str = "time", nwts: int = NWTS,
             long_period: float = 10.0, short_period: float = 2.0) -> xr.DataArray:
    """
    2-10 day (default) Lanczos band-pass of `da` along `dim`, which must be a
    gap-free daily axis. The nwts // 2 steps at each end are NaN.
    """
    w = lanczos_bandpass_weights(nwts, long_period, short_period)
    half = nwts // 2
    if da.sizes[dim] <= 2 * half:
        raise ValueError(f"{dim} has {da.sizes[dim]} steps, fewer than the {nwts} weights")

    def _filt(x):
        y = convolve1d(np.asarray(x, np.float64), w, axis=-1, mode="constant", cval=0.0)
        y[..., :half] = np.nan
        y[..., -half:] = np.nan
        return y.astype(x.dtype if np.issubdtype(x.dtype, np.floating) else np.float64)

    out = xr.apply_ufunc(_filt, da, input_core_dims=[[dim]], output_core_dims=[[dim]],
                         dask="parallelized", output_dtypes=[da.dtype])
    out = out.transpose(*da.dims)
    out.attrs = dict(da.attrs, filter=f"Lanczos band-pass {short_period:g}-{long_period:g} "
                     f"time steps, {nwts} weights (Duchon 1979)")
    return out


def eke(u_prime: xr.DataArray, v_prime: xr.DataArray) -> xr.DataArray:
    """Eddy kinetic energy 0.5 (u'^2 + v'^2) of band-passed winds (m2 s-2)."""
    out = 0.5 * (u_prime ** 2 + v_prime ** 2)
    out.name = "eke"
    out.attrs = dict(units="m2 s-2", long_name="eddy kinetic energy")
    return out


def potential_temperature(t: xr.DataArray, dim: str = "plev") -> xr.DataArray:
    """theta = T (p0 / p)^kappa, p from the coordinate `dim` in Pa."""
    return t * (P0 / t[dim].astype(float)) ** KAPPA


def ep_flux_divergence(uu: xr.DataArray, vv: xr.DataArray, uv: xr.DataArray,
                       vth: xr.DataArray, theta_p: xr.DataArray, level: float,
                       dim: str = "plev", lat: str = "lat", lon: str = "lon") -> xr.Dataset:
    """
    3-D localized Eliassen-Palm flux of transient eddies (Trenberth 1986) at
    `level` and its divergence, from time-mean eddy covariances:

        E   = ( 1/2 (v'^2 - u'^2),  -u'v',  f v'theta' / (dtheta/dp) )
        div = 1/(a cos phi) dE_x/dlambda + 1/(a cos^2 phi) d(cos^2 phi E_y)/dphi + dE_p/dp

    E_y and E_p and their divergence are exactly those of EP_flux() in
    liuquan18/NAO_eddy_mean_flow_feedback (src/dynamics/EP_flux.py, whose
    (cos phi dF/dphi - 2 sin phi F) / (a cos phi) is the cos^2 form above);
    E_x adds the zonal part a regional map needs. Zonally averaged, div is the
    Edmon et al. (1980) EP flux divergence over a cos phi: an acceleration of
    the zonal wind (> 0: eddies drive westerlies).

    uu, vv, uv: u'u', v'v', u'v' at `level` (m2 s-2); vth: v'theta' (K m s-1)
    and theta_p: dtheta/dp of the time-mean theta (K Pa-1), both on at least
    three levels of `dim` (Pa) with `level` inside. Lat/lon in degrees on a
    regular grid. Returns ex, ey (m2 s-2), ep (m Pa s-2) at `level` and
    div_x, div_y, div_p, div in m s-1 day-1.
    """
    phi = np.deg2rad(uu[lat])
    cos = np.cos(phi)
    f = 2 * OMEGA * np.sin(phi)
    ex = 0.5 * (vv - uu)
    ey = -uv
    fp = f * vth / theta_p
    per_rad = 180.0 / np.pi  # d/d(degree) -> d/d(radian)
    div_x = ex.differentiate(lon, edge_order=2) * per_rad / (A_EARTH * cos)
    div_y = (cos ** 2 * ey).differentiate(lat, edge_order=2) * per_rad / (A_EARTH * cos ** 2)
    div_p = fp.differentiate(dim, edge_order=2).sel({dim: level}, drop=True)
    day = 86400.0
    out = xr.Dataset(dict(
        ex=ex.assign_attrs(units="m2 s-2", long_name="EP flux, zonal: (v'^2 - u'^2) / 2"),
        ey=ey.assign_attrs(units="m2 s-2", long_name="EP flux, meridional: -u'v'"),
        ep=fp.sel({dim: level}, drop=True).assign_attrs(
            units="m Pa s-2", long_name="EP flux, vertical: f v'theta' / (dtheta/dp)"),
        div_x=(div_x * day).assign_attrs(units="m s-1 day-1"),
        div_y=(div_y * day).assign_attrs(units="m s-1 day-1"),
        div_p=(div_p * day).assign_attrs(units="m s-1 day-1"),
    ))
    out["div"] = (out.div_x + out.div_y + out.div_p).assign_attrs(
        units="m s-1 day-1", long_name="EP flux divergence")
    return out.drop_vars(dim, errors="ignore")


def _dindex(da: xr.DataArray, dim: str) -> xr.DataArray:
    """np.gradient over the index of `dim` (edge_order=2), as easyclimate's calc_gradient."""
    return xr.apply_ufunc(lambda x: np.gradient(x, axis=-1, edge_order=2), da,
                          input_core_dims=[[dim]], output_core_dims=[[dim]]).transpose(*da.dims)


def eady_growth_rate(u: xr.DataArray, z: xr.DataArray, t: xr.DataArray,
                     dim: str = "plev", lat: str = "lat", g: float = G) -> xr.Dataset:
    """
    Maximum Eady growth rate (s-1) on every level of `dim`, from zonal wind u
    (m s-1), geopotential height z (m, not m2 s-2) and temperature t (K) on
    pressure levels in Pa, with at least three levels in a monotonic order.
    Use the value at an inner level (e.g. 850 hPa between 925 and 700 hPa).

    Returns eady_growth_rate, dudz (s-1) and n2 (N^2, s-2); the rate is NaN
    where n2 <= 0.
    """
    if u.sizes[dim] < 3:
        raise ValueError("need at least three levels")
    p = u[dim].astype(float)
    dz = _dindex(z, dim)
    dudz = _dindex(u, dim) / dz
    theta = t * (P0 / p) ** KAPPA
    n2 = g / theta * _dindex(theta, dim) / dz
    f = 2 * OMEGA * np.sin(np.deg2rad(u[lat]))
    egr = EADY_FACTOR * np.abs(f) * np.abs(dudz) / np.sqrt(n2.where(n2 > 0))
    return xr.Dataset(dict(
        eady_growth_rate=egr.transpose(*u.dims).assign_attrs(
            units="s-1", long_name="maximum Eady growth rate"),
        dudz=dudz.transpose(*u.dims).assign_attrs(units="s-1"),
        n2=n2.transpose(*u.dims).assign_attrs(units="s-2", long_name="Brunt-Vaisala frequency squared"),
    ))


# --- eddy heat flux: stationary eddies, equivalent potential temperature, d2/dy2 ---

L_V = 2.5e6  # J kg-1, latent heat of vaporisation, as L in the reference EP_flux.py
CP_EQ = 1004.67  # J kg-1 K-1, as cp in the reference EP_flux.py
RUN_WINDOW = 30  # days, running mean that defines the stationary eddies


def equivalent_potential_temperature(t: xr.DataArray, q: xr.DataArray,
                                     dim: str = "plev") -> xr.DataArray:
    """
    theta_e = theta exp(L r / (cp T)), r = q / (1 - q) the mixing ratio, from
    temperature t (K) and specific humidity q (kg kg-1) on pressure `dim` (Pa).
    The simple form of the reference (liuquan18/NAO_eddy_mean_flow_feedback,
    src/dynamics/EP_flux.py, equivalent_potential_temperature).
    """
    r = q / (1 - q)
    out = potential_temperature(t, dim) * np.exp(L_V * r / (CP_EQ * t))
    out.name = "theta_e"
    out.attrs = dict(units="K", long_name="equivalent potential temperature")
    return out


def running_mean(da: xr.DataArray, window: int = RUN_WINDOW, dim: str = "time") -> xr.DataArray:
    """
    Centred `window`-step running mean along `dim`; NaN where the window is
    incomplete. For an even window xarray centres step i on i - window//2 ...
    i + window//2 - 1 (30 days: 15 before, 14 after).
    """
    return da.rolling({dim: window}, center=True, min_periods=window).mean()


def zonal_anomaly(da: xr.DataArray, mask: xr.DataArray | None = None,
                  lon: str = "lon") -> xr.DataArray:
    """
    Departure from the zonal mean, da - [da], `lon` spanning the full latitude
    circle. Cells where `mask` is True (e.g. the level is below ground) are
    left out of [da] and are NaN in the result.
    """
    if mask is not None:
        da = da.where(~mask.astype(bool))
    return da - da.mean(lon, skipna=True)


def d2dy2(da: xr.DataArray, lat: str = "lat", radius: float = A_EARTH) -> xr.DataArray:
    """
    Second meridional derivative d2(da)/dy2, y = radius * latitude (rad), with
    the three-point stencil of metpy.calc.second_derivative (exact for a
    quadratic, also on uneven latitudes):

        2 (f[j+1] dy0 - f[j] (dy0 + dy1) + f[j-1] dy1) / (dy0 dy1 (dy0 + dy1)),
        dy0 = y[j] - y[j-1], dy1 = y[j+1] - y[j].

    The first and last latitude are NaN. Units: those of `da` per m2.
    """
    y = radius * np.deg2rad(np.asarray(da[lat].values, np.float64))
    if y.size < 3:
        raise ValueError(f"{lat} needs at least three points")
    dy0 = np.diff(y)[:-1]
    dy1 = np.diff(y)[1:]
    denom = dy0 * dy1 * (dy0 + dy1)

    def _d2(x):
        x = np.asarray(x, np.float64)
        out = np.full_like(x, np.nan)
        out[..., 1:-1] = 2 * (x[..., 2:] * dy0 - x[..., 1:-1] * (dy0 + dy1)
                              + x[..., :-2] * dy1) / denom
        return out

    out = xr.apply_ufunc(_d2, da, input_core_dims=[[lat]], output_core_dims=[[lat]],
                         dask="parallelized", output_dtypes=[np.float64])
    out = out.transpose(*da.dims)
    units = da.attrs.get("units")
    out.attrs = dict(units=f"{units} m-2" if units else "m-2",
                     long_name=f"d2/dy2 of {da.attrs.get('long_name', da.name or 'field')}")
    return out
