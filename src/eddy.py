"""
Synoptic eddy diagnostics on daily pressure-level data: the 2-10 day band-pass
filter, eddy kinetic energy, and the maximum Eady growth rate.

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
"""

from __future__ import annotations

import numpy as np
import xarray as xr
from scipy.ndimage import convolve1d

OMEGA = 7.292e-5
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
