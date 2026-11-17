"""
JJA-mean EP flux of the synoptic (2-10 day) transient eddies at 300 hPa and
its divergence, from ERA5, 1940-2026.

The 3-D localized form of Trenberth (1986) (src/eddy.py ep_flux_divergence):

    E   = ( 1/2 (v'^2 - u'^2),  -u'v',  f v'theta' / (dtheta/dp) )
    div = 1/(a cos phi) dE_x/dlambda + 1/(a cos^2 phi) d(cos^2 phi E_y)/dphi + dE_p/dp

whose meridional and vertical terms are those of EP_flux() in
liuquan18/NAO_eddy_mean_flow_feedback; the three terms are written separately
(div_x, div_y, div_p) so either convention can be rebuilt.

  * u', v', theta': daily means of 1 May - 30 Sep band-passed to 2-10 days
    with the 61-weight Lanczos filter of the EKE (src/eddy.py), so June-August
    is free of edge effects; the covariances are their JJA means.
  * dtheta/dp: of the summer's own JJA mean theta, from 200, 250, 300, 400
    and 500 hPa (second-order differences on the uneven levels).
  * dE_p/dp at 300 hPa: from 250, 300 and 400 hPa, the plev19 neighbours of
    300 hPa (ERA5's 350 hPa is not used), as on MPI-GE.

Input:  ${WORK_BASE}/era5_daily_pl_ep/{u,v,t}/ (pre_process/13_era5_daily_pl.sh ep)
Output: data/circulation/era5_jja_epflux300_1deg.nc
"""
import importlib.util
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import xarray as xr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import src.eddy as ed
import src.pattern_2026 as p2

_spec = importlib.util.spec_from_file_location("eke500", ROOT / "scripts" / "EKE" / "01_era5_eke500.py")
eke500 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(eke500)

SRC = Path("/scratch/m/m300883/nalt2026/era5_daily_pl_ep")
OUT = p2.PROJECT_ROOT / "data" / "circulation" / "era5_jja_epflux300_1deg.nc"
YEARS = eke500.YEARS
MONTHS = eke500.MONTHS
LEVEL = 30000.0
FLUX_LEVELS = [25000.0, 30000.0, 40000.0]
THETA_LEVELS = [20000.0, 25000.0, 30000.0, 40000.0, 50000.0]


def jja(x):
    return x.sel(time=x.time.dt.month.isin([6, 7, 8]))


def ep_year(year):
    u = eke500.read_daily("u", year, MONTHS, LEVEL, src=SRC)
    v = eke500.read_daily("v", year, MONTHS, FLUX_LEVELS, src=SRC)
    theta = ed.potential_temperature(eke500.read_daily("t", year, MONTHS, THETA_LEVELS, src=SRC))
    up = jja(ed.bandpass(u))
    vp = jja(ed.bandpass(v))
    thp = jja(ed.bandpass(theta.sel(plev=FLUX_LEVELS)))
    if up.sizes["time"] != 92 or bool(up.isnull().any() | vp.isnull().any() | thp.isnull().any()):
        raise ValueError(f"{year}: JJA eddies incomplete")
    v300 = vp.sel(plev=LEVEL, drop=True)
    cov = dict(uu=(up ** 2).mean("time"), vv=(v300 ** 2).mean("time"),
               uv=(up * v300).mean("time"), vth=(vp * thp).mean("time"))
    theta_p = jja(theta).mean("time").differentiate("plev", edge_order=2).sel(plev=FLUX_LEVELS)
    out = ed.ep_flux_divergence(**cov, theta_p=theta_p, level=LEVEL)
    out["vth300"] = cov["vth"].sel(plev=LEVEL, drop=True).assign_attrs(units="K m s-1")
    return out.drop_vars("plev", errors="ignore").astype("float32")


def main():
    with ProcessPoolExecutor(max_workers=16) as pool:
        parts = list(pool.map(ep_year, YEARS))
    ds = xr.concat(parts, "year").assign_coords(year=list(YEARS))
    ds.attrs = dict(
        title="JJA EP flux of 2-10 day transient eddies at 300 hPa (Trenberth 1986, 3-D localized)",
        method="E = (0.5 (v'^2 - u'^2), -u'v', f v'theta'/(dtheta/dp)); div = div_x + div_y + div_p "
               "with div_y = 1/(a cos^2) d(cos^2 E_y)/dphi; eddies: daily means band-passed 2-10 days "
               "(61-weight Lanczos, May-Sep), covariances averaged over Jun-Aug; dtheta/dp of the JJA "
               "mean theta (200-500 hPa); dE_p/dp from 250, 300, 400 hPa; a = 6371 km",
        source="ERA5 daily pressure levels (/pool/data/ERA5/E5/pl/an/1D, Sep 2026 ERA5T), "
               "conservatively remapped to 1 deg (pre_process/13_era5_daily_pl.sh ep)")
    ds.to_netcdf(OUT)
    clim = ds.sel(year=slice(*p2.CLIM_PERIOD)).mean("year")
    print(f"wrote {OUT}: {dict(ds.sizes)}")
    for v in ("div", "div_x", "div_y", "div_p"):
        box = clim[v].sel(lon=slice(-80, 40), lat=slice(20, 60))
        print(f"  1991-2020 JJA {v:6s}: min {float(box.min()):+6.2f}, max {float(box.max()):+6.2f} m/s/day")


if __name__ == "__main__":
    main()
