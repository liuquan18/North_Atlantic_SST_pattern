"""
JJA-mean maximum Eady growth rate at 850 hPa from ERA5, 1940-2026: the
lower-level baroclinicity.

As the reference calculation (liuquan18/NAO_eddy_mean_flow_feedback,
script/1large_scale_flow/4eady_growth_rate.py, i.e. easyclimate's
calc_eady_growth_rate on daily u, z, T; reimplemented in src/eddy.py):
sigma = 0.3098 |f| |dU/dz| / N from the daily means of every June-August day,
then averaged over the summer. At 850 hPa the vertical derivatives span the
925-700 hPa layer, the levels either side of 850 hPa on CMIP6 plev19 on which
the reference was run. Days with N^2 <= 0 in that layer have no rate; their
share is written as `frac_unstable`.

Where the 1991-2020 JJA mean surface pressure is below 925 hPa, the 925 hPa
level is below ground (ERA5 extrapolates it), and the rate is masked.

Also written, to tell shear from stability changes apart: the JJA means of
|dU/dz| and of N over the same layer.

Input:  ${WORK_BASE}/era5_daily_pl/{u,t,z}/<var>_<YYYY-MM>.nc (pre_process/13),
        data/circulation/era5_jja_sp_clim_1deg.nc
Output: data/circulation/era5_jja_egr850_1deg.nc
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import xarray as xr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import src.eddy as ed
import src.pattern_2026 as p2

_spec = importlib.util.spec_from_file_location("eke500", ROOT / "scripts" / "EKE" / "01_era5_eke500.py")
eke500 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(eke500)

DIR = p2.PROJECT_ROOT / "data" / "circulation"
OUT = DIR / "era5_jja_egr850_1deg.nc"
SP_CLIM = DIR / "era5_jja_sp_clim_1deg.nc"
YEARS = eke500.YEARS
LEVELS = [92500.0, 85000.0, 70000.0]
LEVEL = 85000.0
SP_MIN = 92500.0


def egr_year(year):
    u, z, t = (eke500.read_daily(v, year, (6, 7, 8), LEVELS) for v in ("u", "z", "t"))
    d = ed.eady_growth_rate(u, z, t, dim="plev").sel(plev=LEVEL, drop=True)
    return xr.Dataset(dict(
        egr850=(d.eady_growth_rate * 86400).mean("time"),
        frac_unstable=(d.n2 <= 0).mean("time"),
        dudz850=np.abs(d.dudz).mean("time") * 1e3,
        n850=np.sqrt(d.n2.where(d.n2 > 0)).mean("time") * 1e2,
    )).astype("float32")


def main():
    ds = xr.concat([egr_year(y) for y in YEARS], "year").assign_coords(year=list(YEARS))
    with xr.open_dataset(SP_CLIM) as sp:
        sp = sp["sp"].squeeze(drop=True).load()
    sp = sp.reindex_like(ds, method="nearest", tolerance=1e-3)
    below = sp < SP_MIN
    for v in ("egr850", "dudz850", "n850"):
        ds[v] = ds[v].where(~below)
    ds["below_ground_925"] = below.astype("int8")
    ds.egr850.attrs = dict(
        units="day-1", long_name="JJA mean maximum Eady growth rate at 850 hPa",
        method="0.3098 |f| |dU/dz| / N from daily means, 925-700 hPa centred differences "
               "(easyclimate calc_eady_growth_rate), averaged over Jun-Aug days with N^2 > 0; "
               f"masked where the {p2.CLIM_PERIOD[0]}-{p2.CLIM_PERIOD[1]} JJA surface pressure < 925 hPa")
    ds.frac_unstable.attrs = dict(units="1", long_name="fraction of JJA days with N^2 <= 0 at 850 hPa")
    ds.dudz850.attrs = dict(units="m s-1 km-1", long_name="JJA mean |dU/dz| at 850 hPa (925-700 hPa)")
    ds.n850.attrs = dict(units="1e-2 s-1", long_name="JJA mean N at 850 hPa (925-700 hPa), days N^2 > 0")
    ds["below_ground_925"].attrs = dict(long_name="1 where the 1991-2020 JJA surface pressure < 925 hPa")
    ds.attrs = dict(source="ERA5 daily pressure levels (/pool/data/ERA5/E5/pl/an/1D), conservatively "
                           "remapped to 1 deg (pre_process/13_era5_daily_pl.sh)")
    ds.to_netcdf(OUT)
    clim = ds.sel(year=slice(*p2.CLIM_PERIOD)).mean("year")
    sea = clim.sel(lon=slice(-70, -10), lat=slice(35, 60))
    print(f"wrote {OUT}: {dict(ds.sizes)}")
    print(f"  1991-2020 JJA EGR850 over 35-60N 70-10W: median {float(sea.egr850.median()):.2f}, "
          f"max {float(sea.egr850.max()):.2f} day-1; frac_unstable max there "
          f"{float(sea.frac_unstable.max()):.3f}")
    print(f"  masked (925 hPa below ground): {int(below.sum())} of {below.size} cells")


if __name__ == "__main__":
    main()
