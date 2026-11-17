"""
JJA-mean synoptic eddy kinetic energy at 500 hPa from ERA5, 1940-2026.

Daily-mean u and v at 500 hPa from 1 May to 30 September of each year are
band-passed to 2-10 days with a 61-weight Lanczos filter (src/eddy.py; with
daily data the 2-day edge is Nyquist, so in effect a 10-day high-pass). The
filter reaches 30 days either side, so May and September are only buffer and
June-August is free of edge effects. EKE = 0.5 (u'^2 + v'^2), averaged over
the 92 days of June-August. September 2026 is ERA5T (see
pre_process/13_era5_daily_pl.sh).

Input:  ${WORK_BASE}/era5_daily_pl/{u,v}/<var>_<YYYY-MM>.nc (pre_process/13)
Output: data/circulation/era5_jja_eke500_1deg.nc, eke500(year, lat, lon), m2 s-2
"""
import sys
from pathlib import Path

import numpy as np
import xarray as xr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import src.eddy as ed
import src.pattern_2026 as p2

SRC = Path("/scratch/m/m300883/nalt2026/era5_daily_pl")
OUT = p2.PROJECT_ROOT / "data" / "circulation" / "era5_jja_eke500_1deg.nc"
YEARS = range(1940, p2.REF_YEAR + 1)
LEVEL = 50000.0
MONTHS = (5, 6, 7, 8, 9)


def read_daily(var, year, months, levels, src=SRC):
    """Daily field of `var` at `levels` (Pa) over `months` of `year`, time on the date."""
    parts = []
    for m in months:
        with xr.open_dataset(src / var / f"{var}_{year}-{m:02d}.nc") as ds:
            parts.append(ds[var].sel(plev=levels).load())
    da = xr.concat(parts, "time")
    da["time"] = da.time.dt.floor("D")
    step = np.diff(da.time.values).astype("timedelta64[D]").astype(int)
    n_want = int((np.datetime64(f"{year}-{months[-1] + 1:02d}-01")
                  - np.datetime64(f"{year}-{months[0]:02d}-01")).astype(int))
    if da.sizes["time"] != n_want or np.any(step != 1):
        raise ValueError(f"{var} {year}: {da.sizes['time']} days, not a gap-free {n_want}")
    return da


def eke_year(year):
    u = read_daily("u", year, MONTHS, LEVEL)
    v = read_daily("v", year, MONTHS, LEVEL)
    e = ed.eke(ed.bandpass(u), ed.bandpass(v))
    jja = e.sel(time=e.time.dt.month.isin([6, 7, 8]))
    if jja.sizes["time"] != 92 or bool(jja.isnull().any()):
        raise ValueError(f"{year}: JJA EKE incomplete")
    return jja.mean("time").astype("float32")


def main():
    eke = xr.concat([eke_year(y) for y in YEARS], "year").assign_coords(year=list(YEARS))
    eke = eke.drop_vars("plev", errors="ignore").rename("eke500")
    eke.attrs = dict(
        units="m2 s-2", long_name="JJA mean 2-10 day eddy kinetic energy at 500 hPa",
        method="0.5 (u'^2 + v'^2), u' v' daily means band-passed 2-10 days with a 61-weight "
               "Lanczos filter (Duchon 1979) over 1 May - 30 Sep, then averaged over Jun-Aug",
        source="ERA5 daily pressure levels (/pool/data/ERA5/E5/pl/an/1D, Sep 2026 ERA5T), "
               "conservatively remapped to 1 deg (pre_process/13_era5_daily_pl.sh)")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    eke.to_netcdf(OUT)
    clim = eke.sel(year=slice(*p2.CLIM_PERIOD)).mean("year")
    print(f"wrote {OUT}: {eke.sizes}")
    print(f"  1991-2020 JJA EKE500 max {float(clim.max()):.1f} m2 s-2 at "
          f"{float(clim.lat[clim.argmax(...)['lat']]):.1f}N "
          f"{float(clim.lon[clim.argmax(...)['lon']]):.1f}E")


if __name__ == "__main__":
    main()
