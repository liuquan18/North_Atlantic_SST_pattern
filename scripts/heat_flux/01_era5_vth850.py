"""
JJA-mean eddy heat flux at 850 hPa and its second meridional derivative
d2(v'theta')/dy2, for transient and stationary eddies, from ERA5, 1940-2026.

As liuquan18/NAO_eddy_mean_flow_feedback, script/1large_scale_flow/
7second_derivative_heat.py (there for daily MPI-GE fluxes; metpy
second_derivative along y = a phi, here src/eddy.py d2dy2), with both the dry
potential temperature theta and, as the reference, the equivalent potential
temperature theta_e = theta exp(L r / (cp T)):

  * transient: v', theta' daily means of 1 May - 30 Sep band-passed to 2-10
    days (61-weight Lanczos, as the EKE), flux v'theta' averaged over Jun-Aug;
  * stationary: v*, theta* the departure of the 30-day centred running mean
    from its zonal mean over the whole latitude circle (the reference's
    "steady" eddies: zonal anomaly of the 30-day low-passed field), flux
    v*theta* averaged over Jun-Aug. This includes the zonally asymmetric
    flow that varies slower than 30 days within the summer.

d2/dy2 is linear, so it is taken of the JJA-mean flux; that equals the JJA
mean of the daily d2/dy2 of the reference (checked at the end for one year).
Where the 1991-2020 JJA mean surface pressure is below 850 hPa (ERA5
extrapolates the level there), cells are left out of the zonal mean and all
fluxes are masked; d2/dy2 is then also missing one row north and south.

Reading: with the flux convergence alone, d/dt (dtheta/dy) = -d2(v'theta')/dy2,
so by thermal wind d2(v'theta')/dy2 > 0 means the eddies sharpen the westerly
shear there and < 0 (at a flux maximum) that they relax it.

Input:  ${WORK_BASE}/era5_daily_pl_heat/{v,t,q}/ (pre_process/13_era5_daily_pl.sh heat),
        data/circulation/era5_jja_sp_clim_1deg_nh.nc
Output: data/circulation/era5_jja_vth850_1deg.nc, (year, lat 0.5-89.5, lon -180-179)
"""
import importlib.util
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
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

SRC = Path("/scratch/m/m300883/nalt2026/era5_daily_pl_heat")
DIR = p2.PROJECT_ROOT / "data" / "circulation"
OUT = DIR / "era5_jja_vth850_1deg.nc"
SP_CLIM = DIR / "era5_jja_sp_clim_1deg_nh.nc"
YEARS = eke500.YEARS
MONTHS = eke500.MONTHS
LEVEL = 85000.0
FLUX_UNITS = "K m s-1"
D2_UNITS = "K m-1 s-1"


def jja(x):
    return x.sel(time=x.time.dt.month.isin([6, 7, 8]))


def below_ground():
    """True where the 1991-2020 JJA mean surface pressure is below 850 hPa."""
    with xr.open_dataset(SP_CLIM) as ds:
        sp = ds["sp"].squeeze(drop=True).load()
    return (sp < LEVEL).rename("below_ground_850")


def read_year(year):
    """Daily v (m s-1), theta and theta_e (K) at 850 hPa, 1 May - 30 Sep."""
    v, t, q = (eke500.read_daily(n, year, MONTHS, LEVEL, src=SRC) for n in ("v", "t", "q"))
    return v, ed.potential_temperature(t), ed.equivalent_potential_temperature(t, q)


def fluxes_year(year, below):
    v, th, the = read_year(year)
    below = below.reindex(lat=v.lat, lon=v.lon, method="nearest", tolerance=1e-3)
    if below.isnull().any():
        raise ValueError("surface-pressure grid does not match the daily fields")
    below = below.astype(bool)

    # transient: 2-10 day band-pass
    vp, thp, thep = (ed.bandpass(x) for x in (v, th, the))
    tr = {"vth850_tr": jja(vp * thp), "vthe850_tr": jja(vp * thep)}
    for k, x in tr.items():
        if x.sizes["time"] != 92 or bool(x.isnull().any()):
            raise ValueError(f"{year}: JJA {k} incomplete")
    tr = {k: x.mean("time").where(~below) for k, x in tr.items()}

    # stationary: zonal anomaly of the 30-day running mean
    vs, ths, thes = (ed.zonal_anomaly(ed.running_mean(x), mask=below) for x in (v, th, the))
    zm = float(np.abs(jja(ths).mean("lon")).max())
    if zm > 1e-3:
        raise ValueError(f"{year}: zonal mean of theta* is {zm:g} K, not 0")
    st = {"vth850_st": jja(vs * ths), "vthe850_st": jja(vs * thes)}
    for k, x in st.items():
        if x.sizes["time"] != 92 or not bool((x.isnull().any("time") == below).all()):
            raise ValueError(f"{year}: JJA {k} incomplete outside the below-ground mask")
    st = {k: x.mean("time") for k, x in st.items()}

    out = {}
    for k, x in {**tr, **st}.items():
        out[k] = x
        out[f"d2y2_{k}"] = ed.d2dy2(x)
    return xr.Dataset(out).drop_vars(["plev", "time"], errors="ignore").astype("float32")


def check_linearity(year, below):
    """d2/dy2 of the JJA mean vs the JJA mean of the daily d2/dy2 (the reference's order)."""
    v, th, _ = read_year(year)
    below = below.reindex(lat=v.lat, lon=v.lon, method="nearest", tolerance=1e-3).astype(bool)
    daily = jja(ed.bandpass(v) * ed.bandpass(th))
    a = ed.d2dy2(daily.mean("time")).where(~below)
    b = ed.d2dy2(daily).mean("time").where(~below)
    return float(np.abs(a - b).max() / np.abs(b).max())


def describe(ds):
    clim = ds.sel(year=slice(*p2.CLIM_PERIOD)).mean("year")
    print(f"1991-2020 JJA at 850 hPa ({int(ds.below_ground_850.sum())} cells below ground):")
    for name, box in (("N Atlantic 80W-0 30-70N", dict(lon=slice(-80, 0), lat=slice(30, 70))),
                      ("N Pacific 140E-180 30-70N", dict(lon=slice(140, 179), lat=slice(30, 70)))):
        for v in ("vth850_tr", "vthe850_tr", "vth850_st", "vthe850_st"):
            b = clim[v].sel(box)
            at = b.argmax(...)
            lat, lon = float(b.lat[at["lat"]]), float(b.lon[at["lon"]])
            d2 = float(clim[f"d2y2_{v}"].sel(lat=lat, lon=lon))
            print(f"  {name:27s} {v:10s} max {float(b.max()):6.2f} K m/s at {lat:5.1f}N {lon:6.1f}E,"
                  f" d2/dy2 there {d2 * 1e12:+7.2f} K m/s (1000 km)-2")
    for v in ("vth850_tr", "vthe850_tr", "vth850_st", "vthe850_st"):
        d = clim[f"d2y2_{v}"].sel(lat=slice(20, 70))
        print(f"  |d2y2_{v}| 98th percentile 20-70N: {float(np.nanpercentile(np.abs(d), 98)) * 1e12:.2f}"
              " K m/s (1000 km)-2")


def main():
    below = below_ground()
    with ProcessPoolExecutor(max_workers=16) as pool:
        parts = list(pool.map(partial(fluxes_year, below=below), YEARS))
    ds = xr.concat(parts, "year").assign_coords(year=list(YEARS))
    ds["below_ground_850"] = below.reindex(lat=ds.lat, lon=ds.lon, method="nearest",
                                           tolerance=1e-3).astype("int8")

    tr = ("2-10 day transient eddies: daily means of 1 May - 30 Sep band-passed with a 61-weight "
          "Lanczos filter (Duchon 1979), product averaged over Jun-Aug")
    st = (f"stationary eddies: departure of the {ed.RUN_WINDOW}-day centred running mean from its "
          "zonal mean over the full latitude circle (below-ground cells left out), product "
          "averaged over Jun-Aug")
    names = {"vth": ("v'theta'", "potential temperature"),
             "vthe": ("v'theta_e'", "equivalent potential temperature theta exp(L r / (cp T))")}
    for key, (sym, temp) in names.items():
        for kind, how in (("tr", tr), ("st", st)):
            kind_long = "transient" if kind == "tr" else "stationary"
            v = f"{key}850_{kind}"
            ds[v].attrs = dict(units=FLUX_UNITS, method=how, temperature=temp,
                               long_name=f"JJA mean {kind_long} eddy heat flux {sym} at 850 hPa")
            ds[f"d2y2_{v}"].attrs = dict(
                units=D2_UNITS, long_name=f"second meridional derivative of {v}, d2/dy2, y = a phi",
                method="three-point second differences on the 1 deg latitudes (as metpy "
                       f"second_derivative), a = {ed.A_EARTH:.0f} m, of the JJA-mean flux")
    ds["below_ground_850"].attrs = dict(
        long_name=f"1 where the {p2.CLIM_PERIOD[0]}-{p2.CLIM_PERIOD[1]} JJA surface pressure < 850 hPa; "
                  "all fluxes masked there")
    ds.attrs = dict(
        title="JJA eddy heat flux at 850 hPa and its second meridional derivative, ERA5",
        reference="liuquan18/NAO_eddy_mean_flow_feedback, script/1large_scale_flow/"
                  "7second_derivative_heat.py",
        source="ERA5 daily pressure levels (/pool/data/ERA5/E5/pl/an/1D, Sep 2026 ERA5T), "
               "conservatively remapped to 1 deg (pre_process/13_era5_daily_pl.sh heat)")
    enc = {v: dict(zlib=True, complevel=1) for v in ds.data_vars}
    ds.to_netcdf(OUT, encoding=enc)
    print(f"wrote {OUT}: {dict(ds.sizes)}")
    describe(ds)
    year = YEARS[-1]
    print(f"linearity check {year}: max |d2y2(mean) - mean(d2y2)| / max |d2y2| = "
          f"{check_linearity(year, below):.1e}")


if __name__ == "__main__":
    main()
