"""
The yearly JJA fields of 14_precip.sh (pr) and 15_ua300.sh (ua300) on a plain
integer year axis: the observations as (year, lat, lon), every model as
(member, year, lat, lon), its members stacked.

Usage: stack_jja.py <field> [model ...]
  field   a key of FIELDS
  model   work sub-directories of MODELS to stack (default: the observations
          and every model)
"""
import glob
import os
import re
import sys

import xarray as xr

WORK_BASE = os.environ.get("WORK_BASE", "/scratch/m/m300883/nalt2026")
DATA = "/work/mh0033/m300883/North_Atlantic_SST_pattern/data"
#: per field: work directory under WORK_BASE, output directory, attributes, and
#: the single-record observations (work file -> output stem)
FIELDS = {
    "pr": dict(work="precip", out=os.environ.get("OUT_PR", f"{DATA}/precip"),
               attrs=dict(units="mm/day", long_name="JJA mean precipitation"),
               obs={"era5_jja_pr.nc": "era5", "gpcp_jja_pr.nc": "gpcp"}),
    "ua300": dict(work="ua300", out=os.environ.get("OUT_UA", f"{DATA}/circulation"),
                  attrs=dict(units="m s-1", long_name="JJA mean zonal wind at 300 hPa"),
                  obs={"era5_jja_ua300.nc": "era5"}),
}
#: work sub-directory -> output stem (as the SST anomaly files of the dataset)
MODELS = {"mpige": "mpige", "epoc": "epoc2_020", "epocctrl": "epoc2_010",
          "eerie": "eerie_hist_ssp245", "mpier": "mpier"}


def by_year(f, var):
    with xr.open_dataset(f) as ds:
        da = ds[var].squeeze(drop=True).load()
    return (da.assign_coords(year=da.time.dt.year).swap_dims(time="year")
            .drop_vars("time").astype("float32"))


def write(da, stem, var):
    spec = FIELDS[var]
    da = da.assign_attrs(spec["attrs"])
    da.to_dataset(name=var).to_netcdf(f"{spec['out']}/{stem}_jja_{var}_1deg.nc")
    print(f"  {stem} {dict(da.sizes)} {int(da.year.min())}-{int(da.year.max())}")


def main(var, keys=None):
    spec = FIELDS[var]
    work = f"{WORK_BASE}/{spec['work']}"
    os.makedirs(spec["out"], exist_ok=True)
    if keys is None:
        for f, stem in spec["obs"].items():
            write(by_year(f"{work}/{f}", var), stem, var)
    pattern = re.compile(rf"{var}_jja_r(\d+)")
    for sub, stem in MODELS.items():
        if keys is not None and sub not in keys:
            continue
        files = glob.glob(f"{work}/{sub}/{var}_jja_r*.nc")
        if not files:
            print(f"  {sub}: no files, skipped")
            continue
        files.sort(key=lambda f: int(pattern.search(f).group(1)))
        members = [int(pattern.search(f).group(1)) for f in files]
        da = xr.concat([by_year(f, var) for f in files], "member", join="outer")
        write(da.assign_coords(member=members), stem, var)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:] or None)
