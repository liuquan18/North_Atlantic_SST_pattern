"""
The daily model indices of 18_model_daily_indices.sh, built exactly as ERA5's
(daily_indices.py, whose sst_year / pr_year do the work): SST box means MED,
NAL and their difference on the common 1 deg ocean mask, precipitation box
means west / east and their difference. Absolute values; anomalies are formed
in the figure script.

  model_daily_indices.py member <member dir> <out.nc>
      <member dir>/sst/sst_<year>.nc (GRID_BOX) and pr/pr_<year>.nc (GRID_PRBOX)
      -> one member's indices, time axis April-October of each year
  model_daily_indices.py stack <stem> <idx_r<m>.nc>...
      -> data/precip/<stem>_daily_sst_precip_indices.nc, dims (member, time),
         NaN on the days a member does not cover
"""
import glob
import importlib
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, "/work/mh0033/m300883/North_Atlantic_SST_pattern")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import src.pattern_2026 as p2
di = importlib.import_module("daily_indices")

ATTRS = {"sst_med": ("degC", "MED box mean SST"),
         "sst_nal": ("degC", "NAL box mean SST"),
         "bd": ("degC", f"SST box difference {p2.DIPOLE_LABEL}"),
         "pr_w": ("mm/day", "precipitation, 30W-0, 40-60N, land and sea"),
         "pr_e": ("mm/day", "precipitation, 0-30E, 40-60N, land and sea"),
         "pr_ew": ("mm/day", "precipitation difference east - west")}
DAYS = 214   # 1 April - 31 October


def box_mask() -> xr.DataArray:
    """The common 1 deg ocean mask over the block of both SST boxes (as daily_indices.main)."""
    with xr.open_dataset(p2.RESULT_DIR / "ocean_mask_1deg.nc") as ds:
        mask = ds.ocean_mask.load()
    boxes = p2.DIPOLE_BOXES.values()
    return mask.sel(lat=slice(min(b["lat"][0] for b in boxes), max(b["lat"][1] for b in boxes)),
                    lon=slice(min(b["lon"][0] for b in boxes), max(b["lon"][1] for b in boxes)))


def member(d: Path, out: Path):
    mask = box_mask()
    sst = pd.concat([di.sst_year(f, mask) for f in sorted(glob.glob(f"{d}/sst/sst_*.nc"))])
    pr = pd.concat([di.pr_year(f) for f in sorted(glob.glob(f"{d}/pr/pr_*.nc"))])
    df = sst.join(pr, how="outer")
    df.index.name = "time"
    if df.index.duplicated().any():
        raise SystemExit(f"{d}: duplicated days {df.index[df.index.duplicated()][:5].tolist()}")
    n = df.groupby(df.index.year).size()
    first = df.index.to_series().groupby(df.index.year).min()
    bad = (n != DAYS) | (first.dt.month != 4) | (first.dt.day != 1)
    if bad.any():
        raise SystemExit(f"{d}: years without the {DAYS} days 1 April - 31 October: "
                         f"{pd.DataFrame({'days': n, 'first': first})[bad].to_dict('index')}")
    if df.isna().any().any():
        raise SystemExit(f"{d}: missing values {df.isna().sum().to_dict()}")
    ds = xr.Dataset.from_dataframe(df[list(ATTRS)].astype("float32"))
    ds.to_netcdf(out, encoding={"time": {"units": "days since 1850-01-01", "dtype": "f8"}})
    print(f"wrote {out}: {len(df)} days, {n.index.min()}-{n.index.max()}")


def stack(stem: str, files: list[str]):
    parts = []
    for f in files:
        m = int(re.search(r"idx_r(\d+)\.nc$", f).group(1))
        with xr.open_dataset(f) as ds:
            parts.append(ds.load().expand_dims(member=[m]))
    ds = xr.concat(parts, "member", join="outer").sortby("member")
    for v, (units, name) in ATTRS.items():
        ds[v] = ds[v].astype("float32").assign_attrs(units=units, long_name=name)
    ds.attrs["description"] = ("daily SST box means (the 1 deg ocean mask of the SST pattern "
                               "correlation) and precipitation box means, April-October; "
                               "pre_process/18_model_daily_indices.sh")
    out = p2.PROJECT_ROOT / "data" / "precip" / f"{stem}_daily_sst_precip_indices.nc"
    ds.to_netcdf(out, encoding={"time": {"units": "days since 1850-01-01", "dtype": "f8"}})
    years = ds.time.dt.year
    span = {int(m): (int(years[ds.bd.sel(member=m).notnull()].min()),
                     int(years[ds.bd.sel(member=m).notnull()].max())) for m in ds.member}
    print(f"wrote {out}: {ds.sizes['member']} member(s) {span}")


if __name__ == "__main__":
    if sys.argv[1] == "member":
        member(Path(sys.argv[2]), Path(sys.argv[3]))
    elif sys.argv[1] == "stack":
        stack(sys.argv[2], sys.argv[3:])
    else:
        raise SystemExit(__doc__)
