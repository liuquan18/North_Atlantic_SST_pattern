"""
A field on one pressure level from monthly model-level fields: log-pressure
linear interpolation between the two levels around it, column by column. Used
by 12_epoc_ctrl_circ.sh (geopotential height) and 15_ua300.sh (zonal wind),
for runs without pressure-level output.

Usage: zg_ml2pl.py <in.nc with VAR, pfull> <out.nc> <level in hPa> [VAR]

VAR defaults to gpsm (geopotential, m2 s-2), written as z<level> in gpm;
any other VAR is written as <VAR><level> in its own units.
"""
import sys

import numpy as np
import pandas as pd
import xarray as xr

G = 9.80665


def to_level(field, pfull, p0):
    """`field` at pressure p0 (Pa); both (height, lat, lon), pressure rising with index."""
    p, f = pfull.values, field.values
    k = (p < p0).sum(axis=0) - 1
    if k.min() < 0 or k.max() + 1 >= p.shape[0]:
        raise ValueError(f"{p0} Pa is outside the levels read: {p.min():.0f}..{p.max():.0f} Pa")
    lat, lon = np.ogrid[:p.shape[1], :p.shape[2]]
    w = (np.log(p0) - np.log(p[k, lat, lon])) / (np.log(p[k + 1, lat, lon]) - np.log(p[k, lat, lon]))
    return f[k, lat, lon] + w * (f[k + 1, lat, lon] - f[k, lat, lon])


def main(src, out, level, var="gpsm"):
    with xr.open_dataset(src) as ds:
        ds = ds.load()
    data = np.stack([to_level(ds[var].isel(time=i), ds.pfull.isel(time=i), level * 100.0)
                     for i in range(ds.sizes["time"])])
    if var == "gpsm":
        name, units, data = f"z{level}", "gpm", data / G
    else:
        name, units = f"{var}{level}", ds[var].attrs.get("units", "")
    # monthly means are stamped at the END of the month
    time = pd.to_datetime(ds.time.values) - pd.Timedelta(days=1)
    da = xr.DataArray(data.astype("f4"), name=name, attrs=dict(units=units),
                      coords=dict(time=time, lat=ds.lat, lon=ds.lon), dims=("time", "lat", "lon"))
    da.to_dataset().to_netcdf(out, encoding={"time": {"units": "days since 1850-01-01",
                                                      "dtype": "f8"}})


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), *sys.argv[4:5])
