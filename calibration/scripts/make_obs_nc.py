"""Convert a WSC daily discharge CSV into the observation NetCDF that SUMMA's
calibration driver (summa_*_opt.exe) reads.

The SUMMA observation reader interprets a timestamp without ``time_bnds`` as the
end of the interval since the previous timestamp. A daily mean for day D is
therefore stamped D+1 00:00, and the series is kept on a regular daily axis
with NaN for missing days so that no interval spans more than one day.

Usage:
    python calibration/scripts/make_obs_nc.py data/ross_daily_discharge.csv \
        data/ross_daily_flow_observations.nc
    (--start/--end optionally trim the record; by default the whole CSV is kept.)
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csv", type=Path, help="CSV with 'date' and 'discharge_cms' columns")
    ap.add_argument("out", type=Path, help="output NetCDF")
    ap.add_argument("--start", default=None, help="first day kept (YYYY-MM-DD)")
    ap.add_argument("--end", default=None, help="last day kept (YYYY-MM-DD)")
    args = ap.parse_args()

    df = pd.read_csv(args.csv, parse_dates=["date"])
    q = df.set_index("date")["discharge_cms"].astype(float).sort_index()
    if q.index.duplicated().any():
        raise ValueError("duplicate dates in the CSV")
    start = pd.Timestamp(args.start) if args.start else q.index[0]
    end = pd.Timestamp(args.end) if args.end else q.index[-1]
    days = pd.date_range(start, end, freq="D")
    q = q.reindex(days)                      # regular daily axis, gaps -> NaN

    period_end = days + pd.Timedelta(days=1)  # daily mean of D is stamped D+1 00:00
    ds = xr.Dataset(
        {
            "q_obs": (
                "time",
                q.to_numpy(),
                {
                    "standard_name": "water_volume_transport_in_river_channel",
                    "long_name": "observed daily mean streamflow",
                    "units": "m3 s-1",
                },
            )
        },
        coords={"time": ("time", period_end, {"standard_name": "time", "long_name": "end of daily averaging period"})},
        attrs={
            "title": "Observed daily streamflow for SUMMA calibration",
            "source": str(args.csv.name),
            "time_convention": "period-ending: value at time t is the mean over (t - 1 day, t]",
            "Conventions": "CF-1.8",
        },
    )
    encoding = {
        "q_obs": {"_FillValue": np.nan, "dtype": "float64"},
        "time": {"units": "minutes since 1950-01-01 00:00:00", "calendar": "proleptic_gregorian", "dtype": "int64"},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(args.out, format="NETCDF4", encoding=encoding)
    print(
        f"wrote {args.out}: days {days[0].date()} to {days[-1].date()} ({len(days)}), "
        f"{int(q.isna().sum())} missing, mean {np.nanmean(q):.1f} m3/s"
    )


if __name__ == "__main__":
    main()
