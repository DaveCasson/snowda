"""Write the trialParams file used as the calibration baseline.

The model's own trialParams.nc holds an earlier calibrated set. In SUMMA's
calibration driver that file sets the baseline used for the one-year spin-up,
for sample 0, and as the base of every spatial multiplier. This script keeps
only the HRU/GRU ids plus the parameters given with --set, so all other
parameters start from localParamInfo.txt / basinParamInfo.txt defaults.

Usage:
    python calibration/scripts/make_calib_trial_params.py \
        models/ross_lumped/SUMMA/trialParams.nc \
        calibration/ross_lumped/trialParams_calib.nc --set heightCanopyTop=20.0
"""

import argparse
from pathlib import Path

import numpy as np
import xarray as xr


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("src", type=Path, help="model trialParams.nc (ids and dimensions are copied)")
    ap.add_argument("out", type=Path)
    ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                    help="HRU parameter written with one value for every HRU")
    args = ap.parse_args()

    with xr.open_dataset(args.src) as src:
        ds = src[["hruId", "gruId"]].load()
        n_hru = src.sizes["hru"]
    for item in args.set:
        name, value = item.split("=")
        ds[name] = ("hru", np.full(n_hru, float(value)))
    ds.attrs = {"history": f"calibration baseline from {args.src.name}; kept: ids, {', '.join(args.set) or 'none'}"}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(args.out, format="NETCDF4")
    print(f"wrote {args.out}: {list(ds.data_vars)}")


if __name__ == "__main__":
    main()
