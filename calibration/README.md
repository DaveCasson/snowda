# Calibration

Parameter calibration with SUMMA `develop`'s own calibration driver
(`summa_sundials_mizuroute_opt.exe`, DDS, coupled mizuRoute), run outside the
snowda Python package. See `docs/calibration/` in the SUMMA repository for the
TOML schema.

Four cases share one set of calibration settings: `ross_lumped`,
`ross_distributed`, `chena_lumped`, `chena_distributed`.

| Path | Purpose |
|---|---|
| `dds_template.toml` | The one calibration config: periods, routing, targets, parameters and constraints |
| `run_calibration_anvil.sh` | Renders the template for one case and submits the job on Anvil |
| `<case>/trialParams_calib.nc` | Calibration baseline for that case: ids plus `heightCanopyTop = 20 m` |
| `common/localParamInfo.txt`, `common/basinParamInfo.txt` | Parameter defaults used by every case (copied from `models/ross_lumped`; `models/ross_distributed` has its own, not used here) |
| `scripts/make_obs_nc.py` | Daily discharge CSV -> period-ending observation NetCDF read by SUMMA |
| `scripts/make_calib_trial_params.py` | Writes `<case>/trialParams_calib.nc` |

What differs between cases is only where each case's inputs are: the model
folder `models/<case>/`, its forcing folder, and its basin's observation file.
The run script fills these in (`@CASE@`, `@FORCING_PATH@`, `@OBS_FILE@`) and
fails if any placeholder is left. Every case runs with the same number of MPI
ranks, because the worker count changes the asynchronous DDS proposals.

What is in git: the template, the baseline parameter files and the observation
files (`data/ross_daily_flow_observations.nc`, `data/chena_daily_flow_observations.nc`).
Model files are read in place from `models/<case>/`. Forcing stays in the Anvil
project space, and everything a run writes goes to scratch.

## Running on Anvil

After `git pull`:

```bash
calibration/run_calibration_anvil.sh ross_lumped smoke
```

```bash
for c in ross_lumped ross_distributed chena_lumped chena_distributed; do calibration/run_calibration_anvil.sh $c full; done
```

`smoke` runs 48 trials on 8 ranks for up to 2 h; `full` runs `n_samples` from the
template on 32 ranks (2 days for lumped, 4 days for distributed cases).
Each job writes to `/anvil/scratch/x-dcasson/snowda/calibration/<case>/<mode>_<jobid>/`:
`config.toml` (rendered), `provenance.txt`, `calibration.log`, `state/`, `work/`
(`<case>_run0001_calibration.nc`, `..._sample<N>_trialParams.nc`) and `results/`
(persistent copies). Slurm logs go to `calibration/logs/` (not in git).

## Rebuilding the inputs

```bash
python calibration/scripts/make_obs_nc.py data/ross_daily_discharge.csv data/ross_daily_flow_observations.nc
```

```bash
python calibration/scripts/make_obs_nc.py data/chena_daily_discharge.csv data/chena_daily_flow_observations.nc
```

```bash
for c in ross_lumped ross_distributed chena_lumped chena_distributed; do python calibration/scripts/make_calib_trial_params.py models/$c/SUMMA/trialParams.nc calibration/$c/trialParams_calib.nc --set heightCanopyTop=20.0; done
```

## Settings to know

- The driver spins up for the year before `start_time` with the baseline
  parameters, so forcing must cover that year.
- Routing is kinematic wave (`methods = "3"`); coupled mizuRoute has no IRF.
  snowda's own mizuRoute runs use IRF (`route_opt 1`), so recheck KGE there after calibration.
- Each network has one outlet, which the `domain` streamflow targets score.
  SUMMA GRU ids match the topology `hruId` in every case, so there is no remapping.
- The baseline `trialParams_calib.nc` drops the earlier calibrated values in
  `models/<case>/SUMMA/trialParams.nc`, so spin-up, sample 0 and the canopy-height
  multiplier start from the same place in every case. Parameters calibrated as
  physical values are applied uniformly to every HRU.

Using a result: `..._sample<N>_trialParams.nc` holds the best set in physical
units. Copy it over `models/<case>/SUMMA/trialParams.nc` (the old file stays in
git history) and rerun the normal snowda workflows.
