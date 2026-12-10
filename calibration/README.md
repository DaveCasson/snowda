# Calibration

Parameter calibration with SUMMA `develop`'s own calibration driver
(`summa_sundials_mizuroute_opt.exe`, DDS), run outside the snowda Python package.
SUMMA reads a single TOML per case; see the SUMMA docs under
`docs/calibration/` in the SUMMA repository for the full schema.

Layout:

| Path | Purpose |
|---|---|
| `scripts/make_obs_nc.py` | WSC daily CSV -> period-ending observation NetCDF read by SUMMA |
| `scripts/make_calib_trial_params.py` | Baseline `trialParams` for calibration (ids plus chosen fixed values) |
| `ross_lumped/` | Ross River (09BA001), lumped: config, baseline parameters, Anvil run script |

What is in git: the calibration configs, baseline parameter files and the
observation NetCDF (`data/*_daily_flow_observations.nc`). The model files are
read in place from `models/<case>/`. Forcing stays in the Anvil project space,
and everything a run writes goes to scratch.

## Ross (lumped)

1. Observations (already in git; rerun after updating `data/ross_daily_discharge.csv`):

   ```bash
   python calibration/scripts/make_obs_nc.py data/ross_daily_discharge.csv \
       data/ross_daily_flow_observations.nc --start 2005-01-01 --end 2024-12-31
   ```

2. Baseline parameters (already in git):

   ```bash
   python calibration/scripts/make_calib_trial_params.py models/ross_lumped/SUMMA/trialParams.nc \
       calibration/ross_lumped/trialParams_calib.nc --set heightCanopyTop=20.0
   ```

3. On Anvil, after `git pull`:

   ```bash
   calibration/ross_lumped/run_calibration_anvil.sh smoke
   calibration/ross_lumped/run_calibration_anvil.sh full
   ```

   Each job writes to `/anvil/scratch/x-dcasson/snowda/calibration/ross_lumped/<mode>_<jobid>/`:
   `config.toml` (rendered), `provenance.txt`, `calibration.log`, `state/`, `work/`
   (`ross_lumped_run0001_calibration.nc`, `..._sample<N>_trialParams.nc`) and
   `results/` (persistent copies).

Settings to know (`ross_lumped/ross_lumped_dds.toml`):

- Simulation 2008-10-01 to 2016-01-02 after an automatic one-year spin-up from 2007-10-01
  with the baseline parameters; KGE scored on 2011-01-01 to 2015-12-31. 2016-2024 is
  left for evaluation.
- Forcing: GPEP ensemble mean (`forcingFileListEnsMean.txt`), as in `fileManagerANVILEnsMean.txt`.
- Routing: coupled mizuRoute, kinematic wave (`methods = "3"`). snowda's own
  mizuRoute runs may use a different method; recheck KGE there after calibration.
- The baseline `trialParams_calib.nc` holds only ids and `heightCanopyTop = 20 m`, so
  the spin-up, sample 0 and the canopy-height multiplier do not depend on the earlier
  calibrated set in `models/ross_lumped/SUMMA/trialParams.nc`.

Using the result: `..._sample<N>_trialParams.nc` holds the best set in physical
units. Copy it over `models/ross_lumped/SUMMA/trialParams.nc` (keep the old file in
git history) and rerun the normal snowda workflows.
