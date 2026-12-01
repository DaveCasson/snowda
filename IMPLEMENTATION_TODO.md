# Implementation To-Do

## Implementation
- Fill in absolute paths in `runs/examples/ross_summa_da.yaml` and `runs/examples/chena_summa_fsca.yaml`.
- Verify SUMMA outputs include `scalarSnowDepth` (or set `snow_depth_var` accordingly for Helbig).
- Ensure dependencies are installed: `pint`, `pint-xarray`, `pysumma`, `netCDF4`, `scipy`.
- Confirm fSCA observation netCDF schema: `time`, `hru`, `fsca` variable.

## Integration Checks
- Run `python -m snowda.workflows.run_summa_fsca runs/examples/chena_summa_fsca.yaml`.
- Run `python -m snowda.workflows.run_summa_da runs/examples/ross_summa_da.yaml`.
- Verify per-timestep outputs:
  - fSCA inputs/outputs per ensemble are generated.
  - `fsca_weights.csv` is created.
  - `initConditionFile` updates for resampling are applied.

## Units and Conventions
- Validate Pint conversions in `snowda/io/summa_fsca.py` against known units.
- Confirm `provenance.json` contains `unit_conversions`.

## Tests
- Add smoke tests:
  - fSCA prep + compute (single HRU, few timesteps).
  - PF resampling updates file manager entries.
- Add a minimal integration test using small netCDF fixtures for SUMMA outputs + fSCA obs.

## Catchment-wide SWE weighting (sum of station log-likelihoods)

Decision and justification: `docs/PARTICLE_FILTER.md` §1, "One set of weights for the catchment".
The spatial particle filter is not planned (`docs/SPATIAL_PARTICLE_FILTER.md`).

The weighting itself needed no new code: `_gaussian_log_likelihoods` in
`src/snowda/core/particle_filter.py` already sums `log L` over the observed HRUs. The review of
this plan (2026-11-30) changed four things, all done below: one sample per station per date,
leave-one-out by site and replayed offline, an observation error estimated for Chena, and gates
that test `sigma` with innovations and not with `beta` alone.

### 1. Code, data and configuration (done on the laptop)
- [x] One sample per station per date. With `obs_window_days: 7` a daily SNOTEL station gave 15
      samples and a snow course 1, so a shared HRU was 15/16 SNOTEL and a two-week mean.
      `_assign_samples` in `src/snowda/core/swe_assimilation.py` now keeps each station's sample
      nearest the date. Ross results do not change (never more than one sample per window).
- [x] Offline replay of SIS weights: `src/snowda/evaluation/replay.py`
      (`load_assimilation_record`, `replay_weights`, `leave_group_out_scores`), tests in
      `tests/test_replay.py`.
- [x] `data/obs_qm/chena_dist_swe_model_equivalent.nc`, copied from the output of
      `notebooks/data_preprocessing/explore_swe_quantile_mapping_distributed.ipynb`. The lumped
      Chena set must not use this file.
- [x] `hru_stations` in the six `runs/chena_distributed_comparison*/*.yaml` files: ten stations,
      five sites, six HRUs.
- [x] Observation error for Chena: `swe_relative_uncertainty: 0.10`, `swe_sigma_floor: 26`, from
      the collocated pairs (`scripts/swe_error_budget.py --at-dates --pair ...`). It is a lower
      bound; see `docs/PARTICLE_FILTER.md` §4.
- [x] Diagnostics notebook `notebooks/results_processing/catchment_weights_diagnostics.ipynb`.
      It has only been run on a synthetic five-member run, to check that it executes.

### 1b. Lumped runs (done on the laptop, except `sigma`)
- [x] The same code runs the lumped sets. Every station pairs with HRU 1, and the filter
      compares the station mean with lumped SWE (one observation per date).
- [x] `data/obs_qm/chena_swe_model_equivalent.nc`: ten stations mapped to the lumped
      ensemble-mean run (`explore_swe_quantile_mapping_distributed.ipynb`,
      `BASIN = "chena_lumped"`). `hru_stations` set in the six `runs/chena_lumped_comparison*`
      files.
- [x] Chena lumped `sigma`: 0.10 / 20, between the bounds for the station mean (11 and
      27.5 kg m-2). See `docs/PARTICLE_FILTER.md` §4. Check with notebook section 3.
- [x] The diagnostics notebook takes the config path (`SNOWDA_CONFIG`) and runs for Chena
      distributed, Chena lumped and Ross lumped. Section 7 is skipped on a lumped model. Ross has
      one station, so its leave-one-site-out equals the open loop.

### 2. Before the run (Anvil)
- [ ] Copy `data/obs_qm/chena_dist_swe_model_equivalent.nc` and
      `chena_swe_model_equivalent.nc` to the Anvil checkout.
- [ ] Check that each forcing ensemble member is one realization for all HRUs, not sampled
      separately per HRU. Note the GPEP correlation length beside the catchment size.

### 3. One run
- [ ] `run_case` with `runs/chena_distributed_comparison_anvil/historic_sis.yaml`, then
      `evaluate_run`. This one run is also the open loop: SIS does not change member states, and
      evaluation scores the equal-weight and the weighted ensemble from it.
- [ ] No leave-one-out runs. No per-site YAML files.
- [ ] Optional, later: `pf_scheme: sir`. Its leave-one-out would need real reruns.

### 4. Diagnostics (the notebook, sections 1 to 9)
- [ ] Replay reproduces the run's weights (section 1).
- [ ] Mapping reference against the ensemble climatology on each station HRU (section 2).
- [ ] Innovation consistency and rank histograms with observation noise (section 3).
- [ ] `N_eff` and `tempering_beta` (section 4).
- [ ] Agreement between sites (section 5).
- [ ] Leave one site out: CRPS against the open loop (section 6).
- [ ] Ensemble correlation of station HRUs with every HRU and with basin-mean SWE, on each
      assimilation date (section 7).
- [ ] Melt-season streamflow, weighted against open loop (section 8).
- [ ] Optional: NOHRSC airborne SWE by rank across years (section 9). Each flight line is paired
      with the one HRU that contains its listed coordinate; six of seven lines fall in the basin,
      none on a station HRU.

### 5. Decision gates (package code only if a gate fails)
- [ ] Section 2 ratio outside about 0.9 to 1.1: remap the observations against ensemble output
      before reading anything else.
- [ ] Section 3 ratio well below 1 and `beta` always 1: `sigma` is too wide; lower the floor.
      Ratio well above 1: raise `sigma` toward `sigma_needed`. Configuration only.
- [ ] `beta` below 1 on many dates is expected with five sites and `tempering_target: 0.5`. It
      is not, on its own, a reason to widen `sigma`.
- [ ] Leave-one-site-out no better than the open loop at most sites, or sites disagree: document
      it in `docs/PARTICLE_FILTER.md` §7. Only then consider either of these, and prototype it in
      the notebook first:
      - a station error covariance `R` (one optional argument to `_gaussian_log_likelihoods`), or
      - a single basin-mean SWE observation (Huang et al. 2017).
- [ ] Correlation low in parts of the catchment: record it as a known limit. Do not add
      localization.
- [ ] Weighted melt-season volume worse than the open loop: stop and review the method.
- [ ] Write the results and the final `sigma` into `docs/PARTICLE_FILTER.md`.

### Out of scope
Spatial particle filter, localization, weights per HRU, perturbations added in snowda, and
mean-error or mean-likelihood options.

## Future Extensions
- Add `assimilation_mode: combined` (SWE + fSCA) once SWE obs ingestion is ready.
- Add a small synthetic SWE + fSCA test case to validate combined likelihood.
