# Ross River (lumped) comparison set

Six configs for the same basin, period, ensemble and scoring settings, one per
run mode. They exist so the runs can be compared statistically: historic runs
with each other, forecast runs with each other.

| File | What it runs | Scored as |
|---|---|---|
| `deterministic.yaml` | One run on ensemble-mean forcing | historic |
| `historic_ensemble.yaml` | Open-loop 50-member ensemble | historic |
| `historic_sis.yaml` | Ensemble with SWE assimilation by SIS | historic |
| `esp_open_loop.yaml` | Open-loop ensemble, then ESP forecasts | historic and forecast |
| `esp_sis.yaml` | SIS assimilation, then ESP forecasts | historic and forecast |
| `esp_sir.yaml` | SIR assimilation, then ESP forecasts | historic and forecast |

`esp_open_loop` is the reference for the two assimilating forecast runs.

## Run

```bash
python -m snowda.workflows.run_case runs/ross_lumped_comparison/historic_sis.yaml
```

`run_mode` in the file picks the workflow and, for the assimilating modes, the
particle-filter scheme. Evaluation runs when the model run finishes and writes
`<run_dir>/evaluation/`. To score an existing run again:

```bash
python -m snowda.workflows.evaluate_run <run_dir>
```

## What must stay identical

`tests/test_comparison_configs.py` checks these.

- **All files:** `start_time`, `end_time` and the whole `evaluation` block.
- **Ensemble files:** `num_ens` and the forcing paths.
- **`esp_*` files:** the whole `esp` block. With the same `seed`, issue dates
  and `n_members`, forecast member `m007` uses the same weather year in all
  three runs, so a difference at one issue date comes from the initial states.
- **Assimilating files:** the `assimilation` block and the filter settings.
  `esp_sis.yaml` and `esp_sir.yaml` differ only in `run_mode` and names.

## What evaluation writes

- `historic/scores_by_water_year.csv`: one row per water year, window
  (`water_year` or `season`) and estimate. `ensemble` is the equally weighted
  ensemble. `weighted` applies the filter weights to the same members.
- `historic/summary.json`: the same scores pooled over the scored years.
- Benchmark columns compare each run with day-of-year climatology built from
  the full observed record (other years only): `mae_skill` (against the
  climatological median), `mse_skill` (NSE with the seasonal cycle as the
  benchmark) and `anomaly_correlation` / `anomaly_std_ratio` (departures from
  that cycle). KGE and NSE alone reward the seasonal cycle, which climatology
  already has; these show whether a run adds year-specific information.
- `historic/series.nc`: daily observation, means, 10/25/50/75/90 % bands and
  weights.
- `historic/figures/wy_<year>.png`: one figure per water year.
- `forecast/scores_by_issue.csv`: one row per forecast issue date.
- `forecast/summary.json`, `forecast/metrics.nc`: scores per issue month.
- `forecast_bc/`: the same forecast scores after the leave-one-out
  day-of-year bias correction, written only when `evaluation.bias_correction`
  is set. Point `reference_run_dir` at this set's `esp_open_loop` output in
  every file. Run `esp_open_loop` first, or re-score the other runs after it
  finishes; until then `forecast_bc/` is skipped and `evaluation.json` says why.
  See `docs/ESP_BIAS_CORRECTION.md`.
- `forecast/series.nc`: per issue, the forecast mean and 10/25/50/75/90 %
  quantiles with the observation, and CRPS / CRPSS by lead, for fan charts and
  lead-by-lead comparisons between runs.
- `forecast/summary.json` also holds `bss_weighted_<T>y` (Brier skill of the
  peak-exceedance probability with member weights applied) and a weighted PIT
  histogram per issue month. The older unweighted Brier skill and rank
  histograms count SIS members equally, so they cannot show SIS weighting.
- `swe/series.nc`: daily ensemble (and weighted) SWE for every ensemble run,
  with the assimilated observations.
- Forecast CRPS uses the plain (ECDF) estimator for every issue, so weighted
  (SIS) and unweighted issues are scored alike.
- `da/updates.csv`: `N_eff`, tempering, resampling and SWE fit per update.

Compare runs by joining the per-year or per-issue tables on `water_year` or
`init_time` and keeping the rows both runs have.

`notebooks/results_processing/compare_runs.ipynb` does this for a folder of
results: consistency checks, scorecards, paired comparisons with bootstrap
intervals, water-year hydrographs and snowpacks, and forecast skill by issue
month and lead. Set `RESULTS` in its first cell (or the
`SNOWDA_COMPARE_RESULTS` environment variable).

## Anvil

`runs/ross_lumped_comparison_anvil/` holds the same six configs with Anvil paths, the
SUNDIALS SUMMA build, one CPU per member and output on scratch. They are a
path-substituted copy of this folder; the test checks every other setting
matches. Run all six on the same machine: the two SUMMA builds differ.

```bash
cd shell_scripts
./run_case.sh ../runs/ross_lumped_comparison_anvil/smoke/esp_sis.yaml   # a few minutes
./run_case.sh ../runs/ross_lumped_comparison_anvil/*.yaml               # six jobs
```

`run_case.sh` submits one single-node job per config and asks for
`num_workers` CPUs. Add `--dry-run` to print the `sbatch` commands. When a job
ends it copies `evaluation/`, `provenance.json` and `config.resolved.json` to
`outputs/ross_lumped_comparison/<case_name>/<run folder>` in the repo, because
scratch is purged. Set `SNOWDA_RESULTS` to copy somewhere else.

The six jobs can run at the same time. Submit them from one commit;
`provenance.json` records it.

## Notes

- The run ends on 2024-08-01, so water year 2024 has less than 90 % of its
  melt season and is not scored.
- Flood thresholds come from `models/ross_lumped/thresholds/ross_thresholds.csv`.
  With about 43 years, the 10- and 20-year event scores rest on a few events.
- The Anvil configs use `fileManagerANVIL.txt`, `fileManagerANVILEnsMean.txt`
  and `mizurouteANVIL.control`, the same files as `runs/examples/*_anvil.yaml`.
- An SIS forecast keeps every particle and weights each forecast member by its
  likelihood, so `esp.n_members` must be a multiple of `num_ens`. SIR and
  open-loop forecast members are equally weighted. `forecast/scores_by_issue.csv`
  records which applies in `weighting`, with the effective size in `n_eff`.

## Other models

The same six configs exist for every model in `models/`:

| Set | Model |
|---|---|
| `runs/ross_lumped_comparison[_anvil]/` | `models/ross_lumped` (this folder) |
| `runs/chena_lumped_comparison[_anvil]/` | `models/chena_lumped` |
| `runs/ross_distributed_comparison[_anvil]/` | `models/ross_distributed` |
| `runs/chena_distributed_comparison[_anvil]/` | `models/chena_distributed` |

They are generated from `runs/ross_lumped_comparison_anvil/` by
`scripts/generate_comparison_sets.py`, so period, ensemble, ESP, filter and
evaluation settings match Ross; only paths, names, observations and the SWE
station mapping differ. Edit the Ross Anvil set, then re-run the script. Each
folder's README lists what that model still needs before it runs.

Case names are `<model>_<run_mode>` (for example `chena_lumped_esp_sis`), so the
forcing lists written into a shared settings folder and the copied results
never collide between models. `run_case.sh` copies results to
`outputs/<set>/<case_name>/`, where `<set>` is the config's folder without
`_anvil` (for example `outputs/chena_lumped_comparison/`).
