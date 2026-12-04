# ESP streamflow bias correction (leave-one-out day-of-year ratio)

Optional post-processing of ESP traces at evaluation time. The raw forecasts
are always scored into `evaluation/forecast/`; with this option the corrected
forecasts are scored the same way into `evaluation/forecast_bc/`, so the two
can be compared issue by issue.

## Method

Sturtevant et al. (2026, JAWRA 62:e70159, §2.2.4 and Fig. 4) correct
systematic errors in the simulated annual cycle with multiplicative
day-of-year (DOY) factors:

1. Pair the observed record with a continuous retrospective (historic)
   simulation, day by day.
2. For hindcast water year Y, take the mean observed and the mean simulated
   flow on each DOY over all other years.
3. Smooth each climatology with a centred 14-day rolling mean.
4. Factor(Y, DOY) = smoothed observed / smoothed simulated.
5. Multiply every ESP trace issued in water year Y by the factor for its
   valid DOY.

The factors scale all members of one issue alike, so ranks, likelihood
weights and the relative spread are unchanged. The correction removes bias in
the timing and size of the mean annual cycle. It does not correct
flow-dependent bias, which is the same in wet and dry years, or the spread.

In the paper, median absolute AMJJ bias fell from 10.7 % to 2.2 % and nRMSE
from 35.5 % to 28.4 % across 13 sites, with R² almost unchanged.

## Choices made here

The paper does not state these:

| Choice | Here |
|---|---|
| Unit left out | The water year of the issue date (`evaluation.water_year_start_month`), so all issues of one season share factors |
| Smoothing | Each climatology is smoothed before the ratio; the window wraps from 31 December to 1 January |
| Ratio | Ratio of means over paired days (both an observation and a simulation) |
| 29 February | Shares DOY 59 with 28 February (365-day calendar) |
| Sparse DOYs | A DOY seen in fewer than `min_years` other years gets factor 1 |
| Reference simulation | The member mean of the routed historic flow of `reference_run_dir` |

`factor_bounds` and `sim_floor` are protections the paper does not use, for
low and ice-affected winter flow, where the ratio becomes unstable (Fig. 4
reaches about 3.9). Both are off by default.

### Which reference run

Use the **open-loop** historic ensemble (`esp_open_loop`). Its members use
the same forcing ensemble as the ESP traces. The `deterministic` run is
forced by the ensemble-mean forcing, which smooths precipitation and has a
different bias. After a SIR resample the historic segments are no longer an
open loop, so in a comparison set every run should point at the same
`esp_open_loop` output. The factors are then identical, and differences
between runs still come only from the initial states and their weights.

Without `reference_run_dir` the evaluated run's own historic flow is used,
with a warning for assimilating runs.

## Configuration

```yaml
evaluation:
  # ...
  bias_correction:
    method: doy_ratio_loo          # the only method so far
    reference_run_dir: ../../outputs/ross_lumped_comparison/esp_open_loop
    window_days: 14
    min_years: 10
    factor_bounds: null            # e.g. [0.25, 4]
    sim_floor: null                # m3 s-1, lower limit on the simulated climatology
```

`reference_run_dir` may be a run folder or the `output_dir` above timestamped
run folders. Then the newest *finished* folder with routed historic output is
used and logged; a folder is finished once its `evaluation/evaluation.json`
exists, and the run being evaluated counts as finished, so `esp_open_loop` is
its own reference. A relative path resolves against the YAML file.

If no finished reference exists yet (the comparison runs were submitted
together and the open loop is still running), the raw forecast scores are
written as usual, `forecast_bc/` is skipped, and `evaluation.json` records the
reason in `bias_correction_skipped`. Score the run again once the open loop
has finished.

Every file of the comparison sets (`runs/*_comparison*/`, not the `smoke/`
files) carries this block, pointing at its own set's `esp_open_loop`
`output_dir`, with the paper's settings (no bounds, no floor).

To score an existing run with the correction, add the block to its config and
run `python -m snowda.workflows.evaluate_run <run_dir> --config <yaml>`.

## Outputs

- `forecast_bc/scores_by_issue.csv`, `summary.json`, `metrics.nc`,
  `metrics.json`, `series.nc`: as in `forecast/`, for corrected traces.
  `summary.json` adds a `bias_correction` record with the settings, the
  reference folder and the factor range.
- `forecast_bc/bc_factors.nc`: `factor`, `obs_climatology`,
  `sim_climatology` and `n_years` on `(water_year, doy)`. Row Y leaves water
  year Y out.
- `forecast_bc/figures/bc_factors.png`: every factor curve against DOY.
- `forecast_bc/figures/bc_wy_<year>.png`: raw ESP, factors and corrected ESP
  for one water year (the layout of Fig. 4).
- `forecast_bc/figures/raw_vs_bc_scores.png`: volume error, volume CRPSS and
  mean daily CRPSS per issue, raw against corrected.

## Code

- `snowda.core.bias_correction`: DOY calendar, circular smoothing,
  leave-one-out factors, application. No I/O.
- `snowda.evaluation.forecast`: `fit_bias_factors`, `bias_correct_forecasts`,
  `score_forecasts`, `bias_factors_dataset`.
- `snowda.evaluation.run`: `_evaluate_forecast_bc` and the reference lookup.
- Tests: `tests/test_bias_correction.py`.

## What to check on real runs

- March and April leads at Chena and Ross, which are under ice. If the factors
  there are large and the corrected early-lead CRPS is worse than raw, try
  `factor_bounds` or `sim_floor`, and report both versions.
- Whether `forecast_bc` improves volume bias without lowering correlation.
  The paper found it slightly worse at a few sites.

## Related literature

- Hashino, Bradley and Schwartz (2007), *Evaluation of bias-correction methods
  for ensemble streamflow volume forecasts*, HESS 11, 939–950. Three
  corrections of ESP traces fitted on a historical simulation; all removed
  unconditional bias. This is the closest precedent.
- Lucatero et al. (2018), HESS 22, 3601–3617. Post-processing streamflow
  removed mean bias better than correcting the forcing (linear scaling, QM).
- Farmer, Over and Kiang (2018), HESS 22, 5741–5758. Bias correction of daily
  simulated flow through flow-duration curves: a route to the flow-dependent
  (tail) bias that a single DOY factor cannot fix.
- Mendoza et al. (2017), HESS 21, 3915–3935. ESP had high correlation but
  greater bias than statistical alternatives.
