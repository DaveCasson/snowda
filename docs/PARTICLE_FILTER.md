# Particle filter

The particle filter in `snowda/core/particle_filter.py` updates an ensemble of model states with
dated snow observations: model-equivalent SWE for SUMMA (`assimilation_mode: swe`), and SWE or
fSCA for Snow5. A particle is one ensemble member's state. For SUMMA it is the SUMMA restart and
the mizuRoute restart from that same member, stored and copied together. Each particle keeps its
own forcing. All maths is in `core/` and has no file I/O. The workflows
(`run_summa_da`, `run_summa_historic_da`, `run_snow5_da`) read observations, call the core, and
copy restarts.

This note explains how weights are computed and carried, when and how particles are resampled,
how tempering limits collapse, and which settings and diagnostics control each step.

## 1. Weights

### Likelihood

On each assimilation date, every particle `i` is scored against the observations `z` on the
observed HRUs. The likelihood is an independent Gaussian:

```
log L_i = -0.5 * sum_over_HRUs ((x_i - z) / sigma)^2
```

- SWE: `sigma = max(swe_relative_uncertainty * |z|, swe_sigma_floor)` on each HRU, in kg m-2.
  The values are estimated for each basin's stations (§4).
- fSCA (SUMMA): `sigma = fsca_sigma`, one standard deviation in 0–1 fSCA units. It is required in
  `fsca_only` mode. Snow5 uses `z_var`, a variance.

A particle with a non-finite prediction on an observed HRU gets `log L = -inf`, so its weight is 0.

### One set of weights for the catchment

snowda keeps **one weight vector per date for the whole catchment**. The log-likelihoods of all
observed HRUs are **summed** (the likelihoods are multiplied), as in the equation above. A member
scores well only if it fits every station. Resampling copies a member's whole catchment state, so
every HRU keeps one coherent forcing scenario. snowda does not localize weights and does not run a
spatial particle filter. `docs/SPATIAL_PARTICLE_FILTER.md` describes the spatial filter of Cantet
et al. (2019) and Odry et al. (2022) and explains why snowda does not use it.

**Why one set of weights**

- **It is the exact update.** For an ensemble of whole-catchment trajectories, weighting each member
  by the joint likelihood of all observations is the bootstrap filter's Bayesian update.
  Localization is an approximation, added only when the weights collapse.
- **Collapse depends on how informative the observations are, not on how many HRUs there are.**
  The ensemble size needed grows with the variance of the log-likelihood, roughly the number of
  effectively independent observations (Snyder et al. 2008). A few stations, about 50 members and
  tempering (§3) keep this under control. Cluzet et al. (2021) used the same remedy, iterative
  inflation of observation error, in CrocO's variant without localization.
- **The forcing ensemble carries station information to HRUs without stations.** A member that fits
  the stations is kept everywhere, so this only works when each member's forcing errors are
  spatially coherent. "In the absence of correlation, no information can be transferred" (Cluzet et
  al. 2022). snowda's forcing ensemble (GPEP; Casson et al. 2026) samples residuals from spatially
  correlated random fields, as GMET does (Newman et al. 2015). snowda therefore adds no perturbations
  of its own: weighting chooses among equally likely forcing scenarios.
- **The scale is right.** Over a 10-year snow-depth network, Cluzet et al. (2022) found 35–50 km
  localization radii slightly better than assimilating everything together over the Alps and
  Pyrenees (300 km). A single catchment is about the size of their best radius.
- **There is precedent.** Slater and Clark (2006) and Huang et al. (2017) drive Snow-17 with a
  probabilistic, station-based forcing ensemble and make one basin-wide update from SNOTEL.

**Why a sum, not a mean**

| Combination | Meaning | Use |
| --- | --- | --- |
| Sum of `log L` over stations | Fits station A **and** station B | snowda's choice; exact if station errors are independent |
| Mean error, then likelihood | Fits the average | No. Errors of opposite sign cancel, so +50 and −50 mm scores as perfect |
| Mean of `L` | Fits A **or** B | No. A mixture, not a joint update |
| Mean of `log L` | Sum divided by the number of stations | Only as a fixed form of tempering, `beta = 1 / n_stations` |

Errors at different stations may be correlated, for example representativeness errors that share a
cause. The sum then counts the same evidence more than once and the weights collapse too far. The
remedies, in order of preference:

1. Widen `sigma` to include the representativeness error between a point and its HRU.
2. Use tempering (§3). A `beta` that stays well below 1 is the warning sign.
3. Use a full observation covariance across stations, `log L = -0.5 * rᵀ R⁻¹ r`. This is not
   implemented.

**Conditions to check for each catchment**

1. **Ensemble correlation.** In the open loop, SWE at each station's HRU should correlate with SWE
   at the other HRUs. Where it does not, stations cannot inform those HRUs.
2. **Leave one site out.** Weight with every site but one, and compare the held-out site with
   the open loop. Hold out a whole site: a SNOTEL and the snow course beside it are not
   independent of each other.
3. **Site agreement.** Weight with each site alone. Sites that favour very different members
   point to errors within the catchment that one set of weights cannot correct.
4. **Spread and `sigma`.** Forcing-only spread tends to be too narrow (Huang et al. 2017; Sun and
   Margulis 2026). Check that the mean squared innovation is close to `sigma²` plus the ensemble
   variance, and check rank histograms with observation noise added to the members. `beta` (§3)
   is not a test of `sigma` on its own: several informative sites lower it even when `sigma` is
   right.
5. **Streamflow.** The weighted melt-season volume should score no worse than the open loop.

Under SIS these checks need one run. Member states never change, so the weights for any subset of
stations are replayed from that run's `assimilation/` files (`snowda.evaluation.replay`).
`notebooks/results_processing/catchment_weights_diagnostics.ipynb` does all five.

### Weights carry forward between dates

With the model itself as the proposal (the bootstrap filter), the weight recursion is

```
w_k  ∝  w_{k-1} * L_k
```

so the weight after date `k` holds the information from every observation so far, not just the
latest one (Arulampalam et al. 2002, Eq. 63; Doucet and Johansen 2011). After resampling, the
ensemble is equally weighted, so the weights reset to `1/N` before the next date.
`ParticleFilterCore.next_prior(weights, resampled)` applies that rule. A date with no usable
observation leaves the weights unchanged.

For a single forecast issue date, sequential weighting without resampling or tempering gives the
same weights as weighting each particle once by all observations up to that date. That one-shot
weighting is the particle batch smoother of Margulis et al. (2015), with the same observation
vector. Laugh tests check this equivalence. Three things define that observation vector:

- **Observation window.** A station sample is used only if it falls within
  `±obs_window_days` of an assimilation date. It goes to the nearest such date and is used
  once. Samples outside every window are dropped.
- **One sample per station.** Of a station's samples in a date's window, only the one nearest
  the date is used (the earlier one on a tie). A daily SNOTEL station therefore counts once,
  with its value on the date, and is not averaged over the window.
- **Date-assigned values.** Each date's observation is the HRU mean of its stations' samples,
  compared with modelled SWE on the assimilation date, not at each sample's own time.
- **Smoother window.** By default, weights accumulate from the start of the run. With
  `season_start_month` set, the weights reset to equal before the first update of each new
  season. Each season's weights then use only that season's observations, which matches
  Margulis et al., who apply the smoother within one water year.

### Season reset

A season runs from day 1 of `season_start_month` to the day before that date a year later. With
`season_start_month: 10`, 2014-09-30 is in season 2013 and 2014-10-01 starts season 2014.
Before each update, `ParticleFilterCore.season_prior` compares the date of the previous update,
held as the index of the carried weights, with the date of this update. If they fall in
different seasons, the prior becomes equal weights.

- Only the weights reset. Particle states continue unchanged, so last season's snow, soil
  moisture and storage still shape this season's trajectories.
- The reset is applied at the first update of the new season, not on the boundary date. A
  segment that crosses the boundary keeps the previous weights for its streamflow estimate,
  because each segment uses the weights known at its start.
- After a resample, the weights are already equal, so the reset changes nothing.
- The SWE, fSCA and Snow5 paths all use it.

### ESP issue dates without an update

In SWE mode (`run_summa_da`, balanced ESP), the ensemble is also stopped on every `esp.dates`
entry. If a date has no update, because it is not in `assimilation.dates` or because no
station sample falls in its window, the post-DA catalog is still written. It holds the weights
in force on that date: carried from the season's last update, or equal weights after a season
reset or before any update. Particle states are not changed (`resampled: false`), and
`updates.csv` gets no row. A forecast can therefore be issued on a date that is not
assimilated. For example, drop 1 May from `assimilation.dates`, keep it in `esp.dates`, and the
1 May forecast uses the April weights. Before this change, such a date was skipped and no
forecast was issued.

Weights are computed in log space and shifted by their maximum before exponentiating, so very
small weights do not underflow to zero.

| Case | Weight after date k |
| --- | --- |
| `pf_scheme: sis` | `w_{k-1} * L_k`, normalised |
| `pf_scheme: sir`, no resample on the previous date | `w_{k-1} * L_k`, normalised |
| `pf_scheme: sir`, resampled on the previous date | `(1/N) * L_k`, normalised |

The assumption behind multiplying likelihoods is that observation errors are independent between
dates. `_assign_samples` gives each station sample to exactly one date, so no measurement is
counted twice. A station that is wrong in the same way every month (a representativeness error)
breaks the assumption. The remedy is a larger `sigma` or tempering, not dropping earlier weights.

## 2. Effective sample size and resampling

```
N_eff = 1 / sum(w_i^2)
```

`N_eff` equals `N` for equal weights and 1 when one particle holds all the weight. It is not
rounded.

Under `pf_scheme: sir`, the ensemble is resampled when `N_eff <= n_eff_threshold`. A threshold in
`(0, 1]` is a fraction of the ensemble, a value above 1 is a count, and 0 never resamples. The
default is 0.5 for SUMMA and Snow5.

Resampling is systematic (Kitagawa 1996): one random offset, then strides of `1/N` through the
cumulative weights. Particle `i` is copied `floor(N w_i)` or `ceil(N w_i)` times. The donor indices
come back in ascending order, and member `m` takes donor `m`'s SUMMA and mizuRoute restarts.
ESP sampling uses the same function (`systematic_resample`) and then shuffles.

The random offset comes from `pf_seed` and the assimilation date
(`numpy.random.SeedSequence([pf_seed, YYYYMMDDHH])`). A rerun with the same seed copies the same
donors, whichever other dates were assimilated. With `pf_seed` unset, each run draws fresh.

## 3. Tempering

### Why

With one point station standing in for a lumped basin, a tight `sigma` and 50 members, a single
survey can put nearly all the weight on a few particles. Resampling then fills the ensemble with
copies of those few, and the spread that ESP needs is gone. Cluzet et al. (2021) met the same
problem in CrocO, the snowpack particle filter at Météo-France, and inflated the observation
errors iteratively until enough particles survived. Aalstad, Alonso-González et al. (2026) take a
different route in AdaPBS (in MuSA): they rerun the model with new perturbation-parameter proposals
and, between iterations, cap the largest weights so that a set fraction of particles survives.
That needs extra model runs, so it is not what snowda does here.

### What the code does

With `tempering_target` set to a fraction `t` in `(0, 1]`, each update uses

```
w_k  ∝  w_{k-1} * L_k^beta
```

where `beta` is the largest value in `[0, 1]` that keeps

```
N_eff(posterior)  >=  t * N_eff(prior)
```

If the full update already meets the target, `beta = 1` and nothing changes. Otherwise `beta` is
found by bisection to within `1e-6`. The target is relative to the prior `N_eff`, so it is always
reachable. `beta -> 0` returns the prior. Particles with a non-finite prediction are left out of
the prior `N_eff` and keep zero weight for every `beta > 0`.

For a Gaussian likelihood,

```
L^beta = exp(-0.5 * r^2 / sigma^2)^beta = exp(-0.5 * r^2 / (sigma / sqrt(beta))^2)
```

so tempering is the same as inflating `sigma` by `1 / sqrt(beta)` on that date. `sigma / sqrt(beta)`
is the observation error the filter would have needed to keep `t` of its effective members.

### Example

Fifty synthetic particles drawn from 150 ± 40 kg m-2, one observation of 110 kg m-2,
`sigma = 11`:

| `tempering_target` | `beta` | `sigma / sqrt(beta)` | `N_eff` | Weighted mean |
| --- | --- | --- | --- | --- |
| unset | 1.00 | 11.0 | 9.7 / 50 | 114.3 |
| 0.3 | 0.50 | 15.5 | 15.0 / 50 | 118.4 |
| 0.5 | 0.22 | 23.6 | 25.0 / 50 | 125.5 |

A higher target keeps more particles and pulls less toward the observation.

### Choosing a value

- Start below `n_eff_threshold`, for example `tempering_target: 0.3` with `n_eff_threshold: 0.5`.
  Tempering then stops a single date from collapsing the ensemble, and SIR still resamples.
  With `tempering_target >= n_eff_threshold`, a date that starts from equal weights will seldom,
  if ever, resample.
- Read `tempering_beta` in the log and provenance. A `beta` close to 1 means `sigma` was
  realistic. A `beta` that stays well below 1 means the observation error model is too tight,
  most likely because it leaves out representativeness and timing error. Fix the error model
  rather than relying on tempering.
- Tempering is a calibration device, not an exact Bayesian update. `beta < 1` discards part of
  each observation. Report the target and the `beta` values with results.

## 4. Configuration

Top-level keys in the SUMMA pysummada YAML (Snow5 accepts `n_eff_threshold`, `pf_seed`,
`tempering_target`, `season_start_month` and `z_var` at its top level):

```yaml
pf_scheme: sir           # sis: weights only; sir: copy donor restarts when N_eff is low
n_eff_threshold: 0.5     # fraction of N in (0, 1], or a count above 1; 0 never resamples
pf_seed: 42              # optional; reproducible resampling per assimilation date
tempering_target: 0.3    # optional; fraction of prior N_eff to keep on each date
fsca_sigma: 0.1          # required for assimilation_mode: fsca_only
season_start_month: 10   # optional; weights reset to equal at the first update of each season

assimilation:
  swe_relative_uncertainty: 0.10   # one standard deviation, fraction of |observed SWE|
  swe_sigma_floor: 26              # kg m-2
```

### Observation error by basin

`scripts/swe_error_budget.py` estimates `sigma` from the mapped observation file. The error is
that of a model-equivalent value on its HRU: instrument, point-to-HRU representativeness and
quantile-mapping error.

| Basin | Relative | Floor (kg m-2) | Basis |
| --- | --- | --- | --- |
| Ross lumped | 0.15 | 37 | Spread of innovations across snow courses within a survey campaign. Every course is compared with the same lumped state, so model error cancels. |
| Chena lumped | 0.10 | 20 | Error of the station mean, between the bounds below (11 and 27.5 kg m-2). Above the lower bound to allow for errors the sites share. |
| Chena distributed | 0.10 | 26 | Four collocated SNOTEL and snow-course pairs, each sharing an HRU (384 date pairs, 1 March to 1 May). Pooled local error 29 kg m-2; fit `a = 0.10`, `b = 26`. |

The Chena value is a **lower bound** for one station. A pair shares its HRU and its model value,
so their difference holds instrument, within-site and mapping error, but not the error the pair
shares (representativeness of the site for its HRU). The upper bound is the standard deviation of
the innovation against the mapping reference run, 32 to 67 kg m-2 by station, which also holds
model error. The value sits at the bottom of that range because most HRUs average two stations,
which halves the local variance and leaves room for the shared part. Mapped SWE on these HRUs
averages 50 to 130 kg m-2, so the floor applies on most dates. Confirm or change the value with
the innovation check in the diagnostics notebook once ensemble output exists.

On a lumped model every station is on the one HRU, so the filter compares the **mean** of the
stations on a date with lumped SWE: one observation, not a sum over stations. Its error is that of
the mean, not of one station. For Chena lumped (ten stations, five sites, one to ten stations per
date, nine on a typical date) the campaign method gives `sigma_o` = 31 kg m-2 per station (fit
`a = 0.16`, `b = 25`) and a within-site local error of 26. Treating sites as independent, the
error of the mean is about 11 kg m-2 (range 11 to 18 by date): a lower bound. The standard
deviation of the station-mean innovation, 27.5 kg m-2, is the upper bound. The Ross values give
37, above that range, so they are too wide here. The filter uses one `sigma` whatever the number of
stations on a date.

The campaign method does not carry over to a distributed model: each station is compared with its
own HRU, so model error is not common to a campaign. Use `--at-dates` and `--pair` there.

## 5. Diagnostics

Each SUMMA update logs one line, for example (illustrative values):

```
PF update 2014-03-01: beta 0.504, N_eff 15.0 of 50, resampled True, 21 unique donors
```

- `swe_updates` in `provenance.json` records `n_eff`, `tempering_beta`, `season_reset` and
  `resampled` for each SWE date. Run provenance records `pf_scheme`, `n_eff_threshold`,
  `pf_seed`, `tempering_target` and `season_start_month`. A season reset is also logged.
- `assimilation/<date>_swe_weights.csv` holds the posterior weights after carry-forward and
  tempering.
- `assimilation/updates.csv` has one row per SWE date (`n_eff`, `tempering_beta`,
  `season_reset`, `resampled`), and `assimilation/<date>_swe_particles.csv` holds each member's
  SWE on each observed HRU at that date. `assimilation/<date>_swe_obs.csv` holds every station
  sample used.
- `snowda.evaluation.replay` recomputes SIS weights from those two files for any subset of
  stations (`replay_weights`) and scores held-out sites (`leave_group_out_scores`). It is not
  valid for a run that resampled.
- The weighted streamflow is not written during the run. SIS never changes member traces, so
  the evaluation step applies the filter weights to the routed historic ensemble and writes the
  weighted mean and 10/25/50/75/90 % weighted quantiles to `evaluation/historic/series.nc`. A
  day uses the latest update on or before it. With `season_start_month` set, weights return to
  equal on the first day of each season, so one season's weights never reach the next winter.
  See `snowda.evaluation.weights.filter_weight_timeline`.
- `assimilation/post_da_<YYYYMMDDHH>.json` binds each member to its donor's restarts. The number
  of distinct donors there shows how many particles survived resampling.
- Snow5 logs `beta` and `N_eff` and records both for each assimilation time.

## 6. Tests

`laugh_tests/test_particle_filter.py` checks the filter against results known in advance:

- Gaussian weights for one and two HRUs, the `sigma` floor, and alignment by `hruId`.
- Carry-forward: two dates give `w ∝ L1 * L2`; three sequential dates equal one batch-smoother
  weighting; resampling resets to `1/N`; a zero prior stays zero.
- `N_eff` for equal, one-hot and split weights, and no rounding (2.38 stays above 2).
- Kitagawa copy counts, sorted donors, and identical donors from the same seed and date.
- Tempering: two equal-prior particles with `log L = 0` and `-2` and a target `N_eff` of 1.8 give
  `beta = ln 2 / 2` and weights 2/3 and 1/3. Tempered weights equal the Gaussian with
  `sigma / sqrt(beta)` and reach the target `N_eff`. An easy update keeps `beta = 1`, and an
  invalid particle stays at zero.
- Season reset: season boundaries fall on day 1 of the start month. With two dates in winter
  2014 and one in winter 2015, the 2015 weights equal the 2015 likelihood alone, and without the
  reset all three multiply.

Run them with `python -m laugh_tests`.

## 7. Known limits

- Snow5's Schaake shuffle reorders state values across members after weighting. With unequal
  carried weights, a member's weight no longer describes its state. Use the shuffle only with an
  equally weighted (resampled) ensemble until this is resolved.
- Resampling copies states exactly. Diversity after resampling comes only from each member's own
  forcing. Perturbing precipitation per particle (Magnusson et al. 2017) with Liu–West jitter of the
  multiplier (Liu and West 2001) is the next step if impoverishment persists.
- Snow5 fSCA still defaults `z_var` to 1.0, which is too wide for a quantity in [0, 1].
- The SWE observations are quantile mapped to the climatology of one run forced by the
  ensemble-mean forcing, and the filter compares them with members. If the members' climatology
  differs from that run's, the observations carry a constant offset. The diagnostics notebook
  checks this (section 2). On Chena the mapping changes the values a great deal (Upper Chena:
  observed mean 157 to 176 kg m-2 on assimilation dates, mapped 51 to 55), so the check matters.
- One set of weights for the catchment (§1) chooses whole forcing scenarios. It cannot correct an
  error in one part of the catchment differently from another. Station errors are assumed
  independent. A full observation covariance across stations is not implemented.

## References

- Aalstad, K., Alonso-González, E., Pirk, N., Westermann, S., Willmes, C., and Yang, R. (2026).
  Evolving beyond collapse: an adaptive particle batch smoother for cryospheric data assimilation.
  *Geosci. Model Dev.* 19:8565.
- Arulampalam, M. S., Maskell, S., Gordon, N., and Clapp, T. (2002). A tutorial on particle filters
  for online nonlinear/non-Gaussian Bayesian tracking. *IEEE Trans. Signal Process.* 50(2):174–188.
  doi:10.1109/78.978374
- Cantet, P., Boucher, M.-A., Lachance-Cloutier, S., Turcotte, R., and Fortin, V. (2019). Using a
  particle filter to estimate the spatial distribution of the snowpack water equivalent.
  *J. Hydrometeorol.* 20(4):577–594. doi:10.1175/JHM-D-18-0140.1
- Casson, D. R., Tang, G., Vásquez, N., Wood, A. W., and Clark, M. P. (2026). Propagating
  meteorological uncertainty in physically based mountain snow modeling. *The Cryosphere*
  20:5895–5940. doi:10.5194/tc-20-5895-2026
- Cluzet, B., Lafaysse, M., Cosme, E., Albergel, C., Meunier, L.-F., and Dumont, M. (2021).
  CrocO_v1.0: a particle filter to assimilate snowpack observations in a spatialised framework.
  *Geosci. Model Dev.* 14:1595–1614. doi:10.5194/gmd-14-1595-2021
- Cluzet, B., Lafaysse, M., Deschamps-Berger, C., Vernay, M., and Dumont, M. (2022). Propagating
  information from snow observations with CrocO ensemble data assimilation system: a 10-years case
  study over a snow depth observation network. *The Cryosphere* 16:1281–1298.
  doi:10.5194/tc-16-1281-2022
- Doucet, A., and Johansen, A. M. (2011). A tutorial on particle filtering and smoothing: fifteen
  years later. In *The Oxford Handbook of Nonlinear Filtering*. Oxford University Press.
- Huang, C., Newman, A. J., Clark, M. P., Wood, A. W., and Zheng, X. (2017). Evaluation of snow data
  assimilation using the ensemble Kalman filter for seasonal streamflow prediction in the western
  United States. *Hydrol. Earth Syst. Sci.* 21:635–650. doi:10.5194/hess-21-635-2017
- Kitagawa, G. (1996). Monte Carlo filter and smoother for non-Gaussian nonlinear state space
  models. *J. Comput. Graph. Stat.* 5(1):1–25. doi:10.1080/10618600.1996.10474692
- Liu, J., and West, M. (2001). Combined parameter and state estimation in simulation-based
  filtering. In *Sequential Monte Carlo Methods in Practice*. Springer.
  doi:10.1007/978-1-4757-3437-9_10
- Magnusson, J., Winstral, A., Stordal, A. S., Essery, R., and Jonas, T. (2017). Improving
  physically based snow simulations by assimilating snow depths using the particle filter.
  *Water Resour. Res.* 53(2):1125–1143. doi:10.1002/2016WR019092
- Margulis, S. A., Girotto, M., Cortés, G., and Durand, M. (2015). A particle batch smoother
  approach to snow water equivalent estimation. *J. Hydrometeorol.* 16(4):1752–1772.
  doi:10.1175/JHM-D-14-0177.1
- Newman, A. J., Clark, M. P., Craig, J., Nijssen, B., Wood, A., Gutmann, E., Mizukami, N.,
  Brekke, L., and Arnold, J. R. (2015). Gridded ensemble precipitation and temperature estimates for
  the contiguous United States. *J. Hydrometeorol.* 16(6):2481–2500. doi:10.1175/JHM-D-15-0026.1
- Odry, J., Boucher, M.-A., Lachance-Cloutier, S., Turcotte, R., and St-Louis, P.-Y. (2022).
  Large-scale snow data assimilation using a spatialized particle filter: recovering the spatial
  structure of the particles. *The Cryosphere* 16:3489–3506. doi:10.5194/tc-16-3489-2022
- Slater, A. G., and Clark, M. P. (2006). Snow data assimilation via an ensemble Kalman filter.
  *J. Hydrometeorol.* 7(3):478–493. doi:10.1175/JHM505.1
- Snyder, C., Bengtsson, T., Bickel, P., and Anderson, J. (2008). Obstacles to high-dimensional
  particle filtering. *Mon. Weather Rev.* 136(12):4629–4640. doi:10.1175/2008MWR2529.1
- Sun, H., and Margulis, S. A. (2026). Assessing the impact of meteorological forcing and its
  uncertainty on snow modeling and reanalysis. *The Cryosphere* 20:3345–3367.
  doi:10.5194/tc-20-3345-2026
