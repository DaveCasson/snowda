# Spatial particle filter (Cantet et al. 2019; Odry et al. 2022)

> **Status: not planned.** snowda keeps one set of weights for the whole catchment and sums the
> log-likelihoods of all stations. See `docs/PARTICLE_FILTER.md` §1, "One set of weights for the
> catchment". This note records the spatial filter that was considered, and why it was not adopted.

This note describes the spatial particle filter (SPF) of Cantet et al. (2019) and its extension by
Odry et al. (2022), as published and as coded in their MATLAB repository. It lists the method's
deficiencies. It does not describe code that exists in snowda.

**Why snowda does not use it.** The SPF was built for a 600,000 km² domain, where one set of weights
would collapse and forcing errors differ from region to region. Its perturbations are correlated
over 200–300 km, so over a single catchment they are close to uniform, and interpolating weights
adds little. What it does add is the deficiencies below: particle identity broken across space
(D1), sites with no new data damping cells (D2), observations counted twice (D3), and an update
without a Bayesian meaning (D5). One set of weights for the catchment avoids all of these. Its
justification and conditions are in `docs/PARTICLE_FILTER.md` §1.

Each statement is tagged by source:

- **[C19]** Cantet et al. (2019), read in full.
- **[O22]** Odry et al. (2022), Sections 1–4.1 read verbatim.
- **[code]** TheDroplets/Snow_spatial_particle_filter, `filtre_particulaire_core.m` and
  `Fonctions/Divers/`. A subagent read the code. Its findings have not been checked line by line,
  so verify each one before relying on it.
- **[inferred]** Our own reasoning from the above. Neither paper states it.

SWE is in mm, which is the same as kg m-2.

## 1. Idea

A snow model (HYDROTEL HSM, temperature index) runs an ensemble of `N` particles at every grid cell
and every observation site. Each particle is a perturbation of the forcing and the SWE state.
The perturbations are correlated in space over a few hundred km and in time over about 20 days.
Assimilation changes only the particle weights, never a particle's state. [C19]

There are observations only at sites, and sites seldom coincide with grid cells. The SPF therefore:

1. updates the particle weights at each site from that site's observations;
2. interpolates the weights, one particle index at a time, from the sites to every grid cell with
   inverse distance weighting (IDW);
3. resamples each cell and each site independently. [C19]

The justification: perturbations are spatially correlated, so a particle that fits the
observation at site `s` should also fit cells near `s`. Cantet Fig. 4 shows that particle weights
have a spatial variogram structure when the perturbation correlation length is `L = 300 km`, and
none when `L = 0`. [C19]

The method interpolates weights, not SWE or innovations. That is its main difference from optimal
interpolation (OI). [C19]

## 2. Algorithm

### Notation

| Symbol | Meaning |
| --- | --- |
| `P_grid`, `P_site`, `P` | grid cells (0.1°), observation sites, and `P = P_grid ∪ P_site` |
| `N` | number of particles (500 in both papers) |
| `x[i,p]` | model state of particle `i` at point `p`. SWE is `SWE[i,p]` |
| `w[p,i]` | weight of particle `i` at point `p`, normalised over `i` |
| `y(s,t)` | observed SWE at site `s` on day `t`. Sparse and asynchronous |

### Parameters

| Parameter | C19 | O22 | code |
| --- | --- | --- | --- |
| Perturbation correlation | `exp(-d²/L²)`, `L = 300 km` | `L = 200 km` | `exp(-d^1.9 / 300^1.9)` |
| Temporal AR(1) `α` | 0.95 (`τ = 20 d`) | same | — |
| State perturbation | `SWE · U[1-γ, 1+γ]`, `γ = 0.02` | same | — |
| Forcing perturbation | additive Gaussian, variance = kriging variance | same | — |
| Observation σ | `0.2·y + 2` | `a·(0.1·y + 1)`, `a = 3` for surveys | `0.3·y + 3` surveys, `y + 10` SR50 |
| Resampling | SIR when `N_eff < 0.8·N` | same | SIR, `seuilNeff = 0.8` |
| Weight interpolation | IDW, parameters not given | IDW, parameters not given | power 2, all sites, no radius, Euclidean km |
| Interpolation cadence | end of each survey week | weekly | every 7th model step |
| Reordering | none | sort, or Schaake shuffle | see deficiency D8 |

### Pseudo-code

```text
SETUP
  XY      ← lat/lon of P projected to km (code: local equirectangular, centred on the mean point)
  Lc      ← chol( exp(-d(XY)² / L²) )
  ε[i]    ← standard normal noise field for each particle i (AR(1) state)
  x[i,p]  ← initial states;   w[p,i] ← 1/N

DAILY LOOP t = 1 … T
  # Prediction: perturbations correlated in space and time
  for each particle i:
      η       ← Lc · N(0, I)
      ε[i]    ← α·ε[i] + sqrt(1-α²)·η
      T̃[i,p]  ← T(p,t)  + σ_krig,T(p,t)  · ε_T[i,p]
      P̃[i,p]  ← max(0, Pr(p,t) + σ_krig,P(p,t) · ε_P[i,p])
      x[i,p]  ← HSM(x[i,p], T̃, P̃, θ)                 # every cell and every site
      SWE[i,p] ← SWE[i,p] · v[i,p],  v ~ U[1-γ, 1+γ]   (spatially correlated)

  # Weight update: only at sites observed today
  for each site s with y(s,t):
      w[s,i] ← w[s,i] · Normal(y(s,t); SWE[i,s], σ_obs(y)²)     for all i
      normalise w[s,:]

  # Weekly step
  if t is an assimilation day and some site weights changed:
      S_used ← every site observed at least once so far        # [code] cumulative, no age limit
      for each cell g in P_grid:
          λ_s    ← d(g,s)^-2 / Σ_{s' in S_used} d(g,s')^-2    # [code] power 2, no radius
          w[g,:] ← Σ_s λ_s · w[s,:]                            # REPLACES the cell's weights
          normalise w[g,:]
      for each p in P:                                          # cells and sites, independently
          if 1 / Σ_i w[p,i]² < 0.8·N:
              idx    ← SIR(w[p,:])                              # independent draws at each p
              x[:,p] ← x[idx,p];   ε[:,p] ← ε[idx,p];   w[p,:] ← 1/N
      [O22] reorder the particles at each p (sort, or Schaake shuffle), weights moving with them

OUTPUT  weighted ensemble statistics of SWE at each p
```

Cell weights are not carried from week to week. Each weekly step overwrites them with values
interpolated from the site weights. Site weights carry forward (`w ← w · L`) until that site is
resampled. [code]

## 3. Deficiencies

### D1. Independent resampling breaks particle identity across space

Resampling at each point draws independently. Afterwards, particle `i` at cell `g` and particle `i`
at a neighbouring site `s` may descend from different ancestors. The next IDW step averages
`w[s,i]` into `w[g,i]` by index. That is only meaningful if index `i` is the same trajectory at both
points. Cantet name the problem (p. 592): interpolation then "brings no information, or in the
worst case, introduces false information". They accept it because there are only about five
surveys a year. [C19] Odry et al. show the result: maps of individual particles become noisy.
Without reordering, the variogram nugget of single particles is about 100–600 cm². [O22]

### D2. Sites with no new data keep contributing, which pulls cells back toward the prior

`S_used` contains every site that has ever been observed. There is no age limit. The code's
`limTempo` option is commented out. [code] A site that has been resampled and not observed since
holds uniform weights `1/N`, and it still enters the IDW sum for every cell. A cell's interpolated
weights are then a mixture of informative weights (from recently observed sites) and uniform
weights (from stale sites). This pulls the cell toward the prior. [inferred]

This works as an implicit damping, but neither paper describes it. Its strength depends on how
many stale sites are nearby and on the IDW geometry. It does not depend on how long ago a site was
observed, or on any error model. So the same observation has a different influence in a dense part
of the network than in a sparse part. [inferred]

### D3. The same observation can be applied twice at a cell

Cell weights are overwritten each week with interpolated site weights. Site weights carry forward
until the site is resampled. Consider a site `s` that was observed in week 1 and not resampled
(`N_eff ≥ 0.8·N`). Its weights still carry the week 1 likelihood in week 2. A nearby cell `g` that
was resampled in week 1 has already absorbed that information into its particles. In week 2, `g`
receives `s`'s week-1 weights again and applies them to its already-resampled particles. The week-1
observation then counts twice at `g`, and it is applied by index to particles whose identity no
longer matches (D1). [inferred]

The interpolated weights are a mixture, so they are flatter than site weights. Cells therefore
cross the `N_eff` threshold less often than sites do. This makes the case uncommon, but the code
does not prevent it.

### D4. IDW has no radius and no physical basis

- **No radius, all sites.** Every site that has ever been observed influences every cell. Power-2
  IDW normalises over all sites, so a cell far from every site receives a distance-weighted
  average of all site weights, not the prior. Distance alone never returns a cell to the prior.
  Only stale uniform sites do (D2). [code, inferred]
- **No terrain.** Distance is horizontal only. Elevation is not used, even though snow depends
  strongly on elevation. [code]
- **Not tuned.** Neither paper gives or tunes the IDW parameters. Cantet report that the choice of
  interpolation method had "very limited impact" in preliminary tests. [C19]
- **Near-coincident points.** The code sets zero distance to `eps`, so a cell that almost
  coincides with a site takes essentially that site's weights. Site coordinates are jittered with
  unseeded `0.01·randn` degrees, so runs are not reproducible. [code]

### D5. Interpolating weights has no Bayesian meaning

A convex combination of normalised weight vectors is not the posterior under any likelihood. It is
a heuristic. It also does not scale correctly with information: two nearby sites that agree should
sharpen the posterior at a cell, but averaging their weights cannot make the cell sharper than
either site. A localised likelihood, for example `w[g,i] ∝ w_prev[g,i] · Π_s L_s(i)^ρ(d(g,s))`
with a taper `ρ` in [0, 1], has a clear meaning and multiplies information correctly. [inferred]

### D6. Point observations are compared with point simulations, but the result is mapped to cells

Sites are simulated at their own coordinates, and their weights are spread to 0.1° cells. The
representativeness error between a point and a cell is folded into σ_obs, and the papers do not
quantify it. Cantet show SWE differences above 30 % between sites less than 1 km apart (Table 3,
Montmorency). [C19]

### D7. Perturbation settings are inconsistent and partly distorted

- The correlation length is 300 km in C19, 200 km in O22, and 300 km with exponent 1.9 in the code.
  O22's text calls `exp(-d²/L²)` an "exponential" model.
- Scaling the perturbations by the kriging variance, which changes in time, weakens the temporal
  correlation of precipitation perturbations (C19 Fig. 3b).
- Additive Gaussian precipitation noise clipped at 0 adds snow more often than it removes it. This
  causes a positive bias in the median SWE before any update (C19 Section 4d).

### D8. Reordering in O22 and in the code

- O22 restores spatial structure afterwards by sorting the particles at each point, or by
  rank-matching them to a historical template (Schaake shuffle). This repairs the maps of
  individual particles, but each particle's trajectory is no longer a single model run. A
  particle's other states (cold content, liquid water, forcing noise `ε`) must be permuted with
  SWE, or they no longer match it. [O22, inferred]
- In the code, the selected option `reordOpt = "SShisto"` writes to `etatsHisto`, which is never
  used afterwards. It appears to have no effect. `SS_EEN.m` is never called. The `ordreCroissant`
  option sorts each pixel on its own, which itself breaks index identity before the next IDW step.
  [code]

### D9. Code-only issues

- `pointsSimu.Alt = pointsSimu.Lat` ("l'altitude = latitude"). This value is passed to the snow
  model as altitude. It looks like a placeholder. [code]
- The 7-day cadence is based on the step index. Its comment says it falls on a Sunday, but
  counting from 1 Sept 1962 it falls on a Friday. [code]

## 4. If spatial weighting is revisited

snowda has no plans to implement this. If a future domain is large enough for one set of weights to
collapse, or stations consistently favour different members (the station-agreement check in
`docs/PARTICLE_FILTER.md` §1), these points avoid the deficiencies above:

- **Spread each date's log-likelihood increment, not accumulated weights.** Use
  `log w[h,i] += Σ_s ρ(d(h,s)) · log L_s(i)` with a taper `ρ ∈ [0, 1]`, such as Gaspari–Cohn with a
  radius. Each observation is used once, influence goes to zero with distance, and stale sites
  have no effect (fixes D2, D3, D5).
- **Resample coherently.** Use one systematic-resampling offset shared by every HRU, with the
  particles in one global order (fixes D1).
- **Restarts.** Per-HRU resampling builds a member's SUMMA restart from several donors. The
  mizuRoute river state cannot be mixed by HRU.
- **Alternatives.** Map station-inferred forcing corrections to the grid (Oberrauch et al. 2024,
  2026), or use an ensemble smoother with localization in a feature space (Alonso-González et al.
  2023, MuSA).

## References

- Alonso-González, E., Aalstad, K., Pirk, N., Mazzolini, M., Treichler, D., Leclercq, P.,
  Westermann, S., López-Moreno, J. I., and Gascoin, S. (2023). Spatio-temporal information
  propagation using sparse observations in hyper-resolution ensemble-based snow data assimilation.
  *Hydrol. Earth Syst. Sci.* 27:4637–4659. doi:10.5194/hess-27-4637-2023
- Cantet, P., Boucher, M.-A., Lachance-Cloutier, S., Turcotte, R., and Fortin, V. (2019). Using a
  particle filter to estimate the spatial distribution of the snowpack water equivalent.
  *J. Hydrometeorol.* 20(4):577–594. doi:10.1175/JHM-D-18-0140.1
- Code: https://github.com/TheDroplets/Snow_spatial_particle_filter (MIT licence).
- Farchi, A., and Bocquet, M. (2018). Review article: Comparison of local particle filters and new
  implementations. *Nonlin. Processes Geophys.* 25:765–807. Background for coherent resampling.
  Citation from memory; check it before publishing.
- Oberrauch, M., et al. (2024). Improving fully distributed snowpack simulations by mapping
  perturbations of meteorological forcings inferred from particle filter assimilation of snow
  monitoring data. *Water Resour. Res.* doi:10.1029/2023WR036994
- Oberrauch, M., Cluzet, B., Magnusson, J., Mazzotti, G., Mott, R., Quéno, L., Webster, C., Zolles,
  T., and Jonas, T. (2026). A high-resolution snow dataset for Switzerland (2016–2025) combining
  physics-based simulations and in situ observations. *The Cryosphere* 20:3387–3403.
  doi:10.5194/tc-20-3387-2026
- Odry, J., Boucher, M.-A., Lachance-Cloutier, S., Turcotte, R., and St-Louis, P.-Y. (2022).
  Large-scale snow data assimilation using a spatialized particle filter: recovering the spatial
  structure of the particles. *The Cryosphere* 16:3489–3506. doi:10.5194/tc-16-3489-2022
- Poterjoy, J. (2016). A localized particle filter for high-dimensional nonlinear systems.
  *Mon. Weather Rev.* 144:59–76. Background for the tapered update in §4. Citation from memory;
  check it before publishing.
