import xarray as xr, pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
ds = xr.open_dataset('/Users/dcasson/Data/ross_best_1981_2024_rank0001_sample000001_timestep.nc')
import sys; SEG=int(sys.argv[1])
q = ds.Q_reach.sel(seg=SEG).isel(method=0).to_series()
q.index = q.index - pd.Timedelta(seconds=1)  # hour-ending stamps -> keep in correct day
sim = q.resample('D').mean()
print("sim hourly range", q.index.min(), q.index.max(), "n", len(q))
obs = pd.read_csv('data/ross_daily_discharge.csv', parse_dates=['date']).set_index('date')['discharge_cms']
df = pd.concat({'sim': sim, 'obs': obs}, axis=1).dropna()
def stats(d):
    s, o = d.sim.values, d.obs.values
    nse = 1 - np.sum((s-o)**2)/np.sum((o-o.mean())**2)
    r = np.corrcoef(s, o)[0,1]; a = s.std()/o.std(); b = s.mean()/o.mean()
    kge = 1 - np.sqrt((r-1)**2 + (a-1)**2 + (b-1)**2)
    return dict(n=len(d), NSE=nse, KGE=kge, r=r, alpha=a, beta=b, start=d.index.min().date(), end=d.index.max().date())
full = stats(df); post = stats(df[df.index >= '1982-01-01'])
print("full:", full); print("excl 1981 spin-up:", post)
fig, axes = plt.subplots(2, 1, figsize=(14, 8), gridspec_kw={'height_ratios': [2, 1]})
ax = axes[0]
ax.plot(df.index, df.obs, color='k', lw=0.7, label='Observed (09BA001)')
ax.plot(df.index, df.sim, color='tab:blue', lw=0.7, alpha=0.85, label=f'SUMMA-mizuRoute seg {SEG}')
ax.set_ylabel('Discharge (m³ s⁻¹)'); ax.legend(loc='upper left')
ax.axvspan(pd.Timestamp('1981-01-01'), pd.Timestamp('1982-01-01'), color='0.85', label='Spin-up (excluded)')
ax.legend(loc='upper left'); ax.set_ylim(0, 1.1*df.loc['1982':, ['sim','obs']].max().max())
ax.set_title(f"Ross River seg {SEG} — daily Q, 1982–2024  |  NSE = {post['NSE']:.3f}, KGE = {post['KGE']:.3f} "
             f"(r={post['r']:.2f}, α={post['alpha']:.2f}, β={post['beta']:.2f}; n={post['n']})")
d2=df[df.index>='1982-01-01']; clim = d2.groupby(d2.index.dayofyear).mean()
axes[1].plot(clim.index, clim.obs, 'k', label='Observed'); axes[1].plot(clim.index, clim.sim, 'tab:blue', label='Simulated')
axes[1].set_xlabel('Day of year'); axes[1].set_ylabel('Mean Q (m³ s⁻¹)'); axes[1].legend(); axes[1].set_title('Mean annual hydrograph (1982–2024)')
fig.tight_layout(); fig.savefig(f'outputs/ross_seg{SEG}_sim_vs_obs.png', dpi=150)
