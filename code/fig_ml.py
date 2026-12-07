"""ML summary figure: baselines vs surrogate across validation schemes."""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupKFold
import ml
OUT = '../results/'
BLUE, LBLUE, ORANGE, AQUA, YELLOW, GRAY, INK = '#257de0', '#84b9f3', '#f47230', '#00b894', '#f2a600', '#9c9c9c', '#222222'
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 300, 'font.family': 'DejaVu Sans'})
base = pd.read_csv(OUT + 'ml_baselines.csv'); tr = pd.read_csv(OUT + 'ml_transfer.csv')
wi = pd.read_csv(OUT + 'ml_within_network.csv'); nm = pd.read_csv(OUT + 'ml_within_node_mean_baseline.csv')
cv = pd.read_csv(OUT + 'ml_grouped_cv.csv')
rows = []
for fam in ['GasLib-134', 'GasLib-40']:
    b = base[base.test == fam].set_index('measure')
    rows += [(fam, r'Composite $\Phi$', b.loc['composite', 'spearman'], 0, b.loc['composite', 'top10'], 0, GRAY),
             (fam, 'Islanding share (graph)', b.loc['islanding_share', 'spearman'], 0, b.loc['islanding_share', 'top10'], 0, YELLOW)]
    t = tr[(tr.test == fam) & (tr.features == 'TDH') & (tr.model == 'RandomForest')]
    rows.append((fam, 'Surrogate trained on synthetic', t.spearman.mean(), t.spearman.std(), t.top10.mean(), t.top10.std(), ORANGE))
    n_ = nm[nm.test == fam]
    rows.append((fam, 'Node mean of training days', n_.spearman.mean(), n_.spearman.std(), n_.top10.mean(), n_.top10.std(), LBLUE))
    w = wi[(wi.test == fam) & (wi.features == 'TDH') & (wi.model == 'RandomForest')]
    rows.append((fam, 'Surrogate trained on other days', w.spearman.mean(), w.spearman.std(), w.top10.mean(), w.top10.std(), BLUE))
R = pd.DataFrame(rows, columns=['fam', 'method', 'rho', 'rho_sd', 'top', 'top_sd', 'c'])
R.to_csv(OUT + 'table_ml_summary.csv', index=False)
fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), gridspec_kw=dict(width_ratios=[1, 1, 0.9]))
for ax, metric, lab in [(axes[0], 'rho', 'Spearman ρ with simulated impact'), (axes[1], 'top', 'top-10% precision')]:
    for i, fam in enumerate(['GasLib-134', 'GasLib-40']):
        s = R[R.fam == fam].reset_index(drop=True)
        for j, r in s.iterrows():
            x = i + (j - 2) * 0.16
            ax.bar(x, r[metric], width=0.14, color=r.c, label=r.method if i == 0 else None)
            if r[metric + '_sd'] > 0:
                ax.errorbar(x, r[metric], yerr=r[metric + '_sd'], fmt='none', ecolor=INK, lw=0.8, capsize=1.5)
    ax.set_xticks([0, 1]); ax.set_xticklabels(['GasLib-134', 'GasLib-40']); ax.set_ylim(0, 1.05)
    ax.set_ylabel(lab); ax.grid(axis='y', color='#e6e6e6', lw=0.6)
axes[0].set_title('(a) Ranking agreement', loc='left', fontsize=10); axes[1].set_title('(b) Identification of top nodes', loc='left', fontsize=10)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=5, frameon=False, fontsize=8)
# (c) predicted vs simulated, within-network GasLib-134
real = ml.prepare(pd.concat([pd.read_csv(OUT + 'nodes_gl134.csv')])); df = real[real.level == 'near_cap'].reset_index(drop=True)
cols = [f for f in ml.FS['TDH'] if f != 'load_ratio']
rng = np.random.default_rng(0); scen = df.scenario.unique(); perm = {s: i for i, s in enumerate(rng.permutation(scen))}
pred = np.zeros(len(df)); mdl = ml.models(0)['RandomForest']
for trn, te in GroupKFold(5).split(df, groups=df.scenario.map(perm)):
    mdl.fit(df.iloc[trn][cols].values, df.iloc[trn].impact.values); pred[te] = mdl.predict(df.iloc[te][cols].values)
ax = axes[2]; ax.scatter(df.impact, pred, s=7, alpha=0.35, color=BLUE, lw=0)
lim = max(df.impact.max(), pred.max()) * 1.05; ax.plot([0, lim], [0, lim], color=GRAY, ls='--', lw=1)
from sklearn.metrics import r2_score
ax.text(0.04, 0.96, f'R² = {r2_score(df.impact, pred):.2f} (held-out days)', transform=ax.transAxes, va='top', fontsize=8)
ax.set_xlabel('simulated impact'); ax.set_ylabel('predicted impact'); ax.grid(color='#e6e6e6', lw=0.6)
ax.set_title('(c) GasLib-134, held-out days', loc='left', fontsize=10)
plt.tight_layout(rect=(0, 0.08, 1, 1)); plt.savefig(OUT + 'fig_ml_summary.png', bbox_inches='tight'); plt.close()
print(R.round(3).to_string())
