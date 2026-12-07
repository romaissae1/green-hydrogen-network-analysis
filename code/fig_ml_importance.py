"""Permutation importance of the within-network surrogate (GasLib-134, held-out days)."""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupKFold
from sklearn.inspection import permutation_importance
import ml
from run_ml import NICE_F
OUT = '../results/'
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 300, 'font.family': 'DejaVu Sans'})
df = ml.prepare(pd.read_csv(OUT + 'nodes_gl134.csv')); df = df[df.level == 'near_cap'].reset_index(drop=True)
cols = [f for f in ml.FS['TDH'] if f != 'load_ratio']
rows = []
for rep in range(3):
    rng = np.random.default_rng(rep); scen = df.scenario.unique(); perm = {s: i for i, s in enumerate(rng.permutation(scen))}
    for k, (tr, te) in enumerate(GroupKFold(5).split(df, groups=df.scenario.map(perm))):
        mdl = ml.models(rep)['RandomForest'].fit(df.iloc[tr][cols].values, df.iloc[tr].impact.values)
        pi = permutation_importance(mdl, df.iloc[te][cols].values, df.iloc[te].impact.values, n_repeats=5, random_state=rep, scoring='r2', n_jobs=2)
        rows += [dict(rep=rep, fold=k, feature=f, importance=m) for f, m in zip(cols, pi.importances_mean)]
r = pd.DataFrame(rows); r.to_csv(OUT + 'ml_permutation_importance_gl134.csv', index=False)
s = r.groupby('feature').importance.agg(['mean', 'std']).sort_values('mean'); print(s.round(3).to_string())
fig, ax = plt.subplots(figsize=(6.5, 4.8)); y = np.arange(len(s))
ax.barh(y, s['mean'], xerr=s['std'], color='#257de0', ecolor='#222', capsize=2, height=0.6)
ax.set_yticks(y); ax.set_yticklabels([NICE_F.get(f, f) for f in s.index], fontsize=8)
ax.set_xlabel('permutation importance: drop in R² on held-out days (mean ± sd, 15 folds)')
ax.axvline(0, color='#888', lw=0.6); ax.grid(axis='x', color='#e6e6e6', lw=0.6)
plt.tight_layout(); plt.savefig(OUT + 'fig_ml_importance.png', bbox_inches='tight'); plt.close()
