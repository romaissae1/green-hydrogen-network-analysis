"""Residual surrogate: impact = islanding share (exact, graph) + learned hydraulic excess."""
import numpy as np, pandas as pd
from sklearn.metrics import r2_score, mean_absolute_error
import ml
OUT = '../results/'
syn = ml.prepare(pd.read_csv(OUT + 'nodes_synth.csv')); syn = syn[syn.level == 'near_cap'].reset_index(drop=True)
real = ml.prepare(pd.concat([pd.read_csv(OUT + 'nodes_gl134.csv'), pd.read_csv(OUT + 'nodes_gl40.csv')]))
real = real[real.level == 'near_cap']
tests = {'GasLib-134': real[real.family == 'GasLib-134'], 'GasLib-40': real[real.family == 'GasLib-40']}
FS = {'TD': ml.FS['TD'], 'TDH': [f for f in ml.FS['TDH'] if f != 'load_ratio']}
rows = []
for fs, cols in FS.items():
    for seed in range(5):
        for name, mdl in ml.models(seed).items():
            if name == 'Ridge':
                continue
            mdl.fit(syn[cols].values, syn['hydraulic_excess'].values)
            for fam, te in tests.items():
                p = np.clip(te['islanding_share'].values + mdl.predict(te[cols].values), 0, 1)
                d = te.assign(pred=p); pg = ml.per_group_metrics(d, 'pred')
                rows.append(dict(features=fs, model=name, test=fam, seed=seed, r2=r2_score(te['impact'], p),
                                 mae=mean_absolute_error(te['impact'], p), spearman=pg.spearman.mean(), top10=pg.top10.mean()))
r = pd.DataFrame(rows)
print(r.groupby(['test', 'features', 'model'])[['r2', 'mae', 'spearman', 'top10']].agg(['mean', 'std']).round(3).to_string())
for fam, te in tests.items():
    p = te['islanding_share'].values; d = te.assign(pred=p); pg = ml.per_group_metrics(d, 'pred')
    print(fam, 'islanding only: R2 %.3f MAE %.3f rho %.3f top10 %.3f' % (r2_score(te['impact'], p), mean_absolute_error(te['impact'], p), pg.spearman.mean(), pg.top10.mean()))
r.to_csv(OUT + 'ml_residual_transfer.csv', index=False)
