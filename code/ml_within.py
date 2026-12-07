"""Within-network, across-scenario surrogate: train on some demand days of a
network, test on held-out days of the same network (grouped by scenario)."""
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score, mean_absolute_error
import ml
OUT = '../results/'
real = ml.prepare(pd.concat([pd.read_csv(OUT + 'nodes_gl134.csv'), pd.read_csv(OUT + 'nodes_gl40.csv')]))
real = real[real.level == 'near_cap'].reset_index(drop=True)
FS = {'T': ml.FS['T'], 'TD': ml.FS['TD'], 'TDH': [f for f in ml.FS['TDH'] if f != 'load_ratio']}
rows = []
for fam in ['GasLib-134', 'GasLib-40']:
    df = real[real.family == fam].reset_index(drop=True)
    scen = df['scenario'].unique()
    for rep in range(5):
        rng = np.random.default_rng(rep); perm = {s: i for i, s in enumerate(rng.permutation(scen))}
        grp = df['scenario'].map(perm).values
        for fs, cols in FS.items():
            for name, mdl in ml.models(rep).items():
                pred = np.zeros(len(df))
                for tr, te in GroupKFold(5).split(df, groups=grp):
                    mdl.fit(df.iloc[tr][cols].values, df.iloc[tr]['impact'].values)
                    pred[te] = mdl.predict(df.iloc[te][cols].values)
                d = df.assign(pred=pred); pg = ml.per_group_metrics(d, 'pred')
                rows.append(dict(test=fam, rep=rep, features=fs, model=name, r2=r2_score(df['impact'], pred),
                                 mae=mean_absolute_error(df['impact'], pred), spearman=pg.spearman.mean(), top10=pg.top10.mean()))
r = pd.DataFrame(rows); r.to_csv(OUT + 'ml_within_network.csv', index=False)
s = r.groupby(['test', 'features', 'model'])[['r2', 'mae', 'spearman', 'top10']].agg(['mean', 'std']).round(3)
s.to_csv(OUT + 'table_ml_within.csv'); print(s.to_string())

# memorisation baseline: each node's mean impact over the training days
rows = []
for fam in ['GasLib-134', 'GasLib-40']:
    df = real[real.family == fam].reset_index(drop=True); scen = df.scenario.unique()
    for rep in range(5):
        rng = np.random.default_rng(rep); perm = {s: i for i, s in enumerate(rng.permutation(scen))}
        grp = df.scenario.map(perm).values; pred = np.zeros(len(df))
        for tr, te in GroupKFold(5).split(df, groups=grp):
            m = df.iloc[tr].groupby('node').impact.mean(); pred[te] = df.iloc[te].node.map(m).fillna(0).values
        d = df.assign(pred=pred); pg = ml.per_group_metrics(d, 'pred')
        rows.append(dict(test=fam, r2=r2_score(df.impact, pred), mae=mean_absolute_error(df.impact, pred),
                         spearman=pg.spearman.mean(), top10=pg.top10.mean()))
b = pd.DataFrame(rows); b.to_csv(OUT + 'ml_within_node_mean_baseline.csv', index=False)
print(b.groupby('test').mean().round(3).to_string())
