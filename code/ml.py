"""ML surrogate for simulated failure impact.

Target  : impact = share of other consumers' demand left unserved after the
          node fails, from the hydraulic cascade simulation (expensive: one
          or more non-linear network solves per node).
Inputs  : quantities available WITHOUT any failure simulation - graph
          centralities, demand-weighted graph measures and the intact-network
          operating state. No input is an algebraic function of the target.
Testing : (i) grouped K-fold over synthetic networks (whole networks held
          out), repeated with reshuffled groups; (ii) transfer: train on the
          synthetic ensemble only, test on the two real networks.
"""
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score, mean_absolute_error

CENT = ['degree', 'betweenness', 'closeness', 'pagerank', 'eigenvector', 'composite']
FS = {
    'T':   [c + '_r' for c in CENT] + ['dist_source_r', 'articulation', 'is_source', 'is_sink'],
}
FS['TD'] = FS['T'] + ['dw_betweenness_r', 'dw_betweenness', 'own_demand_share', 'islanding_share']
FS['TDH'] = FS['TD'] + ['p_margin', 'throughput_share', 'vmax_incident', 'load_ratio']


def prepare(df):
    df = df.copy()
    g = df.groupby(['net', 'scenario', 'level'])
    for c in CENT + ['dw_betweenness']:
        df[c + '_r'] = g[c].rank(pct=True)
    df['dist_source_r'] = g['dist_source_km'].rank(pct=True)
    df['is_source'] = (df['kind'] == 'source').astype(int)
    df['is_sink'] = (df['kind'] == 'sink').astype(int)
    df['load_ratio'] = df['alpha'] / df['alpha_star'].replace(0, np.nan)
    df['group'] = df['net'] + '|' + df['scenario'] + '|' + df['level']
    return df.fillna(0.0)


def models(seed=0):
    return {
        'Ridge': make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13))),
        'RandomForest': RandomForestRegressor(n_estimators=300, min_samples_leaf=3, n_jobs=2, random_state=seed),
        'GradBoost': HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                                   l2_regularization=1.0, random_state=seed),
    }


def topk_precision(y, s, frac=0.1):
    k = max(1, int(round(frac * len(y))))
    t = set(np.argsort(-y)[:k]); p = set(np.argsort(-s)[:k])
    return len(t & p) / k


def per_group_metrics(df, score_col, target='impact'):
    rows = []
    for g, d in df.groupby('group'):
        y, s = d[target].values, d[score_col].values
        if np.std(y) < 1e-12:
            continue
        rho = spearmanr(s, y).correlation if np.std(s) > 0 else 0.0
        rows.append(dict(group=g, spearman=rho, top10=topk_precision(y, s)))
    return pd.DataFrame(rows)


def ci(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) < 2:
        return (np.nan, np.nan, np.nan)
    m = x.mean(); h = 1.96 * x.std(ddof=1) / np.sqrt(len(x))
    return (m, m - h, m + h)


def grouped_cv(df, fs, n_rep=5, k=5):
    res = []
    nets = df['net'].unique()
    for rep in range(n_rep):
        rng = np.random.default_rng(rep)
        perm = {n: i for i, n in enumerate(rng.permutation(nets))}
        grp = df['net'].map(perm).values
        for name, mdl in models(rep).items():
            pred = np.zeros(len(df))
            for tr, te in GroupKFold(n_splits=k).split(df, groups=grp):
                mdl.fit(df.iloc[tr][FS[fs]].values, df.iloc[tr]['impact'].values)
                pred[te] = mdl.predict(df.iloc[te][FS[fs]].values)
            d = df.assign(pred=pred)
            pg = per_group_metrics(d, 'pred')
            res.append(dict(rep=rep, model=name, features=fs,
                            r2=r2_score(d['impact'], pred), mae=mean_absolute_error(d['impact'], pred),
                            spearman=pg['spearman'].mean(), top10=pg['top10'].mean()))
    return pd.DataFrame(res)


def transfer(train, tests, fs, seeds=(0, 1, 2, 3, 4)):
    res, preds = [], {}
    for seed in seeds:
        for name, mdl in models(seed).items():
            mdl.fit(train[FS[fs]].values, train['impact'].values)
            for fam, te in tests.items():
                p = mdl.predict(te[FS[fs]].values)
                d = te.assign(pred=p)
                pg = per_group_metrics(d, 'pred')
                res.append(dict(seed=seed, model=name, features=fs, test=fam,
                                r2=r2_score(te['impact'], p), mae=mean_absolute_error(te['impact'], p),
                                spearman=pg['spearman'].mean(), top10=pg['top10'].mean()))
                if seed == 0:
                    preds[(name, fs, fam)] = p
    return pd.DataFrame(res), preds


def perm_importance(df, fs='TDH', n_rep=3):
    rows = []
    nets = df['net'].unique()
    for rep in range(n_rep):
        rng = np.random.default_rng(100 + rep)
        test_nets = set(rng.choice(nets, size=len(nets) // 5, replace=False))
        te = df['net'].isin(test_nets)
        mdl = models(rep)['GradBoost'].fit(df[~te][FS[fs]].values, df[~te]['impact'].values)
        pi = permutation_importance(mdl, df[te][FS[fs]].values, df[te]['impact'].values,
                                    n_repeats=10, random_state=rep, scoring='r2')
        for f, m in zip(FS[fs], pi.importances_mean):
            rows.append(dict(rep=rep, feature=f, importance=m))
    return pd.DataFrame(rows)
