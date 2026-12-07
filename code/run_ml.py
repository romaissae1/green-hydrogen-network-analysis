"""ML experiments: grouped CV on the synthetic ensemble, transfer to the real
networks, baselines, permutation importance, and figures."""
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import ml

OUT = '../results/'
BLUE, ORANGE, AQUA, YELLOW, GRAY, INK = '#257de0', '#f47230', '#00b894', '#f2a600', '#9c9c9c', '#222222'
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'savefig.dpi': 300, 'font.family': 'DejaVu Sans'})
NICE_F = {'degree_r': 'degree (rank)', 'betweenness_r': 'betweenness (rank)', 'closeness_r': 'closeness (rank)',
          'pagerank_r': 'PageRank (rank)', 'eigenvector_r': 'eigenvector (rank)', 'composite_r': 'composite Φ (rank)',
          'dist_source_r': 'distance to supply (rank)', 'articulation': 'articulation point', 'is_source': 'is entry',
          'is_sink': 'is exit', 'dw_betweenness_r': 'demand-weighted betw. (rank)',
          'dw_betweenness': 'demand-weighted betw.', 'own_demand_share': 'own demand share',
          'islanding_share': 'islanding share (graph)', 'p_margin': 'pressure margin (intact)',
          'throughput_share': 'throughput share (intact)', 'vmax_incident': 'max incident velocity (intact)',
          'load_ratio': 'load ratio α/α*'}


def main():
    syn = ml.prepare(pd.read_csv(OUT + 'nodes_synth.csv'))
    real = ml.prepare(pd.concat([pd.read_csv(OUT + 'nodes_gl134.csv'), pd.read_csv(OUT + 'nodes_gl40.csv')]))
    syn_n, real_n = syn[syn.level == 'near_cap'].reset_index(drop=True), real[real.level == 'near_cap']
    tests = {'GasLib-134': real_n[real_n.family == 'GasLib-134'], 'GasLib-40': real_n[real_n.family == 'GasLib-40']}

    # (i) grouped CV within the synthetic ensemble
    cv = pd.concat([ml.grouped_cv(syn_n, fs) for fs in ['T', 'TD', 'TDH']], ignore_index=True)
    cv.to_csv(OUT + 'ml_grouped_cv.csv', index=False)
    # (ii) transfer: train on all synthetic, test on real
    tr_rows, preds = [], {}
    for fs in ['T', 'TD', 'TDH']:
        r, p = ml.transfer(syn_n, tests, fs)
        tr_rows.append(r); preds.update(p)
    tr = pd.concat(tr_rows, ignore_index=True); tr.to_csv(OUT + 'ml_transfer.csv', index=False)
    # baselines (no learning): single measures
    base = []
    for fam, te in list(tests.items()) + [('Synthetic', syn_n)]:
        for m in ['composite', 'betweenness', 'pagerank', 'degree', 'dw_betweenness', 'islanding_share']:
            pg = ml.per_group_metrics(te, m)
            base.append(dict(test=fam, measure=m, spearman=pg.spearman.mean(), top10=pg.top10.mean()))
    base = pd.DataFrame(base); base.to_csv(OUT + 'ml_baselines.csv', index=False)

    def summ(df, by):
        g = df.groupby(by)
        out = g.agg(**{f'{m}_mean': (m, 'mean') for m in ['r2', 'mae', 'spearman', 'top10']},
                    **{f'{m}_sd': (m, 'std') for m in ['r2', 'spearman', 'top10']})
        return out.round(3)
    s_cv = summ(cv, ['features', 'model']); s_tr = summ(tr, ['test', 'features', 'model'])
    s_cv.to_csv(OUT + 'table_ml_cv.csv'); s_tr.to_csv(OUT + 'table_ml_transfer.csv')
    print('GROUPED CV (synthetic, whole networks held out)\n', s_cv.to_string())
    print('\nTRANSFER (train synthetic -> test real)\n', s_tr.to_string())
    print('\nBASELINES\n', base.round(3).to_string())

    # permutation importance
    pi = ml.perm_importance(syn_n, 'TDH')
    pi.to_csv(OUT + 'ml_permutation_importance.csv', index=False)
    pis = pi.groupby('feature').importance.agg(['mean', 'std']).sort_values('mean')

    # figures --------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.0))
    for ax, fam in zip(axes, tests):
        te = tests[fam]
        p = preds[('GradBoost', 'TDH', fam)]
        ax.scatter(te['impact'], p, s=8, alpha=0.35, color=BLUE, lw=0)
        lim = max(te['impact'].max(), p.max()) * 1.05
        ax.plot([0, lim], [0, lim], color=GRAY, ls='--', lw=1)
        row = s_tr.loc[(fam, 'TDH', 'GradBoost')]
        ax.set_title(f'{fam} (never seen in training)', loc='left', fontsize=10)
        ax.text(0.03, 0.97, f"R² = {row.r2_mean:.2f}\nSpearman ρ = {row.spearman_mean:.2f}\n"
                f"top-10% precision = {row.top10_mean:.2f}", transform=ax.transAxes, va='top', fontsize=8)
        ax.set_xlabel('simulated failure impact'); ax.set_ylabel('predicted impact')
        ax.grid(color='#e6e6e6', lw=0.6)
    plt.tight_layout(); plt.savefig(OUT + 'fig_ml_transfer.png', bbox_inches='tight'); plt.close()

    fig, ax = plt.subplots(figsize=(6.5, 5))
    y = np.arange(len(pis))
    ax.barh(y, pis['mean'], xerr=pis['std'], color=BLUE, ecolor=INK, capsize=2, height=0.6)
    ax.set_yticks(y); ax.set_yticklabels([NICE_F.get(f, f) for f in pis.index], fontsize=8)
    ax.set_xlabel('permutation importance (drop in R², held-out networks; mean ± sd)')
    ax.axvline(0, color='#888', lw=0.6); ax.grid(axis='x', color='#e6e6e6', lw=0.6)
    plt.tight_layout(); plt.savefig(OUT + 'fig_ml_importance.png', bbox_inches='tight'); plt.close()


if __name__ == '__main__':
    main()
