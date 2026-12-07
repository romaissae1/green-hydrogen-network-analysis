"""Stage-2 figures (criticality, resilience, cascades, ML)."""
import glob, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
import h2net, gaslib, criticality as cr, ml

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, GRAY, INK = (
    '#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#9c9c9c', '#222222')
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#888888', 'xtick.color': '#555555', 'ytick.color': '#555555',
                     'savefig.dpi': 300, 'font.family': 'DejaVu Sans'})
OUT = '../results/'
SEQ = LinearSegmentedColormap.from_list('blue', ['#cce3fd', '#84b9f3', '#338ced', '#1b64be', '#0e3d7e'])
DIV = LinearSegmentedColormap.from_list('div', ['#f47230', '#f6f6f6', '#257de0'])
NICE = {'degree': 'Degree', 'betweenness': 'Betweenness (S→T)', 'closeness': 'Closeness (from supply)',
        'pagerank': 'PageRank', 'eigenvector': 'Eigenvector', 'composite': r'Composite $\Phi$',
        'dw_betweenness': 'Demand-weighted betw.', 'islanding_share': 'Islanding share (graph)',
        'impact': 'Simulated impact'}
FAM_ORDER = ['GasLib-134', 'GasLib-40', 'Synthetic']


def load_nodes():
    fs = [OUT + f'nodes_{p}.csv' for p in ['gl134', 'gl40', 'synth'] if os.path.exists(OUT + f'nodes_{p}.csv')]
    return ml.prepare(pd.concat([pd.read_csv(f) for f in fs], ignore_index=True))


# ---------------------------------------------------------------- profiles
def fig_profiles():
    H = h2net.load('gl134')
    cap = pd.read_csv(OUT + 'gl134_capacity_by_day.csv')
    days = {'typical day': cap.iloc[(cap.ng_energy_MW - cap.ng_energy_MW.median()).abs().argmin()]['date'],
            'peak day': cap.loc[cap.ng_energy_MW.idxmax(), 'date']}
    import networkx as nx
    D = cr.supply_graph(H)              # pipes both ways, compressor one way
    src = 'node_1'                      # northern entry, upstream of the compressor
    dist = nx.single_source_dijkstra_path_length(D, src, weight='L')
    far = max((n for n in dist if H.nodes[n]['kind'] == 'sink'), key=lambda n: dist[n])
    path = nx.dijkstra_path(D, src, far, weight='L')
    x = np.cumsum([0] + [D.edges[a, b]['L'] for a, b in zip(path[:-1], path[1:])])
    cs = [i for i, (a, b) in enumerate(zip(path[:-1], path[1:])) if D.edges[a, b]['L'] == 0.1]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for (lab, date), c in zip(days.items(), [BLUE, ORANGE]):
        scn = gaslib.read_scn(f'../data/gl134/Nominations-134-v2-20211129/{date}.scn')
        r = H.solve(H.model(), H.demand(scn, 1.0))
        axes[0].plot(x, [r['p'][n] for n in path], color=c, lw=2, label=f'{lab} ({date})')
        axes[1].plot(x, [r['T_node'][n] - 273.15 for n in path], color=c, lw=2)
    pmin = [H.nodes[n]['pmin'] for n in path]
    for a in axes:
        for i in cs:
            a.axvline(x[i], color='#bbbbbb', lw=0.8)
    for i in cs:
        axes[0].annotate('compressor', (x[i], 60), xytext=(8, 0), textcoords='offset points', fontsize=7.5, color='#555')
    axes[0].step(x, pmin, where='post', color=GRAY, lw=1, ls='--', label='min. pressure limit')
    axes[0].set_xlabel('distance along supply path (km)'); axes[0].set_ylabel('pressure (bar)')
    axes[0].set_title('(a) Pressure, H$_2$ at energy parity', loc='left', fontsize=10)
    axes[1].axhline(10, color=GRAY, lw=1, ls='--'); axes[1].text(x[-1], 10.15, 'soil 10 °C', ha='right', fontsize=7.5, color='#555')
    axes[1].set_xlabel('distance along supply path (km)'); axes[1].set_ylabel('gas temperature (°C)')
    axes[1].set_title('(b) Temperature (soil exchange + Joule–Thomson)', loc='left', fontsize=10)
    axes[0].legend(frameon=False, fontsize=8)
    for a in axes: a.grid(color='#e6e6e6', lw=0.6)
    plt.tight_layout(); plt.savefig(OUT + 'fig_profiles.png', bbox_inches='tight'); plt.close()


# ---------------------------------------------------------------- maps
def fig_impact_map(df):
    H = h2net.load('gl134')
    g = df[(df.family == 'GasLib-134') & (df.level == 'near_cap')].groupby('node')
    imp, comp = g['impact'].mean(), g['composite'].mean()
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.4))
    for ax, val, title, cmap in [(axes[0], imp, '(a) Simulated failure impact (mean over days)', SEQ),
                                 (axes[1], comp, r'(b) Composite centrality $\Phi$ (mean over days)', SEQ)]:
        for e in H.pipes:
            a, b = H.nodes[e['u']], H.nodes[e['v']]
            ax.plot([a['x'], b['x']], [a['y'], b['y']], color='#c5ccd3', lw=0.6 + 2.4 * (e['D'] - 0.25) / 0.75, zorder=1)
        xs = [H.nodes[n]['x'] for n in val.index]; ys = [H.nodes[n]['y'] for n in val.index]
        v = val.values / (val.max() or 1)
        sc = ax.scatter(xs, ys, c=v, cmap=cmap, s=18 + 120 * v, vmin=0, vmax=1, edgecolor='white', lw=0.7, zorder=3)
        top = val.nlargest(5).index
        for n in top:
            ax.annotate(n.replace('node_', ''), (H.nodes[n]['x'], H.nodes[n]['y']), fontsize=7, color=INK,
                        xytext=(4, 4), textcoords='offset points')
        ax.set_title(title, loc='left', fontsize=10); ax.set_aspect('equal'); ax.axis('off')
    cb = fig.colorbar(sc, ax=axes, shrink=0.6, pad=0.02); cb.set_label('normalised (max = 1)')
    plt.savefig(OUT + 'fig_impact_map.png', bbox_inches='tight'); plt.close()


# ---------------------------------------------------------------- correlation heatmap
def fig_corr(df):
    meas = ['degree', 'betweenness', 'closeness', 'pagerank', 'eigenvector', 'composite', 'dw_betweenness',
            'islanding_share', 'impact']
    fams = [f for f in FAM_ORDER if f in df.family.unique()]
    fig, axes = plt.subplots(1, len(fams), figsize=(4.1 * len(fams), 4.0))
    axes = np.atleast_1d(axes)
    for ax, fam in zip(axes, fams):
        sub = df[(df.family == fam) & (df.level == 'near_cap')]
        mats = []
        for _, g in sub.groupby('group'):
            if g['impact'].std() == 0:
                continue
            mats.append(g[meas].rank().corr().values)
        M = np.nanmean(mats, axis=0)
        im = ax.imshow(M, cmap=DIV, vmin=-1, vmax=1)
        ax.set_xticks(range(len(meas))); ax.set_yticks(range(len(meas)))
        ax.set_xticklabels([NICE[m] for m in meas], rotation=60, ha='right', fontsize=7)
        ax.set_yticklabels([NICE[m] for m in meas] if fam == fams[0] else [], fontsize=7)
        for i in range(len(meas)):
            for j in range(len(meas)):
                ax.text(j, i, f'{M[i, j]:.2f}', ha='center', va='center', fontsize=5.5,
                        color='white' if abs(M[i, j]) > 0.6 else INK)
        ax.set_title(f'{fam} (near capacity)', fontsize=9.5, loc='left')
        ax.spines[:].set_visible(False)
    fig.colorbar(im, ax=axes, shrink=0.7, pad=0.02, label='mean Spearman ρ across scenarios')
    plt.savefig(OUT + 'fig_correlations.png', bbox_inches='tight'); plt.close()


# ---------------------------------------------------------------- ranking performance
def ranking_table(df):
    meas = ['degree', 'betweenness', 'closeness', 'pagerank', 'eigenvector', 'composite', 'dw_betweenness', 'islanding_share']
    rows = []
    for (fam, lvl), g in df.groupby(['family', 'level']):
        for m in meas:
            pg = ml.per_group_metrics(g, m)
            mu, lo, hi = ml.ci(pg['spearman']); t, tlo, thi = ml.ci(pg['top10'])
            rows.append(dict(family=fam, level=lvl, measure=m, rho=mu, rho_lo=lo, rho_hi=hi,
                             top10=t, top10_lo=tlo, top10_hi=thi, n=len(pg)))
    r = pd.DataFrame(rows); r.to_csv(OUT + 'table_ranking_performance.csv', index=False)
    return r


def fig_ranking(r):
    meas = ['degree', 'betweenness', 'closeness', 'pagerank', 'eigenvector', 'composite', 'dw_betweenness', 'islanding_share']
    fams = [f for f in FAM_ORDER if f in r.family.unique()]
    fig, axes = plt.subplots(1, len(fams), figsize=(4.0 * len(fams), 3.8), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, fam in zip(axes, fams):
        for k, (lvl, c, off) in enumerate([('moderate', '#84b9f3', -0.18), ('near_cap', BLUE, 0.18)]):
            s = r[(r.family == fam) & (r.level == lvl)].set_index('measure').loc[meas]
            y = np.arange(len(meas)) + off
            ax.barh(y, s['rho'], height=0.34, color=c, label='moderate load' if lvl == 'moderate' else 'near capacity')
            ax.errorbar(s['rho'], y, xerr=[s['rho'] - s['rho_lo'], s['rho_hi'] - s['rho']], fmt='none',
                        ecolor=INK, elinewidth=0.8, capsize=1.5)
        ax.set_yticks(range(len(meas))); ax.set_yticklabels([NICE[m] for m in meas], fontsize=8)
        ax.invert_yaxis(); ax.axvline(0, color='#888', lw=0.6)
        ax.set_xlim(-0.2, 1.05); ax.set_xlabel('Spearman ρ with simulated impact (95% CI)')
        ax.set_title(fam, loc='left', fontsize=10); ax.grid(axis='x', color='#e6e6e6', lw=0.6)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=2, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 1.04))
    plt.tight_layout(rect=(0, 0, 1, 0.95)); plt.savefig(OUT + 'fig_ranking.png', bbox_inches='tight'); plt.close()


# ---------------------------------------------------------------- top-10 stability
def fig_stability(df):
    rows = []
    for fam in [f for f in FAM_ORDER if f in df.family.unique()]:
        for lvl in ['moderate', 'near_cap']:
            sub = df[(df.family == fam) & (df.level == lvl)]
            if fam == 'Synthetic':
                continue
            for m in ['impact', 'composite', 'dw_betweenness', 'degree']:
                tops = [set(g.nlargest(10, m)['node']) for _, g in sub.groupby('group')]
                js = [len(a & b) / len(a | b) for i, a in enumerate(tops) for b in tops[i + 1:]]
                mu, lo, hi = np.median(js), np.percentile(js, 25), np.percentile(js, 75)
                rows.append(dict(family=fam, level=lvl, measure=m, jaccard=mu, lo=lo, hi=hi))
    s = pd.DataFrame(rows); s.to_csv(OUT + 'table_top10_stability.csv', index=False)
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    labs, cols = ['impact', 'composite', 'dw_betweenness', 'degree'], [INK, BLUE, AQUA, YELLOW]
    groups = [(f, l) for f in ['GasLib-134', 'GasLib-40'] for l in ['moderate', 'near_cap']]
    for i, (f, l) in enumerate(groups):
        for j, (m, c) in enumerate(zip(labs, cols)):
            row = s[(s.family == f) & (s.level == l) & (s.measure == m)]
            if row.empty:
                continue
            x = i + (j - 1.5) * 0.19
            ax.bar(x, row.jaccard, width=0.17, color=c, label=NICE[m] if i == 0 else None)
            ax.errorbar(x, row.jaccard, yerr=[row.jaccard - row.lo, row.hi - row.jaccard], fmt='none', ecolor='#555', lw=0.8)
    ax.set_xticks(range(len(groups))); ax.set_xticklabels([f'{f}\n{l.replace("_", " ")}' for f, l in groups], fontsize=8)
    ax.set_ylabel('Jaccard similarity of top-10 sets\nbetween scenario pairs (median, IQR)'); ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=8, ncol=4, loc='upper center', bbox_to_anchor=(0.5, 1.15))
    ax.grid(axis='y', color='#e6e6e6', lw=0.6)
    plt.tight_layout(); plt.savefig(OUT + 'fig_stability.png', bbox_inches='tight'); plt.close()
    return s


# ---------------------------------------------------------------- removal curves
def fig_curves():
    fs = [OUT + f'curves_{p}.csv' for p in ['gl134', 'gl40', 'synth'] if os.path.exists(OUT + f'curves_{p}.csv')]
    c = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    c['unit'] = c['net'] + '|' + c['scenario']
    strat = [('static_composite', BLUE, '-', r'Targeted: composite $\Phi$ (static)'),
             ('adaptive_composite', BLUE, '--', r'Targeted: composite $\Phi$ (recalculated)'),
             ('static_betweenness', AQUA, '-', 'Targeted: betweenness'),
             ('static_dw_betweenness', ORANGE, '-', 'Targeted: demand-weighted betw.'),
             ('static_degree', YELLOW, '-', 'Targeted: degree'),
             ('random_all', GRAY, '-', 'Random: all nodes'),
             ('random_nonsource', GRAY, ':', 'Random: non-supply nodes')]
    fams = [f for f in FAM_ORDER if f in c.family.unique()]
    fig, axes = plt.subplots(1, len(fams), figsize=(4.0 * len(fams), 3.7), sharey=True)
    axes = np.atleast_1d(axes)
    summ = []
    for ax, fam in zip(axes, fams):
        sub = c[c.family == fam]
        for s, col, ls, lab in strat:
            d = sub[sub.strategy == s].groupby(['unit', 'k'])['served'].mean().reset_index()
            g = d.groupby('k')['served']
            m, sd, n = g.mean(), g.std(), g.count()
            h = 1.96 * sd / np.sqrt(n)
            ax.plot(m.index, m.values, color=col, ls=ls, lw=1.8, label=lab)
            ax.fill_between(m.index, (m - h).values, (m + h).values, color=col, alpha=0.12, lw=0)
            summ.append(dict(family=fam, strategy=s, served_k5=m.get(5, np.nan), served_k10=m.get(10, np.nan),
                             ci_k10=h.get(10, np.nan), n_units=int(n.max())))
        ax.set_title(fam, loc='left', fontsize=10); ax.set_xlabel('number of failed nodes')
        ax.grid(color='#e6e6e6', lw=0.6); ax.set_ylim(0, 1.02)
    axes[0].set_ylabel('share of total demand served')
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=4, frameon=False, fontsize=7.5)
    plt.tight_layout(rect=(0, 0.1, 1, 1)); plt.savefig(OUT + 'fig_removal_curves.png', bbox_inches='tight'); plt.close()
    pd.DataFrame(summ).to_csv(OUT + 'table_removal_summary.csv', index=False)


# ---------------------------------------------------------------- cascade example
def fig_cascade_example():
    """Pick the GasLib-40 node failure with the longest cascade and plot each step."""
    H = h2net.load('gl40')
    import synth
    base = H.demand(gaslib.read_scn('../data/gl40/GasLib-40-v1-20211130.scn'), 1.0)
    a = synth.max_load_dem(H, base, hi=1.0, tol=0.005)
    d = synth.scaled(base, 0.9 * a)
    best = None
    for i in range(30):                  # demand scenarios as in run_stage2.job_gl40
        rng = np.random.default_rng(4000 + i)
        pert = {k: q * float(np.exp(rng.normal(0, 0.3))) for k, q in base.items()}
        sc = sum(base.values()) / sum(pert.values()); pert = {k: q * sc for k, q in pert.items()}
        a_i = synth.max_load_dem(H, pert, hi=1.0, tol=0.005)
        d_i = synth.scaled(pert, 0.9 * a_i)
        for v in H.nodes:
            r = cr.cascade(H, d_i, removed=[v], record=True)
            kinds = {h[0] for h in r['history']}
            score = (len(kinds), sum(h[0] == 'pipe_trip' for h in r['history']), r['steps'])
            if best is None or score > best[0]:
                best = (score, v, r, i)
    _, v, r, scen = best
    steps = r['history']
    n = min(len(steps), 3) + 1
    fig, axes = plt.subplots(1, n, figsize=(3.4 * n, 3.8))
    removed, tripped, shed = {v}, set(), set()
    LAB = {'pipe_trip': 'pipe(s) trip above 30 m/s', 'underpressure_disconnect': 'under-pressure disconnection',
           'islanded': 'consumers islanded', 'collapse_curtail_20pct': 'no steady state: demand cut 20%',
           'supply_curtail': 'entry over capacity: curtailment'}
    snaps = [(f'Step 0: failure of {v}', set(removed), set(), set())]
    for i, h in enumerate(steps[:n - 1], 1):
        if h[0] == 'pipe_trip': tripped |= set(h[1])
        elif h[0] in ('underpressure_disconnect', 'islanded'): shed |= set(h[1])
        snaps.append((f'Step {i}: {LAB[h[0]]}\n(served {100 * h[2]:.0f}% of other demand)', set(removed), set(tripped), set(shed)))
    for ax, (title, rem, tr, sh) in zip(np.atleast_1d(axes), snaps):
        for e in H.pipes:
            a_, b_ = H.nodes[e['u']], H.nodes[e['v']]
            ax.plot([a_['x'], b_['x']], [a_['y'], b_['y']], color=ORANGE if e['id'] in tr else '#c5ccd3',
                    lw=2.4 if e['id'] in tr else 1.2, zorder=1)
        for n_, dd in H.nodes.items():
            col = INK if n_ in rem else (MAGENTA if n_ in sh else (ORANGE if dd['kind'] == 'source' else BLUE))
            ax.scatter(dd['x'], dd['y'], s=40 if n_ in rem or n_ in sh else 16, color=col,
                       marker='X' if n_ in rem else 'o', zorder=3, edgecolor='white', lw=0.5)
        ax.set_title(title, fontsize=9, loc='left'); ax.set_aspect('equal'); ax.axis('off')
    hl = [Line2D([], [], marker='X', ls='', color=INK, ms=7, label='failed node'),
          Line2D([], [], color=ORANGE, lw=2.4, label='tripped pipe'),
          Line2D([], [], marker='o', ls='', color=MAGENTA, ms=6, label='disconnected consumer')]
    fig.legend(handles=hl, loc='lower center', ncol=3, frameon=False, fontsize=8)
    fig.suptitle(f'GasLib-40, demand scenario {scen}, 90% of capacity: final unserved demand '
                 f'{100 * (1 - r["served"]):.0f}% after {len(steps)} cascade stages', fontsize=9.5, x=0.02, ha='left')
    plt.tight_layout(rect=(0, 0.07, 1, 0.95)); plt.savefig(OUT + 'fig_cascade_example.png', bbox_inches='tight'); plt.close()
    return v, r


if __name__ == '__main__':
    import sys
    df = load_nodes()
    which = sys.argv[1:] or ['profiles', 'map', 'corr', 'ranking', 'stability', 'curves', 'cascade']
    if 'profiles' in which: fig_profiles()
    if 'map' in which: fig_impact_map(df)
    if 'corr' in which: fig_corr(df)
    if 'ranking' in which: fig_ranking(ranking_table(df))
    if 'stability' in which: print(fig_stability(df).round(2).to_string())
    if 'curves' in which: fig_curves()
    if 'cascade' in which: print(fig_cascade_example()[1]['history'])
