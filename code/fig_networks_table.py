"""Table of network families and figure of example synthetic networks."""
import pickle, numpy as np, pandas as pd, networkx as nx
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import h2net
OUT = '../results/'
BLUE, ORANGE, GRAY, INK = '#257de0', '#f47230', '#9c9c9c', '#222222'
plt.rcParams.update({'font.size': 9, 'savefig.dpi': 300, 'font.family': 'DejaVu Sans'})

def stats(nodes, pipes, active):
    G = nx.Graph(); G.add_nodes_from(nodes)
    G.add_edges_from((e['u'], e['v']) for e in pipes); G.add_edges_from((a['u'], a['v']) for a in active)
    L = np.array([e['L'] for e in pipes]) / 1e3; D = np.array([e['D'] for e in pipes]) * 1e3
    kinds = [d['kind'] for d in nodes.values()]
    return dict(nodes=len(nodes), entries=kinds.count('source'), exits=kinds.count('sink'),
                pipes=len(pipes), active=len(active), loops=G.number_of_edges() - len(nodes) + nx.number_connected_components(G),
                total_km=L.sum(), mean_km=L.mean(), Dmin=D.min(), Dmax=D.max(),
                mean_degree=2 * G.number_of_edges() / len(nodes))

rows = {}
for nm, lab in [('gl134', 'GasLib-134'), ('gl40', 'GasLib-40')]:
    H = h2net.load(nm); rows[lab] = stats(H.nodes, H.pipes, H.active)
cap = pd.read_csv(OUT + 'gl134_capacity_by_day.csv')
nets = pickle.load(open(OUT + 'synth_networks.pkl', 'rb'))
S = pd.DataFrame([stats(v['nodes'], v['pipes'], []) for v in nets.values()])
meta = pd.read_csv(OUT + 'synth_meta.csv')
tab = pd.DataFrame(rows).T
syn = {k: f'{S[k].mean():.1f} ({S[k].min():.0f}–{S[k].max():.0f})' for k in S.columns}
tab = tab.astype(object); tab.loc['Synthetic (mean, range)'] = pd.Series(syn)
tab.to_csv(OUT + 'table_networks.csv')
print(tab.to_string())
print('synthetic alpha* median', meta.alpha_star.median(), 'GL134 alpha* median', cap.alpha_star.median())

fig, axes = plt.subplots(1, 3, figsize=(10, 3.6))
pick = [meta.sort_values('loops').net.iloc[i] for i in (0, len(meta) // 2, len(meta) - 1)]
for ax, name in zip(axes, pick):
    v = nets[name]; nd = v['nodes']
    for e in v['pipes']:
        a, b = nd[e['u']], nd[e['v']]
        ax.plot([a['x'], b['x']], [a['y'], b['y']], color='#7a8a99', lw=0.5 + 3 * (e['D'] - 0.25) / 0.8, solid_capstyle='round')
    for kind, mk, c, s in [('junction', 'o', GRAY, 6), ('sink', 'o', BLUE, 14), ('source', '^', ORANGE, 60)]:
        xs = [d['x'] for d in nd.values() if d['kind'] == kind]; ys = [d['y'] for d in nd.values() if d['kind'] == kind]
        ax.scatter(xs, ys, marker=mk, s=s, color=c, edgecolor='white', lw=0.6, zorder=3)
    m = meta.set_index('net').loc[name]
    ax.set_title(f'{name}: {int(m.n)} nodes, {int(m.loops)} loops', fontsize=9, loc='left')
    ax.set_aspect('equal'); ax.axis('off')
plt.tight_layout(); plt.savefig(OUT + 'fig_synthetic_examples.png', bbox_inches='tight'); plt.close()
