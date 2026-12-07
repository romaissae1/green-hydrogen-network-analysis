"""Per-network analysis: node features, failure impacts, removal curves."""
import numpy as np
import networkx as nx
import criticality as cr

RANKERS = cr.CENT + ['dw_betweenness', 'composite']


def islanding_share(H, demand, v):
    """Graph-only proxy: share of other demand cut off from all entries when v fails."""
    m = H.model([v])
    dead = cr._unsupplied(m)
    tot = sum(q for n, q in demand.items() if n != v)
    return sum(q for n, q in demand.items() if n in dead) / tot if tot > 0 else 0.0


def node_table(H, demand, meta):
    """One row per node: centralities, graph/demand features, base hydraulic
    state of the intact network, and the simulated failure impact (target)."""
    m = H.model()
    base = H.solve(m, demand)
    c = cr.centralities(H, demand)
    imp = cr.node_impacts(H, demand)
    tot = sum(demand.values())
    D = cr.supply_graph(H)
    src = [n for n in H.nodes if H.nodes[n]['kind'] == 'source']
    dsrc = nx.multi_source_dijkstra_path_length(D, src, weight='L') if src else {}
    U = D.to_undirected()
    art = set(nx.articulation_points(U))
    thr = {n: 0.0 for n in H.nodes}
    vmax_inc = {n: 0.0 for n in H.nodes}
    if base is not None:
        for k, e in enumerate(m.pipes):
            for n in (e['u'], e['v']):
                thr[n] += abs(base['m_pipe'][k]) / 2
                vmax_inc[n] = max(vmax_inc[n], base['velocity'][k])
    rows = []
    for n, d in H.nodes.items():
        r = dict(meta)
        r.update(node=n, kind=d['kind'])
        for k in RANKERS:
            r[k] = c[k][n]
        r.update(
            dist_source_km=dsrc.get(n, np.nan),
            articulation=int(n in art),
            own_demand_share=demand.get(n, 0.0) / tot,
            islanding_share=islanding_share(H, demand, n),
            p_margin=(base['p'][n] - d['pmin']) / d['pmin'] if base else np.nan,
            throughput_share=thr[n] / tot,
            vmax_incident=vmax_inc[n] / 20.0,
            impact=imp[n]['impact'], cascade_steps=imp[n]['cascade_steps'],
            n_tripped=imp[n]['n_tripped'], n_shed=imp[n]['n_shed'])
        r['hydraulic_excess'] = r['impact'] - r['islanding_share']
        rows.append(r)
    return rows


def served_after(H, demand, removed):
    """Share of *total* demand still served (removed exits count as unserved)."""
    tot = sum(demand.values())
    r = cr.cascade(H, demand, removed=removed)
    other = sum(q for n, q in demand.items() if n not in removed)
    return r['served'] * other / tot


def removal_curves(H, demand, meta, k_max=10, n_random=15, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    c0 = cr.centralities(H, demand)
    nodes = list(H.nodes)
    def add(strategy, trial, seq):
        removed = []
        rows.append(dict(meta, strategy=strategy, trial=trial, k=0, served=1.0))
        for i, v in enumerate(seq[:k_max], 1):
            removed.append(v)
            rows.append(dict(meta, strategy=strategy, trial=trial, k=i, served=served_after(H, demand, removed)))
    for k in RANKERS:                                    # static rankings
        add(f'static_{k}', 0, sorted(nodes, key=lambda n: -c0[k][n]))
    for k in ['composite', 'dw_betweenness', 'betweenness']:   # adaptive (recomputed)
        removed, seq = [], []
        for _ in range(k_max):
            c = cr.centralities(H, demand, removed=removed)
            cand = [n for n in c[k] if n not in removed]
            if not cand:
                break
            v = max(cand, key=lambda n: c[k][n]); seq.append(v); removed.append(v)
        add(f'adaptive_{k}', 0, seq)
    non_src = [n for n in nodes if H.nodes[n]['kind'] != 'source']
    for t in range(n_random):
        add('random_all', t, list(rng.permutation(nodes)))
        add('random_nonsource', t, list(rng.permutation(non_src)))
    return rows
