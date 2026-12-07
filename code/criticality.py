"""Failure impact with a hydraulically constrained cascade, and centralities.

Cascade after a failure (removal of nodes) - iterate until stable, every
protection acting simultaneously within a step:
  1. sub-networks without any supply node lose all their demand;
  2. re-solve the steady-state hydraulics of the remaining network;
  3. no steady state (pressure collapse): curtail all remaining demand of the
     affected supply area by 20 % (emergency load reduction);
  4. pipes above the protection velocity v_trip trip (flow redistributes in
     meshed networks);
  5. consumers below their minimum delivery pressure are disconnected
     (under-pressure protection); if only junction limits are violated, the
     consumer with the lowest pressure margin is disconnected;
  6. an entry delivering above its capacity triggers proportional curtailment
     of the demand in the supply area it feeds.
Failure impact I(v) = share of the demand of all *other* consumers unserved.
"""
import numpy as np
import networkx as nx

V_TRIP = 30.0   # m/s, protection threshold (design limit 20 m/s)


def _graph(model):
    G = nx.Graph()
    G.add_nodes_from(model.nodes)
    for e in model.pipes:
        G.add_edge(e['u'], e['v'])
    for a in model.active:
        G.add_edge(a['u'], a['v'])
    return G


def _unsupplied(model):
    """Nodes not reachable from any entry along feasible flow directions
    (pipes both ways, compressors and valves only in their own direction)."""
    D = nx.DiGraph()
    D.add_nodes_from(model.nodes)
    for e in model.pipes:
        D.add_edge(e['u'], e['v']); D.add_edge(e['v'], e['u'])
    for a in model.active:
        D.add_edge(a['u'], a['v'])
    reach = set()
    for s in (n for n in model.nodes if model.nodes[n]['kind'] == 'source'):
        reach |= nx.descendants(D, s) | {s}
    return set(model.nodes) - reach


def cascade(H, demand, removed=(), v_trip=V_TRIP, max_steps=60, record=False):
    removed = set(removed)
    base = {n: q for n, q in demand.items() if n not in removed and q > 0}
    total = sum(base.values())
    if total <= 0:
        return dict(served=1.0, steps=0, tripped=[], shed=[], history=[])
    cur = dict(base)                   # current (possibly curtailed) demand
    tripped, history = [], []
    steps = 0
    while steps < max_steps:
        model = H.model(removed, tripped)
        dead = _unsupplied(model)
        lost = [n for n in dead if cur.get(n, 0) > 0]
        for n in lost:
            cur[n] = 0.0
        if lost and record:
            history.append(('islanded', sorted(lost), sum(cur.values()) / total))
        if dead:
            model = H.model(removed | dead, tripped)
        G = _graph(model)
        d = {n: q for n, q in cur.items() if q > 0 and n in model.nodes}
        if not d:
            break
        res = H.solve(model, d)
        if res is None:
            for n in d:
                cur[n] *= 0.8
            steps += 1
            if record: history.append(('collapse_curtail_20pct', None, sum(cur.values()) / total))
            continue
        over = np.where(res['velocity'] > v_trip)[0]
        if len(over):
            ids = [model.pipes[k]['id'] for k in over]
            tripped += ids; steps += 1
            if record: history.append(('pipe_trip', ids, sum(cur.values()) / total))
            continue
        low = [n for n in d if res['p'][n] < model.nodes[n]['pmin'] - 1e-6]
        if not low and res['pmin_violations']:
            low = [min(d, key=lambda n: res['p'][n] - model.nodes[n]['pmin'])]
        if low:
            for n in low:
                cur[n] = 0.0
            steps += 1
            if record: history.append(('underpressure_disconnect', low, sum(cur.values()) / total))
            continue
        over_src = {n: l for n, l in res['source_loading'].items() if l > 1.0 + 1e-6}
        if over_src:
            for n, l in over_src.items():
                comp = nx.node_connected_component(G, n)
                for m in comp:
                    if cur.get(m, 0) > 0:
                        cur[m] *= 0.995 / l
            steps += 1
            if record: history.append(('supply_curtail', list(over_src), sum(cur.values()) / total))
            continue
        break
    served = sum(cur.values()) / total
    shed = [n for n in base if cur[n] < 1e-9]
    return dict(served=served, steps=steps, tripped=tripped, shed=shed, history=history)


def node_impacts(H, demand, nodes=None, **kw):
    nodes = nodes if nodes is not None else list(H.nodes)
    out = {}
    for v in nodes:
        r = cascade(H, demand, removed=[v], **kw)
        out[v] = dict(impact=1.0 - r['served'], cascade_steps=r['steps'],
                      n_tripped=len(r['tripped']), n_shed=len(r['shed']))
    return out


# ---------------------------------------------------------------------- #
def supply_graph(H, removed=()):
    """Directed graph: pipes both ways, compressors/valves one way."""
    rem = set(removed)
    D = nx.DiGraph()
    D.add_nodes_from(n for n in H.nodes if n not in rem)
    for e in H.pipes:
        if e['u'] in rem or e['v'] in rem:
            continue
        for u, v in ((e['u'], e['v']), (e['v'], e['u'])):
            D.add_edge(u, v, L=e['L'] / 1e3, cap=e['D'] ** 2, cond=e['D'] ** 2.5 / np.sqrt(e['L'] / 1e3))
    for a in H.active:
        if a['u'] in rem or a['v'] in rem:
            continue
        D.add_edge(a['u'], a['v'], L=0.1, cap=1.0, cond=10.0)
    return D


CENT = ['degree', 'betweenness', 'closeness', 'pagerank', 'eigenvector']


def centralities(H, demand=None, removed=()):
    """Five classical centralities, defined consistently for a directed supply
    network, plus demand-weighted betweenness and the composite index."""
    D = supply_graph(H, removed)
    U = D.to_undirected()
    nodes = list(D.nodes)
    src = [n for n in nodes if H.nodes[n]['kind'] == 'source']
    snk = [n for n in nodes if H.nodes[n]['kind'] == 'sink']
    c = {}
    c['degree'] = {n: U.degree(n) / max(len(nodes) - 1, 1) for n in nodes}
    c['betweenness'] = nx.betweenness_centrality_subset(D, src, snk, weight='L', normalized=True) \
        if src and snk else {n: 0.0 for n in nodes}
    dist = {s: nx.single_source_dijkstra_path_length(D, s, weight='L') for s in src}
    c['closeness'] = {n: np.mean([1.0 / dist[s][n] if n in dist[s] and dist[s][n] > 0 else (1.0 if n == s else 0.0)
                                  for s in src]) if src else 0.0 for n in nodes}
    try:
        c['pagerank'] = nx.pagerank(D, alpha=0.85, weight='cap')
    except nx.PowerIterationFailedConvergence:
        c['pagerank'] = {n: 1 / len(nodes) for n in nodes}
    try:
        ev = nx.eigenvector_centrality_numpy(U, weight='cond')
        c['eigenvector'] = {n: abs(v) for n, v in ev.items()}
    except Exception:
        c['eigenvector'] = {n: 0.0 for n in nodes}
    # demand-weighted source-to-sink betweenness: share of demand whose
    # shortest supply path passes through v (topology + nominations only)
    dwb = {n: 0.0 for n in nodes}
    if demand and src:
        tot = sum(q for n, q in demand.items() if n in D) or 1.0
        for t in snk:
            q = demand.get(t, 0.0)
            if q <= 0:
                continue
            best = min(((dist[s].get(t, np.inf), s) for s in src))
            if not np.isfinite(best[0]):
                continue
            path = nx.dijkstra_path(D, best[1], t, weight='L')
            for n in path[1:-1]:
                dwb[n] += q / tot
    c['dw_betweenness'] = dwb
    comp = {}
    for k in CENT:
        v = np.array([c[k][n] for n in nodes]); lo, hi = v.min(), v.max()
        for n, x in zip(nodes, v):
            comp.setdefault(n, []).append((x - lo) / (hi - lo) if hi > lo else 0.0)
    c['composite'] = {n: float(np.mean(comp[n])) for n in nodes}
    return c
