"""Calibrated synthetic hydrogen transmission networks (ensemble generator).

Each realisation is built and checked for technical feasibility:
  * nodes placed in a plane; entries (supply) at the periphery;
  * topology: Euclidean minimum spanning tree (radial backbone, as in the
    Greek grid) plus a random share of short Delaunay edges forming loops
    (0-12 % of nodes, spanning radial GasLib-134 to meshed GasLib-40);
  * pipe length = Euclidean distance x detour factor U(1.1, 1.3); lengths
    scaled to a mean of U(12, 25) km (GasLib-134: 16.8 km, GasLib-40: 28.5 km);
  * entry capacity >= 60 % of total demand each and >= 110 % of the entry's
    supply at design load (GasLib-134 entries total 2.3x typical demand);
  * exit demands lognormal, fitted to the GasLib-134 nominations converted to
    H2 (mu = -1.50, sigma = 1.88, kg/s);
  * exit minimum pressures drawn from the GasLib-134 exit values, entries at
    55 or 66.4 bar (the two GasLib-134 pressure zones), junctions >= 25 bar;
  * diameters sized from standard nominal sizes for a per-pipe design velocity
    drawn log-uniformly in [1, 10] m/s (heterogeneous oversizing, calibrated
    on the GasLib-134 velocity distribution), then repaired until every pressure and velocity
    limit holds; networks that cannot be made feasible are rejected.
"""
import numpy as np
import networkx as nx
from scipy.spatial import Delaunay
from h2net import H2Network
from hydraulics import density

# minimum delivery pressures of the 39 GasLib-134 exit nodes (bar)
GL134_EXIT_PMIN = [25.0, 25.0, 25.5, 26.5, 26.5, 26.8, 26.8, 27.6, 30.0, 30.5, 30.5, 32.1, 33.2, 34.2, 35.0, 35.0, 35.0, 35.0, 35.0, 35.0, 35.0, 35.0, 35.0, 35.0, 35.0, 35.0, 35.0, 35.0, 35.0, 36.3, 36.5, 39.0, 39.0, 39.0, 40.0, 43.8, 45.4, 45.4, 45.4]
DN = [0.2540, 0.3048, 0.3556, 0.4064, 0.5080, 0.6096, 0.7620, 0.9144, 1.0668]


def generate(seed, n_range=(40, 110), max_repair=200):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(*n_range))
    k = int(rng.choice([2, 3, 4], p=[0.4, 0.4, 0.2]))
    pts = rng.uniform(0, 1, (n, 2))
    # MST backbone
    tri = Delaunay(pts)
    E = set()
    for s in tri.simplices:
        for i in range(3):
            a, b = sorted((s[i], s[(i + 1) % 3]))
            E.add((a, b))
    G = nx.Graph()
    for a, b in E:
        G.add_edge(a, b, d=float(np.linalg.norm(pts[a] - pts[b])))
    T = nx.minimum_spanning_tree(G, weight='d')
    loop_share = rng.uniform(0.0, 0.12)
    extra = sorted((e for e in G.edges if not T.has_edge(*e)), key=lambda e: G.edges[e]['d'])
    m = int(round(loop_share * n))
    mean_d = np.mean([T.edges[e]['d'] for e in T.edges])
    cand = [e for e in extra if G.edges[e]['d'] < 2.0 * mean_d]
    if m and cand:
        pick = rng.choice(len(cand), size=min(m, len(cand)), replace=False)
        for i in pick:
            T.add_edge(*cand[i], d=G.edges[cand[i]]['d'])
    scale = rng.uniform(12, 25) / mean_d                      # km per unit
    # roles: entries = most peripheral nodes; ~45 % of the rest are exits
    cen = pts.mean(axis=0)
    periph = np.argsort(-np.linalg.norm(pts - cen, axis=1))
    sources = set(int(i) for i in periph[: 3 * k][rng.choice(3 * k, k, replace=False)])
    rest = [i for i in range(n) if i not in sources]
    leaves = [i for i in rest if T.degree(i) == 1]
    others = [i for i in rest if T.degree(i) > 1]
    n_sink = int(round(0.45 * n))
    sinks = set(leaves[:n_sink])
    if len(sinks) < n_sink:
        sinks |= set(rng.choice(others, n_sink - len(sinks), replace=False).tolist())
    # calibration on GasLib-134 operating limits (observable, not the target):
    # exit minimum pressures drawn from the GasLib-134 exit values, entry
    # pressure 55 or 66.4 bar as in its two pressure zones
    p_entry = float(rng.choice([55.0, 66.4]))
    nodes = {}
    for i in range(n):
        kind = 'source' if i in sources else ('sink' if i in sinks else 'junction')
        nodes[f'n{i}'] = dict(kind=kind, x=float(pts[i, 0] * scale), y=float(pts[i, 1] * scale),
                              pmin=(float(rng.choice(GL134_EXIT_PMIN)) if kind == 'sink'
                                    else (25.0 if kind == 'junction' else 1.0)),
                              pmax=p_entry, members=[f'n{i}'])
    pipes = []
    for a, b in T.edges:
        L = T.edges[a, b]['d'] * scale * rng.uniform(1.1, 1.3) * 1e3
        pipes.append(dict(id=f'p{a}_{b}', u=f'n{a}', v=f'n{b}', L=L, D=DN[-2], eps=8e-6, U=2.0,
                          v_design=float(np.exp(rng.uniform(np.log(1.0), np.log(10.0))))))
    demand = {f'n{i}': float(np.exp(rng.normal(-1.50, 1.88))) for i in sinks}
    # cap extreme draws so that no single exit exceeds 40 % of total demand
    tot = sum(demand.values())
    demand = {n_: min(q, 0.4 * tot) for n_, q in demand.items()}
    tot = sum(demand.values())
    w = rng.dirichlet(np.full(k, 2.0))
    src_cap = {f'n{i}': float(tot * (0.6 + wi)) for i, wi in zip(sorted(sources), w)}
    H = H2Network.from_parts(f'synth_{seed}', nodes, pipes, [], src_cap)
    H.base_demand = demand
    H.meta = dict(seed=seed, n=n, k=k, loops=T.number_of_edges() - n + 1,
                  mean_L_km=float(np.mean([p['L'] for p in pipes]) / 1e3))
    return size_and_check(H, max_repair)


def _vel(res, H):
    return res['velocity']


def size_and_check(H, max_repair=200, v_design=12.0):
    d = H.base_demand
    m = H.model()
    for _ in range(4):                     # velocity-based sizing
        res = H.solve(m, d)
        if res is None:
            break
        for k, e in enumerate(H.pipes):
            mk = abs(res['m_pipe'][k])
            p = min(res['p'][e['u']], res['p'][e['v']])
            rho = density(max(p, 25.0), 285.0)
            vd = e.get('v_design', v_design)
            need = np.sqrt(4 * mk / (rho * np.pi * vd)) if mk > 0 else DN[0]
            e['D'] = next((x for x in DN if x >= need), DN[-1])
        m = H.model()
    for _ in range(max_repair):            # repair until all limits hold
        res = H.solve(m, d)
        if res is not None and H.feasible(res):
            H.meta['design_ok'] = True
            return H
        if res is not None and H.feasible(res, check_src=False):
            # only entry capacity binds: size entries like pipes (110 % of design supply)
            for n_, q in res['supply'].items():
                H.src_cap[n_] = max(H.src_cap[n_], 1.1 * q)
            continue
        if res is not None and res['v_violations']:
            k = int(np.argmax([res['velocity'][j] if H.pipes[j]['D'] < DN[-1] else -1
                               for j in range(len(H.pipes))]))
        elif res is None:
            # no steady state at full load: use the pressure field at reduced
            # load to locate the hydraulic bottleneck
            for f in (0.5, 0.25, 0.1, 0.03):
                res = H.solve(m, scaled(d, f))
                if res is not None:
                    break
            if res is None:
                return None
            grad = [(res['p'][e['u']] ** 2 - res['p'][e['v']] ** 2) ** 2 / e['L'] if e['D'] < DN[-1] else -1
                    for e in H.pipes]
            k = int(np.argmax(grad))
        else:
            grad = [(res['p'][e['u']] - res['p'][e['v']]) ** 2 / e['L'] if e['D'] < DN[-1] else -1
                    for e in H.pipes]
            k = int(np.argmax(grad))
        e = H.pipes[k]
        i = DN.index(e['D'])
        if i == len(DN) - 1:
            return None
        e['D'] = DN[i + 1]
        m = H.model()
    return None


def scaled(demand, a):
    return {n: a * q for n, q in demand.items()}


def max_load_dem(H, demand, removed=(), lo=0.0, hi=3.0, tol=0.01):
    m = H.model(removed)
    ok = lambda a: H.feasible(H.solve(m, scaled(demand, a)))
    if not ok(1e-3):
        return 0.0
    if ok(hi):
        return hi
    while hi - lo > tol:
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if ok(mid) else (lo, mid)
    return lo
