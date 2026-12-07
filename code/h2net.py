"""Build hydrogen network models from GasLib instances.

Natural-gas nominations are converted to hydrogen at equal energy (HHV basis):
    m_H2 [kg/s] = alpha * q_NG [Nm3/s] * HHV_NG [J/Nm3] / HHV_H2 [J/kg]
alpha is the hydrogen load level (share of the historical energy demand).
"""
import numpy as np
import networkx as nx
import gaslib
from hydraulics import HydraulicModel, HHV_H2


class H2Network:
    def __init__(self, net, **model_kw):
        self.net = net
        self.name = net.name
        # contract short pipes (zero-resistance connections) into super-nodes
        U = nx.Graph()
        U.add_nodes_from(net.nodes)
        U.add_edges_from((a['u'], a['v']) for a in net.arcs if a['kind'] == 'shortPipe')
        self.rep = {}
        nodes = {}
        for comp in nx.connected_components(U):
            comp = sorted(comp, key=lambda n: (net.nodes[n]['kind'] != 'innode', n))
            r = comp[0]
            for n in comp:
                self.rep[n] = r
            pmins = [net.nodes[n]['pmin'] for n in comp if net.nodes[n]['pmin'] is not None]
            pmaxs = [net.nodes[n]['pmax'] for n in comp if net.nodes[n]['pmax'] is not None]
            kinds = {net.nodes[n]['kind'] for n in comp}
            kind = 'source' if 'source' in kinds else ('sink' if 'sink' in kinds else 'junction')
            nodes[r] = dict(pmin=max(pmins), pmax=min(pmaxs), kind=kind,
                            x=np.mean([net.nodes[n]['x'] for n in comp]),
                            y=np.mean([net.nodes[n]['y'] for n in comp]),
                            members=comp)
        pipes, active = [], []
        for a in net.arcs:
            u, v = self.rep[a['u']], self.rep[a['v']]
            if a['kind'] == 'pipe':
                pipes.append(dict(id=a['id'], u=u, v=v, L=a['L'], D=a['D'],
                                  eps=a['eps'], U=a['U']))
            elif a['kind'] == 'compressorStation':
                active.append(dict(id=a['id'], u=u, v=v, kind='compressor',
                                   pout_max=min(a['pout_max'], nodes[v]['pmax'])))
            elif a['kind'] == 'controlValve':
                active.append(dict(id=a['id'], u=u, v=v, kind='valve',
                                   pout_max=nodes[v]['pmax'], dp_min=a['dp_min']))
        self.nodes, self.pipes, self.active = nodes, pipes, active
        self.model_kw = model_kw
        self.hhv_ng = net.gas['cal'] * 1e6          # J/Nm3
        self.src_cap = {}
        for r, d in nodes.items():
            if d['kind'] == 'source':
                fm = sum((net.nodes[m]['flowmax'] or 0.0) for m in d['members']
                         if net.nodes[m]['kind'] == 'source')
                self.src_cap[r] = fm * 1000 / 3600 * self.hhv_ng / HHV_H2

    @classmethod
    def from_parts(cls, name, nodes, pipes, active, src_cap, **model_kw):
        obj = cls.__new__(cls)
        obj.net = None; obj.name = name
        obj.nodes, obj.pipes, obj.active = nodes, pipes, active
        obj.src_cap, obj.model_kw, obj.rep = src_cap, model_kw, {n: n for n in nodes}
        obj.hhv_ng = None
        return obj

    # ------------------------------------------------------------------ #
    def graph(self, directed=False):
        G = nx.DiGraph() if directed else nx.Graph()
        for n, d in self.nodes.items():
            G.add_node(n, **{k: v for k, v in d.items() if k != 'members'})
        for e in self.pipes:
            G.add_edge(e['u'], e['v'], id=e['id'], L=e['L'], D=e['D'], kind='pipe')
            if directed:
                G.add_edge(e['v'], e['u'], id=e['id'], L=e['L'], D=e['D'], kind='pipe')
        for a in self.active:
            G.add_edge(a['u'], a['v'], id=a['id'], L=1.0, D=1.0, kind=a['kind'])
        return G

    def h2_injections(self, scn, alpha=1.0):
        """Map NG nominations (1000 Nm3/h) to super-node H2 mass flows (kg/s)."""
        inj = {}
        for n, q in scn.items():
            r = self.rep.get(n)
            if r is None:
                continue
            m = alpha * q * 1000 / 3600 * self.hhv_ng / HHV_H2
            inj[r] = inj.get(r, 0.0) + m
        return inj

    def model(self, removed=(), removed_pipes=()):
        rem = set(removed)
        rp = set(removed_pipes)
        nodes = {n: d for n, d in self.nodes.items() if n not in rem}
        pipes = [e for e in self.pipes if e['u'] not in rem and e['v'] not in rem
                 and e['id'] not in rp]
        active = [a for a in self.active if a['u'] not in rem and a['v'] not in rem]
        return HydraulicModel(nodes, pipes, active, **self.model_kw)

    # ------------------------------------------------------------------ #
    def source_capacity(self, n):
        """H2 supply capacity (kg/s); for GasLib at energy parity with the NG entry limit."""
        return self.src_cap.get(n, 0.0)

    def solve(self, model, demand):
        """Solve with operating logic: non-return entries, compressor bypass /
        shutdown, valve throttling limited by dp_min. Returns result or None."""
        PG = nx.Graph()
        PG.add_nodes_from(model.nodes)
        PG.add_edges_from((e['u'], e['v']) for e in model.pipes)
        zone_pmax = {}
        for comp in nx.connected_components(PG):
            pm = min(model.nodes[n]['pmax'] for n in comp)
            for n in comp:
                zone_pmax[n] = pm
        sources = {n: zone_pmax[n] for n in model.nodes
                   if model.nodes[n]['kind'] == 'source'}
        if not sources:
            return None
        modes = {}
        for a in model.active:
            if a['kind'] == 'compressor' and a['u'] in PG and a['v'] in PG and nx.has_path(PG, a['u'], a['v']):
                modes[a['id']] = ('closed',)   # loop compressor: closed in base operation
            else:
                modes[a['id']] = ('set', min(a['pout_max'], zone_pmax[a['v']]))
        demand = {n: q for n, q in demand.items() if n in model.nodes}
        res = None
        for _ in range(8):
            res = model.solve(demand, sources, modes)
            if res is None:
                return None
            changed = False
            for j, a in enumerate(model.active):
                pu, pv = res['p'][a['u']], res['p'][a['v']]
                m = res['m_active'][j]
                md = modes[a['id']]
                if md[0] == 'closed':
                    continue
                if a['kind'] == 'compressor':
                    if md[0] == 'set' and pu >= md[1]:
                        modes[a['id']] = ('bypass',); changed = True
                    elif md[0] == 'set' and m < -1e-3:
                        modes[a['id']] = ('closed',); changed = True
                    elif md[0] == 'bypass' and m < -1e-3:
                        modes[a['id']] = ('closed',); changed = True
                else:
                    dpm = a.get('dp_min', 1.0)
                    if md[0] == 'set' and m < -1e-3:
                        modes[a['id']] = ('closed',); changed = True
                    elif md[0] == 'set' and pu - dpm < md[1] - 1e-4:
                        modes[a['id']] = ('set', max(pu - dpm, 1.0)); changed = True
            # non-return entries: an entry absorbing gas is closed (supply 0)
            back = [n for n, q in res['supply'].items() if q < -1e-3]
            if back and len(back) < len(sources):
                for n in back:
                    sources.pop(n)
                changed = True
            if not changed:
                break
        res['sources'] = sources
        res['source_loading'] = {n: q / max(self.source_capacity(n), 1e-9)
                                 for n, q in res['supply'].items()}
        return res

    def feasible(self, res, check_v=True, check_src=True):
        if res is None:
            return False
        ok = not res['pmin_violations'] and not res['pmax_violations']
        if check_v:
            ok = ok and not res['v_violations']
        if check_src:
            ok = ok and all(l <= 1.0 + 1e-6 for l in res['source_loading'].values())
        return ok

    def demand(self, scn, alpha=1.0):
        return {n: -q for n, q in self.h2_injections(scn, alpha).items() if q < 0}


PATHS = {'gl134': '../data/gl134/GasLib-134-v2-20211129.net',
         'gl40': '../data/gl40/GasLib-40-v1-20211130.net'}


def load(name, **kw):
    net = gaslib.read_net(PATHS[name])
    if name == 'gl40':
        # GasLib-40 ships 0-80 barg bounds only; impose an operating band
        # consistent with its compressor envelope (suction >= 31, discharge
        # <= 71 bar): exits 30-71 bar, entries delivered at 50 bar.
        for n, d in net.nodes.items():
            d['pmax'] = 50.0 if d['kind'] == 'source' else 71.0
            d['pmin'] = 30.0 if d['kind'] == 'sink' else 1.01325
            if d['kind'] == 'source':
                d['flowmax'] = 725.0 * 1.5
        net.gas['T'] = 288.15
    return H2Network(net, **kw)


def max_load(H, scn, removed=(), lo=0.0, hi=2.0, tol=0.005, **fk):
    """Largest hydrogen load level alpha (share of energy-equivalent demand)
    that the network can deliver within all operating limits (bisection)."""
    m = H.model(removed)
    def ok(a):
        return H.feasible(H.solve(m, H.demand(scn, a)), **fk)
    if not ok(max(lo, 1e-3)):
        return 0.0
    if ok(hi):
        return hi
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if ok(mid) else (lo, mid)
    return lo
