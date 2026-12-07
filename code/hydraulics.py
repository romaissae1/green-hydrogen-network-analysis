"""Steady-state, non-isothermal hydraulic model for hydrogen pipeline networks.

Physics
-------
* Pipe momentum (steady, horizontal, kinetic term neglected):
      p_u^2 - p_v^2 = K_e * m |m|,   K_e = 16 lambda Z R_s T_m L / (pi^2 D^5)
* Friction factor: Swamee-Jain explicit approximation of Colebrook-White
  (Re floored at 1e4 for near-stagnant pipes).
* Compressibility: virial equation truncated after the second coefficient,
      Z = 1 + B(T) p / (R T),  B(T) for H2 linearised around ambient.
* Thermal: 1-D steady energy balance along each pipe with heat exchange to the
  soil and the Joule-Thomson effect,
      dT/dx = -beta (T - T_soil) + mu_JT dp/dx,   beta = pi D U / (m c_p)
  integrated analytically assuming a linear pressure profile; nodal
  temperatures from mass-weighted mixing of inflows.
* Nodal mass conservation is enforced exactly (Newton-Raphson on squared
  pressures). Entry (supply) nodes are pressure-controlled; their injections
  are unknowns, so total supply equals total demand by construction.
* Active elements (compressors, pressure-regulating valves) add one control
  law each (outlet set-point, bypass or closed); their flow is an unknown.

Units: pressure bar, mass flow kg/s, temperature K, length m.
"""
import numpy as np
import networkx as nx

R_U = 8.314462618          # J/(mol K)
M_H2 = 2.01588e-3          # kg/mol
R_S = R_U / M_H2           # J/(kg K)
CP_H2 = 14_300.0           # J/(kg K), near ambient
GAMMA_H2 = 1.405
MU_JT_H2 = -0.03           # K/bar (inverse JT effect: H2 warms on expansion)
HHV_H2 = 141.8e6           # J/kg
LHV_H2 = 120.0e6           # J/kg
BAR = 1e5


def b_virial_h2(T):
    """Second virial coefficient of H2 [m3/mol], linearised for 250-350 K."""
    return (14.4 + 0.022 * (T - 300.0)) * 1e-6


def z_h2(p_bar, T):
    return 1.0 + b_virial_h2(T) * p_bar * BAR / (R_U * T)


def mu_h2(T):
    """Dynamic viscosity of H2 [Pa s], Sutherland law."""
    mu0, T0, C = 8.76e-6, 293.85, 72.0
    return mu0 * (T0 + C) / (T + C) * (T / T0) ** 1.5


def friction(Re, eps, D):
    # Transmission pipelines operate fully turbulent; near-zero-flow pipes are
    # evaluated at Re = 1e4 to keep the Jacobian well conditioned (their
    # pressure drop is negligible either way).
    Re = max(Re, 1e4)
    return 0.25 / np.log10(eps / (3.7 * D) + 5.74 / Re ** 0.9) ** 2


def density(p_bar, T):
    return p_bar * BAR / (z_h2(p_bar, T) * R_S * T)


class HydraulicModel:
    """Steady-state solver on a contracted network.

    nodes : dict id -> {pmin, pmax, x, y, kind}
    pipes : list of dict(u, v, L, D, eps, U, id)
    active: list of dict(u, v, kind in {'compressor','valve'}, id, pout_max)
    """

    def __init__(self, nodes, pipes, active, T_soil=283.15, T_in=288.15,
                 T_cool=303.15, eta_c=0.75, v_max=20.0):
        self.nodes, self.pipes, self.active = nodes, pipes, active
        self.T_soil, self.T_in, self.T_cool = T_soil, T_in, T_cool
        self.eta_c, self.v_max = eta_c, v_max

    # ------------------------------------------------------------------ #
    def solve(self, demand, sources, modes=None, tol=1e-6, max_outer=25,
              max_newton=80):
        """Steady-state solution.

        demand : dict node -> withdrawal (kg/s, >= 0) at sink nodes
        sources: dict node -> fixed supply pressure (bar); supply is unknown
        modes  : dict active-id -> ('set', p_out) | ('bypass',) | ('closed',)
        Equations: one mass balance per node + one control law per active
        element. Unknowns: squared pressures of non-source nodes, active
        through-flows, source injections.
        """
        nodes = list(self.nodes)
        idx = {n: i for i, n in enumerate(nodes)}
        N = len(nodes)
        pipes, active = self.pipes, self.active
        modes = modes or {a['id']: ('set', a['pout_max']) for a in active}
        free = [n for n in nodes if n not in sources]
        fidx = {n: i for i, n in enumerate(free)}
        src = list(sources)
        nP, nA, nS = len(free), len(active), len(src)
        nx_ = nP + nA + nS
        pu_i = np.array([idx[e['u']] for e in pipes], dtype=int)
        pv_i = np.array([idx[e['v']] for e in pipes], dtype=int)
        is_free = np.array([n in fidx for n in nodes])
        free_pos = np.array([fidx.get(n, 0) for n in nodes], dtype=int)
        pi_fixed = np.array([sources.get(n, 0.0) ** 2 for n in nodes])
        src_i = np.array([idx[n] for n in src], dtype=int)
        s = np.zeros(N)
        for n, q in demand.items():
            if n in idx:
                s[idx[n]] -= q
        pref = max(sources.values())
        pi = {n: (sources[n] ** 2 if n in sources else (0.9 * pref) ** 2) for n in nodes}
        x = np.zeros(nx_)
        for n in free:
            x[fidx[n]] = pi[n]
        tot = -s.sum()
        x[nP + nA:] = tot / max(nS, 1)
        x[nP:nP + nA] = tot / max(nS, 1)
        T_pipe = np.full(len(pipes), self.T_in)
        m_pipe = np.full(len(pipes), max(tot, 1.0) / max(len(pipes), 1))
        delta = 1e-4
        F = np.ones(N + nA)
        T_node = {n: self.T_in for n in nodes}
        for outer in range(max_outer):
            Kp = self._K(m_pipe, pi, T_pipe)
            Ksq = np.sqrt(Kp)
            def FJ(x):
                pv_ = np.where(is_free, np.maximum(x[free_pos], 1.0), pi_fixed)
                d = pv_[pu_i] - pv_[pv_i]
                ad = np.abs(d) + delta
                m = d / (Ksq * np.sqrt(ad))
                dm = (np.abs(d) / 2 + delta) / (Ksq * ad ** 1.5)
                F = np.zeros(N + nA)
                F[:N] = s
                np.add.at(F, pu_i, -m); np.add.at(F, pv_i, m)
                J = np.zeros((N + nA, nx_))
                fu, fv = free_pos[pu_i], free_pos[pv_i]
                mu_, mv_ = is_free[pu_i], is_free[pv_i]
                np.add.at(J, (pu_i[mu_], fu[mu_]), -dm[mu_]); np.add.at(J, (pv_i[mu_], fu[mu_]), dm[mu_])
                np.add.at(J, (pu_i[mv_], fv[mv_]), dm[mv_]); np.add.at(J, (pv_i[mv_], fv[mv_]), -dm[mv_])
                for j, a in enumerate(active):
                    ma = x[nP + j]
                    iu, iv = idx[a['u']], idx[a['v']]
                    F[iu] -= ma; F[iv] += ma
                    J[iu, nP + j] -= 1; J[iv, nP + j] += 1
                    r = N + j
                    mode = modes[a['id']]
                    if mode[0] == 'set':
                        F[r] = (pv_[iv] - mode[1] ** 2) / pref
                        if is_free[iv]: J[r, free_pos[iv]] = 1 / pref
                    elif mode[0] == 'bypass':
                        F[r] = (pv_[iv] - pv_[iu]) / pref
                        if is_free[iv]: J[r, free_pos[iv]] = 1 / pref
                        if is_free[iu]: J[r, free_pos[iu]] = -1 / pref
                    else:
                        F[r] = ma
                        J[r, nP + j] = 1
                F[src_i] += x[nP + nA:]
                J[src_i, nP + nA + np.arange(nS)] += 1
                for n in free:
                    pi[n] = pv_[idx[n]]
                return F, J, m

            F, J, m_pipe = FJ(x)
            for it in range(max_newton):
                res = np.max(np.abs(F))
                if getattr(self, 'debug', False):
                    print(outer, it, res)
                if res < tol:
                    break
                if not np.all(np.isfinite(F)) or not np.all(np.isfinite(J)):
                    return None
                try:
                    dx = np.linalg.lstsq(J, -F, rcond=None)[0]
                except np.linalg.LinAlgError:
                    return None
                nrm = np.linalg.norm(F)
                step = 1.0
                accepted = False
                for _ls in range(20):
                    xt = x + step * dx
                    xt[:nP] = np.maximum(xt[:nP], 1.0)
                    Ft, Jt, mpt = FJ(xt)
                    if np.linalg.norm(Ft) < (1 - 1e-4 * step) * nrm:
                        accepted = True
                        break
                    step *= 0.5
                if not accepted:
                    return None            # stagnation: no steady state found
                x, F, J, m_pipe = xt, Ft, Jt, mpt
            m_active = x[nP:nP + nA].copy()
            th = self._thermal(pi, m_pipe, m_active)
            if th is None:
                return None
            T_node, T_new = th
            dT = np.max(np.abs(T_new - T_pipe)) if len(pipes) else 0
            T_pipe = T_new
            if dT < 1e-3 and outer > 0:
                break
        if np.max(np.abs(F)) > 1e-4:
            return None
        p = {n: np.sqrt(max(pi[n], 0.0)) for n in nodes}
        supply = {n: x[nP + nA + j] for j, n in enumerate(src)}
        out = self._report(p, m_pipe, m_active, supply, T_node, T_pipe)
        out['mass_balance_residual'] = float(np.max(np.abs(F[:N])))
        out['modes'] = modes
        return out

    def _K(self, m_pipe, pi, T_pipe):
        if not len(self.pipes):
            return np.empty(0)
        if not hasattr(self, '_parr'):
            self._parr = dict(L=np.array([e['L'] for e in self.pipes]),
                              D=np.array([e['D'] for e in self.pipes]),
                              eps=np.array([e['eps'] for e in self.pipes]))
        L, D, eps = self._parr['L'], self._parr['D'], self._parr['eps']
        pu = np.sqrt(np.maximum([pi[e['u']] for e in self.pipes], 1e-6))
        pv = np.sqrt(np.maximum([pi[e['v']] for e in self.pipes], 1e-6))
        diff = pu ** 2 - pv ** 2
        safe = np.abs(pu - pv) > 1e-6
        pm = np.where(safe, (2 / 3) * (pu ** 3 - pv ** 3) / np.where(safe, diff, 1.0), pu)
        Tm = np.asarray(T_pipe)
        Re = np.maximum(4 * np.abs(m_pipe) / (np.pi * D * mu_h2(Tm)), 1e4)
        lam = 0.25 / np.log10(eps / (3.7 * D) + 5.74 / Re ** 0.9) ** 2
        return 16 * lam * z_h2(pm, Tm) * R_S * Tm * L / (np.pi ** 2 * D ** 5) / BAR ** 2

    # ------------------------------------------------------------------ #
    def _thermal(self, pi, m_pipe, m_active):
        """Propagate temperatures along the flow direction (flow graph is a DAG)."""
        D = nx.DiGraph()
        D.add_nodes_from(self.nodes)
        arcs = []
        eps_m = 1e-6   # stagnant arcs carry no heat and are skipped
        for k, e in enumerate(self.pipes):
            if abs(m_pipe[k]) < eps_m:
                continue
            u, v = (e['u'], e['v']) if m_pipe[k] >= 0 else (e['v'], e['u'])
            D.add_edge(u, v)
            arcs.append(('p', k, u, v))
        for j, a in enumerate(self.active):
            if abs(m_active[j]) < eps_m:
                continue
            u, v = (a['u'], a['v']) if m_active[j] >= 0 else (a['v'], a['u'])
            D.add_edge(u, v)
            arcs.append(('a', j, u, v))
        try:
            order = list(nx.topological_sort(D))
        except nx.NetworkXUnfeasible:
            return None
        out_arcs = {n: [] for n in self.nodes}
        for arc in arcs:
            out_arcs[arc[2]].append(arc)
        heat_in = {n: 0.0 for n in self.nodes}
        mass_in = {n: 0.0 for n in self.nodes}
        T_node, T_pipe = {}, np.full(len(self.pipes), self.T_soil)
        for n in order:
            if mass_in[n] > 1e-9:
                T_node[n] = heat_in[n] / mass_in[n]
            else:   # entries inject at T_in; stagnant gas equilibrates with the soil
                T_node[n] = self.T_in if self.nodes[n].get('kind') == 'source' else self.T_soil
            for kind, k, u, v in out_arcs[n]:
                if kind == 'p':
                    e = self.pipes[k]
                    m = abs(m_pipe[k])
                    pu, pv = np.sqrt(pi[u]), np.sqrt(pi[v])
                    if m < 1e-9:
                        T_out, Tm = self.T_soil, self.T_soil
                    else:
                        beta = np.pi * e['D'] * e['U'] / (m * CP_H2)
                        g = MU_JT_H2 * (pv - pu) / e['L']          # K/m (dp/dx<0)
                        Teq = self.T_soil + g / beta
                        bl = beta * e['L']
                        T_out = Teq + (T_node[n] - Teq) * np.exp(-bl)
                        Tm = Teq + (T_node[n] - Teq) * (1 - np.exp(-bl)) / max(bl, 1e-12)
                    T_pipe[k] = Tm
                else:
                    a = self.active[k]
                    pu, pv = np.sqrt(pi[u]), np.sqrt(pi[v])
                    m = abs(m_active[k])
                    if a['kind'] == 'compressor' and pv > pu:
                        r = pv / pu
                        T2 = T_node[n] * (1 + (r ** ((GAMMA_H2 - 1) / GAMMA_H2) - 1) / self.eta_c)
                        T_out = min(T2, self.T_cool)       # after-cooler
                    else:  # throttling valve: isenthalpic, JT effect
                        T_out = T_node[n] + MU_JT_H2 * (pv - pu)
                heat_in[v] += m * T_out
                mass_in[v] += m
        return T_node, T_pipe

    # ------------------------------------------------------------------ #
    def _report(self, p, m_pipe, m_active, supply, T_node, T_pipe):
        vel = np.empty(len(self.pipes))
        for k, e in enumerate(self.pipes):
            pm = min(p[e['u']], p[e['v']])
            Tm = T_pipe[k]
            vel[k] = abs(m_pipe[k]) / (density(max(pm, 1.0), Tm) * np.pi * e['D'] ** 2 / 4)
        power = 0.0
        for j, a in enumerate(self.active):
            pu, pv = p[a['u']], p[a['v']]
            if a['kind'] == 'compressor' and pv > pu and m_active[j] > 0:
                T1 = T_node[a['u']]
                r = pv / pu
                power += (m_active[j] * z_h2(pu, T1) * R_S * T1 * GAMMA_H2 / (GAMMA_H2 - 1)
                          * (r ** ((GAMMA_H2 - 1) / GAMMA_H2) - 1) / self.eta_c)
        viol_p = {n: (self.nodes[n]['pmin'] - p[n]) for n in p
                  if self.nodes[n]['pmin'] is not None and p[n] < self.nodes[n]['pmin'] - 1e-6}
        viol_P = {n: (p[n] - self.nodes[n]['pmax']) for n in p
                  if self.nodes[n]['pmax'] is not None and p[n] > self.nodes[n]['pmax'] + 1e-6}
        return dict(p=p, m_pipe=m_pipe, m_active=m_active, supply=supply,
                    T_node=T_node, T_pipe=T_pipe, velocity=vel,
                    compressor_power_W=power, pmin_violations=viol_p,
                    pmax_violations=viol_P,
                    v_violations=[self.pipes[k]['id'] for k in np.where(vel > self.v_max)[0]])
