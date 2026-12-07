"""Independent verification of the hydraulic solver.

1. Single pipe: network solver vs. direct numerical integration (RK45) of the
   coupled 1-D steady momentum and energy ODEs with real-gas density:
       dp/dx = -lambda rho v|v| / (2D),   v = m / (rho A)
       dT/dx = -pi D U (T - T_soil)/(m c_p) + mu_JT dp/dx
2. Nodal mass balance recomputed from returned arc flows on real scenarios.
"""
import glob
import numpy as np
from scipy.integrate import solve_ivp
import hydraulics as hy
import h2net, gaslib


def ode_pipe(p_in, T_in, m, L, D, eps, U, T_soil):
    A = np.pi * D ** 2 / 4
    def rhs(x, y):
        p, T = y                                  # Pa, K
        rho = p / (hy.z_h2(p / hy.BAR, T) * hy.R_S * T)
        v = m / (rho * A)
        Re = 4 * m / (np.pi * D * hy.mu_h2(T))
        lam = hy.friction(Re, eps, D)
        dp = -lam * rho * v * abs(v) / (2 * D)
        dT = -np.pi * D * U * (T - T_soil) / (m * hy.CP_H2) + hy.MU_JT_H2 * dp / hy.BAR
        return [dp, dT]
    s = solve_ivp(rhs, [0, L], [p_in * hy.BAR, T_in], rtol=1e-10, atol=1e-6)
    return s.y[0, -1] / hy.BAR, s.y[1, -1]


def single_pipe_cases():
    rows = []
    for (L, D, m, p_in) in [(50e3, 0.6096, 20.0, 66.4), (73e3, 0.9144, 60.0, 66.4),
                            (20e3, 0.254, 2.0, 55.0), (40e3, 0.508, 12.0, 60.0)]:
        nodes = {'a': dict(pmin=1, pmax=100, kind='source'),
                 'b': dict(pmin=1, pmax=100, kind='sink')}
        pipes = [dict(id='p', u='a', v='b', L=L, D=D, eps=8e-6, U=2.0)]
        mdl = hy.HydraulicModel(nodes, pipes, [], T_in=288.15, T_soil=283.15)
        r = mdl.solve({'b': m}, {'a': p_in})
        p_ode, T_ode = ode_pipe(p_in, 288.15, m, L, D, 8e-6, 2.0, 283.15)
        rows.append(dict(L_km=L / 1e3, D_m=D, m_kgs=m, dp_solver=p_in - r['p']['b'],
                         dp_ode=p_in - p_ode,
                         dp_rel_err=abs((p_in - r['p']['b']) - (p_in - p_ode)) / (p_in - p_ode),
                         T_out_solver=r['T_node']['b'], T_out_ode=T_ode))
    return rows


def mass_balance_check(n_days=40):
    H = h2net.load('gl134')
    files = sorted(glob.glob('../data/gl134/Nominations-134-v2-20211129/*.scn'))[::30][:n_days]
    worst = 0.0
    for f in files:
        scn = gaslib.read_scn(f)
        d = H.demand(scn, 1.0)
        m = H.model()
        r = H.solve(m, d)
        bal = {n: 0.0 for n in m.nodes}
        for k, e in enumerate(m.pipes):
            bal[e['u']] -= r['m_pipe'][k]; bal[e['v']] += r['m_pipe'][k]
        for j, a in enumerate(m.active):
            bal[a['u']] -= r['m_active'][j]; bal[a['v']] += r['m_active'][j]
        for n, q in d.items():
            bal[n] -= q
        for n, q in r['supply'].items():
            bal[n] += q
        worst = max(worst, max(abs(v) for v in bal.values()) / sum(d.values()))
    return worst, len(files)


files_ = None
if __name__ == '__main__':
    import pandas as pd
    df = pd.DataFrame(single_pipe_cases())
    print(df.to_string(index=False))
    w, n = mass_balance_check()
    print(f'Worst relative nodal mass imbalance over {n} real days: {w:.2e}')
    df.to_csv('../results/verification_single_pipe.csv', index=False)
