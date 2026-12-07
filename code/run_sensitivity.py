"""Sensitivity of capacity and criticality rankings to modelling assumptions
(GasLib-134, 31 historical days)."""
import glob, time
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.stats import spearmanr
import h2net, gaslib, criticality as cr

FILES = sorted(glob.glob('../data/gl134/Nominations-134-v2-20211129/*.scn'))[::40]
VARIANTS = {
    'base':            dict(kw={}, U=None, v_trip=30.0),
    'v_design_40':     dict(kw=dict(v_max=40.0), U=None, v_trip=60.0),
    'v_design_60':     dict(kw=dict(v_max=60.0), U=None, v_trip=90.0),
    'v_trip_45':       dict(kw={}, U=None, v_trip=45.0),
    'T_soil_5C':       dict(kw=dict(T_soil=278.15), U=None, v_trip=30.0),
    'T_soil_15C':      dict(kw=dict(T_soil=288.15), U=None, v_trip=30.0),
    'U_1':             dict(kw={}, U=1.0, v_trip=30.0),
    'U_4':             dict(kw={}, U=4.0, v_trip=30.0),
    'eta_c_0.65':      dict(kw=dict(eta_c=0.65), U=None, v_trip=30.0),
}


def work(args):
    name, f = args
    v = VARIANTS[name]
    H = h2net.load('gl134', **v['kw'])
    if v['U'] is not None:
        for e in H.pipes:
            e['U'] = v['U']
    scn = gaslib.read_scn(f)
    a = h2net.max_load(H, scn, hi=6.0)
    d = H.demand(scn, 0.9 * a)
    imp = cr.node_impacts(H, d, v_trip=v['v_trip'])
    r1 = H.solve(H.model(), H.demand(scn, 1.0))
    return dict(variant=name, date=f[-14:-4], alpha_star=a,
                comp_MW_at_1=r1['compressor_power_W'] / 1e6 if r1 else np.nan,
                Tmax_at_1=max(r1['T_node'].values()) - 273.15 if r1 else np.nan,
                impacts=imp)


if __name__ == '__main__':
    t = time.time()
    with Pool(2) as p:
        res = p.map(work, [(n, f) for n in VARIANTS for f in FILES], chunksize=2)
    base = {r['date']: r['impacts'] for r in res if r['variant'] == 'base'}
    rows = []
    for r in res:
        b = base[r['date']]
        nodes = list(b)
        x = [b[n]['impact'] for n in nodes]; y = [r['impacts'][n]['impact'] for n in nodes]
        top_b = set(sorted(nodes, key=lambda n: -b[n]['impact'])[:10])
        top_v = set(sorted(nodes, key=lambda n: -r['impacts'][n]['impact'])[:10])
        rows.append(dict(variant=r['variant'], date=r['date'], alpha_star=r['alpha_star'],
                         comp_MW_at_1=r['comp_MW_at_1'], Tmax_at_1=r['Tmax_at_1'],
                         mean_impact=np.mean(y), rho_vs_base=spearmanr(x, y).correlation,
                         top10_overlap=len(top_b & top_v) / 10,
                         cascade_share=np.mean([r['impacts'][n]['cascade_steps'] > 0 for n in nodes])))
    df = pd.DataFrame(rows)
    df.to_csv('../results/sensitivity_by_day.csv', index=False)
    s = df.groupby('variant').agg(alpha_star_median=('alpha_star', 'median'),
                                  share_days_alpha_ge_1=('alpha_star', lambda x: (x >= 1).mean()),
                                  comp_MW_median=('comp_MW_at_1', 'median'),
                                  mean_impact=('mean_impact', 'mean'),
                                  rho_vs_base=('rho_vs_base', 'mean'),
                                  top10_overlap=('top10_overlap', 'mean'),
                                  cascade_share=('cascade_share', 'mean'))
    s.to_csv('../results/table_sensitivity.csv')
    print(s.round(3).to_string()); print('%.0fs' % (time.time() - t))
