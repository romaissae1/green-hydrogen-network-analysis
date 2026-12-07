"""Stage-2 experiments. Outputs CSVs in ../results/.

Load levels per network-scenario:
  'moderate'  : alpha = 0.5 alpha*   (comfortable operation)
  'near_cap'  : alpha = 0.9 alpha*   (operation close to hydraulic limits)
alpha* = largest load meeting every pressure/velocity/supply limit (intact).
"""
import glob, sys, time, pickle
import numpy as np, pandas as pd
from multiprocessing import Pool
import h2net, gaslib, synth, analysis as an

LEVELS = {'moderate': 0.5, 'near_cap': 0.9}
N_SYNTH = 150
OUT = '../results/'


def job_gl134(args):
    i, f, curves = args
    H = h2net.load('gl134')
    scn = gaslib.read_scn(f)
    a_star = h2net.max_load(H, scn, hi=4.0)
    nodes, cur = [], []
    for lvl, frac in LEVELS.items():
        d = H.demand(scn, frac * a_star)
        meta = dict(family='GasLib-134', net='gl134', scenario=f[-14:-4], level=lvl,
                    alpha=frac * a_star, alpha_star=a_star)
        nodes += an.node_table(H, d, meta)
        if curves and lvl == 'near_cap':
            cur += an.removal_curves(H, d, meta, seed=i)
    return nodes, cur


def job_gl40(args):
    i, curves = args
    H = h2net.load('gl40')
    base = H.demand(gaslib.read_scn('../data/gl40/GasLib-40-v1-20211130.scn'), 1.0)
    rng = np.random.default_rng(4000 + i)
    pert = {n: q * float(np.exp(rng.normal(0, 0.3))) for n, q in base.items()}
    s = sum(base.values()) / sum(pert.values())
    pert = {n: q * s for n, q in pert.items()}
    a_star = synth.max_load_dem(H, pert, hi=1.0, tol=0.005)
    nodes, cur = [], []
    for lvl, frac in LEVELS.items():
        d = synth.scaled(pert, frac * a_star)
        meta = dict(family='GasLib-40', net='gl40', scenario=f'demand_{i}', level=lvl,
                    alpha=frac * a_star, alpha_star=a_star)
        nodes += an.node_table(H, d, meta)
        if curves and lvl == 'near_cap':
            cur += an.removal_curves(H, d, meta, seed=i)
    return nodes, cur


def job_synth(args):
    try:
        return _job_synth(args)
    except Exception as exc:          # a failed realisation is simply skipped
        print('seed', args[0], 'skipped:', repr(exc)[:80], flush=True)
        return [], [], None, None


def _job_synth(args):
    seed, curves = args
    H = synth.generate(seed)
    if H is None:
        return [], [], None, None
    a_star = synth.max_load_dem(H, H.base_demand)
    nodes, cur = [], []
    for lvl, frac in LEVELS.items():
        d = synth.scaled(H.base_demand, frac * a_star)
        meta = dict(family='Synthetic', net=H.name, scenario='design', level=lvl,
                    alpha=frac * a_star, alpha_star=a_star)
        nodes += an.node_table(H, d, meta)
        if curves and lvl == 'near_cap':
            cur += an.removal_curves(H, d, meta, seed=seed)
    meta = dict(H.meta, net=H.name, alpha_star=a_star)
    net = dict(nodes=H.nodes, pipes=H.pipes, src_cap=H.src_cap, demand=H.base_demand)
    return nodes, cur, meta, net


if __name__ == '__main__':
    part = sys.argv[1]
    t = time.time()
    with Pool(2) as pool:
        if part == 'gl134':
            fs = sorted(glob.glob('../data/gl134/Nominations-134-v2-20211129/*.scn'))[::20]
            res = pool.map(job_gl134, [(i, f, i % 3 == 0) for i, f in enumerate(fs)], chunksize=1)
            metas = None
        elif part == 'gl40':
            res = pool.map(job_gl40, [(i, i < 10) for i in range(30)], chunksize=1)
            metas = None
        else:
            seeds = list(range(1000, 1000 + int(N_SYNTH * 1.12)))
            out = pool.map(job_synth, [(s, (s - 1000) < 45) for s in seeds], chunksize=1)
            out = [o for o in out if o[2] is not None][:N_SYNTH]
            res = [(o[0], o[1]) for o in out]
            pd.DataFrame([o[2] for o in out]).to_csv(OUT + 'synth_meta.csv', index=False)
            with open(OUT + 'synth_networks.pkl', 'wb') as fh:
                pickle.dump({o[2]['net']: o[3] for o in out}, fh)
    nodes = [r for o in res for r in o[0]]
    cur = [r for o in res for r in o[1]]
    pd.DataFrame(nodes).to_csv(OUT + f'nodes_{part}.csv', index=False)
    pd.DataFrame(cur).to_csv(OUT + f'curves_{part}.csv', index=False)
    print(part, len(nodes), 'node rows', len(cur), 'curve rows', '%.0fs' % (time.time() - t))
