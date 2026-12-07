"""Maximum deliverable hydrogen load (alpha*) for every historical GasLib-134 day."""
import glob, sys, time
import numpy as np, pandas as pd
from multiprocessing import Pool
import h2net, gaslib

FILES = sorted(glob.glob('../data/gl134/Nominations-134-v2-20211129/*.scn'))
H = h2net.load('gl134')

def work(f):
    scn = gaslib.read_scn(f)
    ng_energy = sum(q for q in scn.values() if q > 0) * 1000 / 3600 * H.hhv_ng / 1e6  # MW
    a = h2net.max_load(H, scn, hi=4.0)
    sens = FILES.index(f) % 10 == 0
    a_nov = h2net.max_load(H, scn, hi=4.0, check_v=False) if sens else np.nan
    a_nosrc = h2net.max_load(H, scn, hi=4.0, check_src=False) if sens else np.nan
    r = H.solve(H.model(), H.demand(scn, 1.0))
    return dict(date=f[-14:-4], ng_energy_MW=ng_energy, alpha_star=a,
                alpha_no_velocity=a_nov, alpha_no_supply_cap=a_nosrc,
                feasible_at_1=H.feasible(r),
                vmax_at_1=float(r['velocity'].max()) if r else np.nan,
                pmin_at_1=float(min(r['p'].values())) if r else np.nan,
                comp_MW_at_1=r['compressor_power_W'] / 1e6 if r else np.nan,
                residual_at_1=r['mass_balance_residual'] if r else np.nan)

if __name__ == '__main__':
    t = time.time()
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as p:
        rows = p.map(work, FILES, chunksize=4)
    df = pd.DataFrame(rows)
    df.to_csv('../results/gl134_capacity_by_day.csv', index=False)
    print(df.describe().T.to_string()); print('time %.0fs' % (time.time() - t))
