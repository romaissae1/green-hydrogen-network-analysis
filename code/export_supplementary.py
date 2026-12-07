"""Export network data (nodes, pipes, active elements, adjacency) and results
for the supplementary material."""
import os, pickle, shutil
import numpy as np, pandas as pd, networkx as nx
import h2net
OUT = '../supp/data/'
os.makedirs(OUT + 'networks', exist_ok=True); os.makedirs(OUT + 'results', exist_ok=True)

def dump(name, nodes, pipes, active, demand=None, src_cap=None):
    d = os.path.join(OUT, 'networks', name); os.makedirs(d, exist_ok=True)
    nd = pd.DataFrame([dict(node=n, kind=v['kind'], x=v['x'],
                            pmin_bar=v['pmin'], pmax_bar=v['pmax'],
                            base_demand_kg_s=(demand or {}).get(n, np.nan),
                            entry_capacity_kg_s=(src_cap or {}).get(n, np.nan),
                            y=v['y']) for n, v in nodes.items()])
    nd.to_csv(os.path.join(d, 'nodes.csv'), index=False)
    pd.DataFrame([dict(pipe=e['id'], from_node=e['u'], to_node=e['v'], length_km=e['L'] / 1e3, diameter_m=e['D'],
                       roughness_m=e['eps'], heat_transfer_W_m2K=e['U']) for e in pipes]).to_csv(os.path.join(d, 'pipes.csv'), index=False)
    pd.DataFrame([dict(element=a['id'], kind=a['kind'], from_node=a['u'], to_node=a['v'],
                       outlet_max_bar=a.get('pout_max')) for a in active],
                 columns=['element', 'kind', 'from_node', 'to_node', 'outlet_max_bar']).to_csv(os.path.join(d, 'active_elements.csv'), index=False)
    G = nx.Graph(); G.add_nodes_from(nodes)
    G.add_edges_from((e['u'], e['v']) for e in pipes); G.add_edges_from((a['u'], a['v']) for a in active)
    nx.to_pandas_adjacency(G, nodelist=list(nodes), dtype=int).to_csv(os.path.join(d, 'adjacency.csv'))

for nm, lab in [('gl134', 'GasLib-134'), ('gl40', 'GasLib-40')]:
    H = h2net.load(nm); dump(lab, H.nodes, H.pipes, H.active, src_cap=H.src_cap)
nets = pickle.load(open('../results/synth_networks.pkl', 'rb'))
for name, v in nets.items():
    dump(name, v['nodes'], v['pipes'], [], v['demand'], v['src_cap'])
meta = pd.read_csv('../results/synth_meta.csv'); meta.to_csv(OUT + 'networks/synthetic_ensemble_index.csv', index=False)
for f in os.listdir('../results'):
    if f.endswith('.csv'):
        shutil.copy('../results/' + f, OUT + 'results/' + f)
print(len(os.listdir(OUT + 'networks')), 'network folders')
