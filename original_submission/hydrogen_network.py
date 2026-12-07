"""
Green Hydrogen Distribution Network Analysis
From Centrality to Control: Graph-Based Scenario Experiments
and Machine Learning for Efficient Green Hydrogen Distribution Infrastructure
"""

import numpy as np
import pandas as pd
import networkx as nx
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)

# ── Color palette ──────────────────────────────────────────────────────────────
COLORS = {
    'production':   '#2ecc71',
    'storage':      '#3498db',
    'hub':          '#e67e22',
    'consumer':     '#e74c3c',
    'edge_pipe':    '#7f8c8d',
    'edge_primary': '#2c3e50',
    'highlight':    '#9b59b6',
}
NODE_TYPE_LABEL = {
    'production': 'Production',
    'storage':    'Storage',
    'hub':        'Distribution Hub',
    'consumer':   'Consumer',
}

OUTPUT = '/mnt/user-data/outputs/'

# ══════════════════════════════════════════════════════════════════════════════
# 1.  THE SYNTHETIC NETWORK
# ══════════════════════════════════════════════════════════════════════════════

def build_hydrogen_network():
    """
    City-scale synthetic green hydrogen distribution network.

    Nodes
    ─────
      5  Production sites  (renewable-energy-powered electrolysis)
      8  Storage nodes     (compressed / liquid H₂ tanks)
     10  Distribution hubs (city-district injection points)
     22  Consumer nodes    (industrial, residential, transport)

    Total: 45 nodes
    """
    G = nx.DiGraph()

    production_nodes = [f'P{i}' for i in range(1, 6)]
    storage_nodes    = [f'S{i}' for i in range(1, 9)]
    hub_nodes        = [f'H{i}' for i in range(1, 11)]
    consumer_nodes   = [f'C{i}' for i in range(1, 23)]

    for n in production_nodes:
        G.add_node(n, type='production',
                   capacity=np.random.uniform(100, 500),
                   efficiency=np.random.uniform(0.70, 0.95))

    for n in storage_nodes:
        G.add_node(n, type='storage',
                   capacity=np.random.uniform(200, 800),
                   efficiency=np.random.uniform(0.80, 0.95))

    for n in hub_nodes:
        G.add_node(n, type='hub',
                   capacity=np.random.uniform(150, 400),
                   efficiency=np.random.uniform(0.75, 0.92))

    for n in consumer_nodes:
        demand_type = np.random.choice(['industrial', 'residential', 'transport'],
                                       p=[0.3, 0.5, 0.2])
        G.add_node(n, type='consumer',
                   demand=np.random.uniform(10, 100),
                   demand_type=demand_type)

    def add_edge(u, v, w=None, cap=None):
        if w   is None: w   = np.random.uniform(0.5, 5.0)
        if cap is None: cap = np.random.uniform(50, 300)
        loss = np.random.uniform(0.01, 0.08)
        G.add_edge(u, v, weight=w, capacity=cap, loss=loss,
                   flow=cap * np.random.uniform(0.3, 0.9))

    # Production → Storage (each P connects to 2-3 S)
    p_to_s = {
        'P1': ['S1', 'S2'], 'P2': ['S2', 'S3', 'S4'],
        'P3': ['S3', 'S5'], 'P4': ['S5', 'S6', 'S7'],
        'P5': ['S7', 'S8'],
    }
    for p, ss in p_to_s.items():
        for s in ss:
            add_edge(p, s, w=np.random.uniform(1, 3), cap=np.random.uniform(150, 400))

    # Storage ↔ Storage (cross-links for resilience)
    s_links = [('S1','S2'),('S2','S4'),('S3','S4'),('S5','S6'),('S6','S8'),('S4','S5')]
    for u, v in s_links:
        add_edge(u, v); add_edge(v, u)

    # Storage → Hub
    s_to_h = {
        'S1': ['H1','H2'], 'S2': ['H2','H3'], 'S3': ['H3','H4'],
        'S4': ['H4','H5'], 'S5': ['H5','H6'], 'S6': ['H6','H7'],
        'S7': ['H7','H8'], 'S8': ['H8','H9','H10'],
    }
    for s, hs in s_to_h.items():
        for h in hs:
            add_edge(s, h, w=np.random.uniform(0.5, 2), cap=np.random.uniform(100, 300))

    # Hub ↔ Hub backbone
    h_links = [('H1','H2'),('H2','H3'),('H3','H5'),('H4','H6'),
               ('H5','H7'),('H6','H8'),('H7','H9'),('H8','H10'),('H9','H10')]
    for u, v in h_links:
        add_edge(u, v); add_edge(v, u)

    # Hub → Consumer
    hub_to_consumers = {
        'H1':  ['C1','C2','C3'],  'H2':  ['C3','C4','C5'],
        'H3':  ['C5','C6'],       'H4':  ['C6','C7','C8'],
        'H5':  ['C8','C9','C10'], 'H6':  ['C10','C11'],
        'H7':  ['C11','C12','C13'],'H8': ['C13','C14','C15'],
        'H9':  ['C15','C16','C17'],'H10':['C17','C18','C19','C20'],
    }
    for h, cs in hub_to_consumers.items():
        for c in cs:
            add_edge(h, c, w=np.random.uniform(0.2, 1.5), cap=np.random.uniform(30, 120))

    # Extra consumer connections (resilience)
    extra = [('H1','C4'),('H3','C7'),('H5','C11'),('H7','C16'),
             ('H10','C21'),('H9','C22'),('H6','C20')]
    for u, v in extra:
        add_edge(u, v)

    return G, production_nodes, storage_nodes, hub_nodes, consumer_nodes


# ══════════════════════════════════════════════════════════════════════════════
# 2.  CENTRALITY ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════

def compute_centralities(G):
    UG = G.to_undirected()
    cent = {
        'degree':      nx.degree_centrality(G),
        'betweenness': nx.betweenness_centrality(G, weight='weight', normalized=True),
        'closeness':   nx.closeness_centrality(UG, distance='weight'),
        'pagerank':    nx.pagerank(G, weight='weight', alpha=0.85),
        'eigenvector': nx.eigenvector_centrality_numpy(UG, weight='weight'),
    }
    df = pd.DataFrame(cent)
    df.index.name = 'node'
    df['type'] = [G.nodes[n]['type'] for n in df.index]
    # composite score (equal weights)
    metrics = ['degree','betweenness','closeness','pagerank','eigenvector']
    df['composite'] = df[metrics].apply(
        lambda col: (col - col.min()) / (col.max() - col.min() + 1e-9)
    ).mean(axis=1)
    return df, metrics


# ══════════════════════════════════════════════════════════════════════════════
# 3.  SCENARIO EXPERIMENTS
# ══════════════════════════════════════════════════════════════════════════════

def network_efficiency(G):
    UG = G.to_undirected()
    return nx.global_efficiency(UG)

def scenario_node_removal(G, cent_df, n_remove=10):
    """Remove top-composite nodes one-by-one; track efficiency drop."""
    top_nodes = cent_df.nlargest(n_remove, 'composite').index.tolist()
    results = []
    G_tmp = G.copy()
    baseline = network_efficiency(G_tmp)
    results.append({'removed': 'None (baseline)', 'n_removed': 0,
                    'efficiency': baseline, 'efficiency_drop_pct': 0.0})
    for i, node in enumerate(top_nodes, 1):
        if node in G_tmp:
            G_tmp.remove_node(node)
        eff = network_efficiency(G_tmp)
        drop = (baseline - eff) / baseline * 100
        results.append({'removed': node, 'n_removed': i,
                        'efficiency': eff, 'efficiency_drop_pct': drop})
    return pd.DataFrame(results)

def scenario_random_removal(G, n_trials=30, n_remove=10):
    """Random node removal baseline."""
    all_nodes = list(G.nodes())
    baseline = network_efficiency(G)
    records = []
    for trial in range(n_trials):
        sample = np.random.choice(all_nodes, n_remove, replace=False)
        G_tmp = G.copy()
        efficiencies = [baseline]
        for node in sample:
            if node in G_tmp:
                G_tmp.remove_node(node)
            efficiencies.append(network_efficiency(G_tmp))
        records.append(efficiencies)
    arr = np.array(records)
    mean_eff = arr.mean(axis=0)
    std_eff  = arr.std(axis=0)
    return mean_eff, std_eff


# ══════════════════════════════════════════════════════════════════════════════
# 4.  MACHINE LEARNING — FLOW EFFICIENCY PREDICTION
# ══════════════════════════════════════════════════════════════════════════════

def build_ml_dataset(G, cent_df):
    records = []
    for node in G.nodes():
        row = {}
        row['degree_cent']      = cent_df.loc[node, 'degree']
        row['betweenness_cent'] = cent_df.loc[node, 'betweenness']
        row['closeness_cent']   = cent_df.loc[node, 'closeness']
        row['pagerank']         = cent_df.loc[node, 'pagerank']
        row['eigenvector_cent'] = cent_df.loc[node, 'eigenvector']
        row['composite']        = cent_df.loc[node, 'composite']
        row['in_degree']        = G.in_degree(node)
        row['out_degree']       = G.out_degree(node)
        # Edge-level aggregates for neighbours
        in_flows  = [G[u][node]['flow']     for u in G.predecessors(node) if 'flow' in G[u][node]]
        out_flows = [G[node][v]['flow']     for v in G.successors(node)   if 'flow' in G[node][v]]
        in_caps   = [G[u][node]['capacity'] for u in G.predecessors(node) if 'capacity' in G[u][node]]
        out_caps  = [G[node][v]['capacity'] for v in G.successors(node)   if 'capacity' in G[node][v]]
        in_loss   = [G[u][node]['loss']     for u in G.predecessors(node) if 'loss' in G[u][node]]
        out_loss  = [G[node][v]['loss']     for v in G.successors(node)   if 'loss' in G[node][v]]
        all_flows = in_flows + out_flows
        all_caps  = in_caps  + out_caps
        all_loss  = in_loss  + out_loss
        row['mean_flow']     = np.mean(all_flows) if all_flows else 0
        row['total_flow']    = np.sum(all_flows)  if all_flows else 0
        row['mean_capacity'] = np.mean(all_caps)  if all_caps  else 0
        row['mean_loss']     = np.mean(all_loss)  if all_loss  else 0
        # Node-level attributes
        attr = G.nodes[node]
        row['node_capacity']  = attr.get('capacity', attr.get('demand', 0))
        row['node_efficiency'] = attr.get('efficiency', 0.85)
        # Target: flow efficiency = mean_flow / mean_capacity (if cap > 0)
        row['flow_efficiency'] = (row['mean_flow'] / row['mean_capacity']
                                  if row['mean_capacity'] > 0 else 0)
        row['node'] = node
        row['type'] = attr['type']
        records.append(row)
    return pd.DataFrame(records)

def train_ml_models(df_ml):
    features = ['degree_cent','betweenness_cent','closeness_cent','pagerank',
                'eigenvector_cent','composite','in_degree','out_degree',
                'mean_flow','total_flow','mean_capacity','mean_loss',
                'node_capacity','node_efficiency']
    X = df_ml[features].values
    y = df_ml['flow_efficiency'].values

    scaler = StandardScaler()
    X_sc = scaler.fit_transform(X)

    X_tr, X_te, y_tr, y_te = train_test_split(X_sc, y, test_size=0.25, random_state=42)

    rf  = RandomForestRegressor(n_estimators=200, max_depth=8, random_state=42)
    gbr = GradientBoostingRegressor(n_estimators=200, max_depth=4, learning_rate=0.05, random_state=42)

    rf.fit(X_tr, y_tr);  gbr.fit(X_tr, y_tr)

    results = {}
    for name, model in [('Random Forest', rf), ('Gradient Boosting', gbr)]:
        y_pred = model.predict(X_te)
        cv     = cross_val_score(model, X_sc, y, cv=5, scoring='r2')
        results[name] = {
            'model': model, 'y_test': y_te, 'y_pred': y_pred,
            'r2':  r2_score(y_te, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_te, y_pred)),
            'mae':  mean_absolute_error(y_te, y_pred),
            'cv_r2_mean': cv.mean(), 'cv_r2_std': cv.std(),
        }

    fi = pd.DataFrame({'feature': features,
                       'importance_rf':  rf.feature_importances_,
                       'importance_gbr': gbr.feature_importances_}
                     ).sort_values('importance_rf', ascending=False)
    return results, fi, features


# ══════════════════════════════════════════════════════════════════════════════
# 5.  FIGURES
# ══════════════════════════════════════════════════════════════════════════════

def node_color_map(G):
    return [COLORS[G.nodes[n]['type']] for n in G.nodes()]

def node_size_map(G, cent_df, metric='composite', base=200, scale=3000):
    vals = cent_df[metric]
    norm = (vals - vals.min()) / (vals.max() - vals.min() + 1e-9)
    return [base + scale * norm[n] for n in G.nodes()]

def layout(G):
    prod  = [n for n in G if G.nodes[n]['type']=='production']
    stor  = [n for n in G if G.nodes[n]['type']=='storage']
    hub   = [n for n in G if G.nodes[n]['type']=='hub']
    cons  = [n for n in G if G.nodes[n]['type']=='consumer']
    pos   = {}
    for i,n in enumerate(prod):  pos[n] = (i*2.5, 3)
    for i,n in enumerate(stor):  pos[n] = (i*1.8, 2)
    for i,n in enumerate(hub):   pos[n] = (i*1.5, 1)
    for i,n in enumerate(cons):  pos[n] = (i*0.9, 0)
    return pos

# Fig 1 – Network topology
def fig_network(G, cent_df, pos):
    fig, ax = plt.subplots(figsize=(16, 9))
    ax.set_facecolor('#f8f9fa'); fig.patch.set_facecolor('#f8f9fa')
    sizes  = node_size_map(G, cent_df, 'composite')
    colors = node_color_map(G)
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color='#bdc3c7',
                           arrows=True, arrowsize=10,
                           width=[G[u][v]['weight']*0.3 for u,v in G.edges()],
                           connectionstyle='arc3,rad=0.05', alpha=0.6)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=colors,
                           node_size=sizes, alpha=0.92)
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=6, font_weight='bold')
    patches = [mpatches.Patch(color=v, label=NODE_TYPE_LABEL[k])
               for k,v in COLORS.items() if k in NODE_TYPE_LABEL]
    ax.legend(handles=patches, loc='upper right', fontsize=9, framealpha=0.9)
    ax.set_title('Green Hydrogen Distribution Network — Synthetic City-Scale Topology',
                 fontsize=13, fontweight='bold', pad=12)
    ax.axis('off')
    plt.tight_layout()
    plt.savefig(OUTPUT+'fig1_network_topology.png', dpi=180, bbox_inches='tight')
    plt.close()
    print("✓ fig1_network_topology.png")

# Fig 2 – Centrality heatmap
def fig_centrality_heatmap(cent_df, metrics):
    fig, ax = plt.subplots(figsize=(14, 10))
    data = cent_df[metrics].T
    norm_data = data.apply(lambda r: (r-r.min())/(r.max()-r.min()+1e-9), axis=1)
    sns.heatmap(norm_data, cmap='YlOrRd', linewidths=0.3,
                cbar_kws={'label': 'Normalised Centrality Score'}, ax=ax)
    ax.set_title('Centraliy Measures Across All Network Nodes (Normalised)',
                 fontsize=12, fontweight='bold')
    ax.set_xlabel('Node', fontsize=10); ax.set_ylabel('Centrality Measure', fontsize=10)
    plt.xticks(rotation=90, fontsize=6); plt.yticks(rotation=0, fontsize=9)
    plt.tight_layout()
    plt.savefig(OUTPUT+'fig2_centrality_heatmap.png', dpi=180, bbox_inches='tight')
    plt.close()
    print("✓ fig2_centrality_heatmap.png")

# Fig 3 – Composite centrality bar (top 15)
def fig_top_nodes(cent_df):
    top = cent_df.nlargest(15, 'composite').copy()
    type_colors = [COLORS[t] for t in top['type']]
    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.barh(top.index[::-1], top['composite'][::-1], color=type_colors[::-1],
                   edgecolor='white', linewidth=0.5)
    ax.set_xlabel('Composite Centrality Score', fontsize=11)
    ax.set_title('Top 15 Critical Nodes by Composite Centrality', fontsize=12, fontweight='bold')
    patches = [mpatches.Patch(color=v, label=NODE_TYPE_LABEL[k])
               for k,v in COLORS.items() if k in NODE_TYPE_LABEL]
    ax.legend(handles=patches, fontsize=9)
    ax.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT+'fig3_top_critical_nodes.png', dpi=180, bbox_inches='tight')
    plt.close()
    print("✓ fig3_top_critical_nodes.png")

# Fig 4 – Centrality distributions by node type
def fig_centrality_by_type(cent_df, metrics):
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.flatten()
    for i, m in enumerate(metrics):
        ax = axes[i]
        for ntype, grp in cent_df.groupby('type'):
            ax.hist(grp[m], bins=10, alpha=0.65, label=NODE_TYPE_LABEL[ntype],
                    color=COLORS[ntype], edgecolor='white')
        ax.set_title(m.replace('_',' ').title(), fontsize=11, fontweight='bold')
        ax.set_xlabel('Centrality Value'); ax.set_ylabel('Count')
        ax.legend(fontsize=7)
    axes[5].set_visible(False)
    fig.suptitle('Centrality Distribution by Node Type', fontsize=13, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig(OUTPUT+'fig4_centrality_by_type.png', dpi=180, bbox_inches='tight')
    plt.close()
    print("✓ fig4_centrality_by_type.png")

# Fig 5 – Scenario: targeted vs random removal
def fig_scenario(df_targeted, mean_rand, std_rand):
    fig, ax = plt.subplots(figsize=(11, 6))
    x  = df_targeted['n_removed'].values
    yt = df_targeted['efficiency'].values
    ax.plot(x, yt, 'o-', color='#e74c3c', linewidth=2.2, markersize=7,
            label='Targeted removal (high centrality)')
    ax.plot(range(len(mean_rand)), mean_rand, 's--', color='#3498db',
            linewidth=2, markersize=6, label='Random removal (mean ± std)')
    ax.fill_between(range(len(mean_rand)),
                    mean_rand - std_rand, mean_rand + std_rand,
                    alpha=0.18, color='#3498db')
    ax.set_xlabel('Number of Nodes Removed', fontsize=11)
    ax.set_ylabel('Network Global Efficiency', fontsize=11)
    ax.set_title('Network Resilience: Targeted vs. Random Node Removal', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT+'fig5_scenario_resilience.png', dpi=180, bbox_inches='tight')
    plt.close()
    print("✓ fig5_scenario_resilience.png")

# Fig 6 – ML feature importance
def fig_feature_importance(fi):
    fig, ax = plt.subplots(figsize=(10, 7))
    x = np.arange(len(fi))
    width = 0.38
    ax.barh(x + width/2, fi['importance_rf'],  width, label='Random Forest',
            color='#2ecc71', edgecolor='white')
    ax.barh(x - width/2, fi['importance_gbr'], width, label='Gradient Boosting',
            color='#3498db', edgecolor='white')
    ax.set_yticks(x); ax.set_yticklabels(fi['feature'], fontsize=9)
    ax.set_xlabel('Feature Importance', fontsize=11)
    ax.set_title('ML Feature Importance for Flow Efficiency Prediction', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10); ax.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT+'fig6_feature_importance.png', dpi=180, bbox_inches='tight')
    plt.close()
    print("✓ fig6_feature_importance.png")

# Fig 7 – Predicted vs Actual
def fig_pred_vs_actual(ml_results):
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    for ax, (name, res) in zip(axes, ml_results.items()):
        ax.scatter(res['y_test'], res['y_pred'], alpha=0.7,
                   color='#9b59b6', edgecolors='white', s=70)
        mn = min(res['y_test'].min(), res['y_pred'].min())
        mx = max(res['y_test'].max(), res['y_pred'].max())
        ax.plot([mn, mx], [mn, mx], 'r--', linewidth=1.5, label='Perfect fit')
        ax.set_xlabel('Actual Flow Efficiency', fontsize=11)
        ax.set_ylabel('Predicted Flow Efficiency', fontsize=11)
        ax.set_title(f'{name}\nR²={res["r2"]:.3f}  RMSE={res["rmse"]:.4f}  MAE={res["mae"]:.4f}',
                     fontsize=10, fontweight='bold')
        ax.legend(fontsize=9); ax.grid(alpha=0.3)
    fig.suptitle('ML Models: Predicted vs. Actual Flow Efficiency', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(OUTPUT+'fig7_predicted_vs_actual.png', dpi=180, bbox_inches='tight')
    plt.close()
    print("✓ fig7_predicted_vs_actual.png")

# Fig 8 – Centrality radar for top-5 nodes
def fig_radar(cent_df, metrics):
    top5 = cent_df.nlargest(5, 'composite')
    labels = [m.replace('_',' ').title() for m in metrics]
    N = len(labels)
    angles = np.linspace(0, 2*np.pi, N, endpoint=False).tolist()
    angles += angles[:1]
    fig, ax = plt.subplots(figsize=(8,8), subplot_kw=dict(polar=True))
    pal = ['#e74c3c','#3498db','#2ecc71','#e67e22','#9b59b6']
    for (node, row), color in zip(top5.iterrows(), pal):
        vals = row[metrics].tolist(); vals += vals[:1]
        ax.plot(angles, vals, 'o-', linewidth=2, color=color, label=node)
        ax.fill(angles, vals, alpha=0.08, color=color)
    ax.set_xticks(angles[:-1]); ax.set_xticklabels(labels, fontsize=11)
    ax.set_title('Centrality Radar — Top 5 Critical Nodes', fontsize=13,
                 fontweight='bold', pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.35, 1.1), fontsize=10)
    plt.tight_layout()
    plt.savefig(OUTPUT+'fig8_radar_top5.png', dpi=180, bbox_inches='tight')
    plt.close()
    print("✓ fig8_radar_top5.png")


# ══════════════════════════════════════════════════════════════════════════════
# 6.  PRINT STATS (used verbatim in the article)
# ══════════════════════════════════════════════════════════════════════════════

def print_stats(G, cent_df, metrics, df_targeted, ml_results, fi):
    UG = G.to_undirected()
    print("\n══════ NETWORK STATISTICS ══════")
    print(f"  Nodes : {G.number_of_nodes()}")
    print(f"  Edges : {G.number_of_edges()}")
    print(f"  Avg degree          : {np.mean([d for _,d in G.degree()]):.2f}")
    print(f"  Network diameter    : {nx.diameter(UG)}")
    print(f"  Avg clustering coef : {nx.average_clustering(UG):.4f}")
    print(f"  Global efficiency   : {nx.global_efficiency(UG):.4f}")
    print(f"  Density             : {nx.density(G):.4f}")

    print("\n══════ TOP 10 NODES (Composite Centrality) ══════")
    print(cent_df.nlargest(10,'composite')[metrics+['composite','type']].to_string())

    print("\n══════ CENTRALITY MEANS BY NODE TYPE ══════")
    print(cent_df.groupby('type')[metrics+['composite']].mean().round(4).to_string())

    print("\n══════ SCENARIO: TARGETED REMOVAL ══════")
    print(df_targeted.to_string(index=False))

    print("\n══════ ML RESULTS ══════")
    for name, res in ml_results.items():
        print(f"  {name}: R²={res['r2']:.4f}  RMSE={res['rmse']:.4f}  "
              f"MAE={res['mae']:.4f}  CV-R²={res['cv_r2_mean']:.4f}±{res['cv_r2_std']:.4f}")

    print("\n══════ TOP 8 FEATURES (RF importance) ══════")
    print(fi.head(8).to_string(index=False))


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    print("Building network …")
    G, prod, stor, hub, cons = build_hydrogen_network()
    pos = layout(G)

    print("Computing centralities …")
    cent_df, metrics = compute_centralities(G)

    print("Running scenarios …")
    df_targeted          = scenario_node_removal(G, cent_df, n_remove=10)
    mean_rand, std_rand  = scenario_random_removal(G, n_trials=50, n_remove=10)

    print("Training ML models …")
    df_ml = build_ml_dataset(G, cent_df)
    ml_results, fi, features = train_ml_models(df_ml)

    print("Generating figures …")
    fig_network(G, cent_df, pos)
    fig_centrality_heatmap(cent_df, metrics)
    fig_top_nodes(cent_df)
    fig_centrality_by_type(cent_df, metrics)
    fig_scenario(df_targeted, mean_rand, std_rand)
    fig_feature_importance(fi)
    fig_pred_vs_actual(ml_results)
    fig_radar(cent_df, metrics)

    print_stats(G, cent_df, metrics, df_targeted, ml_results, fi)
