"""Stage-1 figures: network maps and hydrogen capacity over historical days."""
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import h2net

BLUE, ORANGE, AQUA, GRAY, INK = '#257de0', '#f47230', '#00b894', '#9c9c9c', '#222222'
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#888888', 'axes.labelcolor': INK,
                     'xtick.color': '#555555', 'ytick.color': '#555555',
                     'savefig.dpi': 300, 'font.family': 'DejaVu Sans'})
OUT = '../results/'


def draw(ax, H, title):
    nd = H.nodes
    for e in H.pipes:
        a, b = nd[e['u']], nd[e['v']]
        ax.plot([a['x'], b['x']], [a['y'], b['y']], color='#7a8a99',
                lw=0.6 + 3.0 * (e['D'] - 0.25) / 0.75, solid_capstyle='round', zorder=1)
    for a in H.active:
        u, v = nd[a['u']], nd[a['v']]
        ax.plot([u['x'], v['x']], [u['y'], v['y']], color=INK, lw=1.2, ls=(0, (1, 1)), zorder=2)
        ax.scatter([(u['x'] + v['x']) / 2], [(u['y'] + v['y']) / 2], marker='s' if a['kind'] == 'compressor' else 'D',
                   s=46, facecolor='white', edgecolor=INK, lw=1.2, zorder=4)
    for kind, mk, c, s in [('junction', 'o', GRAY, 8), ('sink', 'o', BLUE, 22), ('source', '^', ORANGE, 90)]:
        xs = [d['x'] for d in nd.values() if d['kind'] == kind]
        ys = [d['y'] for d in nd.values() if d['kind'] == kind]
        ax.scatter(xs, ys, marker=mk, s=s, color=c, edgecolor='white', lw=0.8, zorder=5 if kind == 'source' else 3)
    ax.set_title(title, fontsize=10, loc='left', color=INK)
    ax.set_aspect('equal'); ax.axis('off')


def fig_maps():
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.2), gridspec_kw=dict(width_ratios=[1.25, 1]))
    draw(axes[0], h2net.load('gl134'), '(a) GasLib-134: Greek transmission grid (radial)')
    draw(axes[1], h2net.load('gl40'), '(b) GasLib-40: meshed benchmark (6 loops)')
    h = [Line2D([], [], marker='^', ls='', color=ORANGE, ms=8, label='Entry (supply)'),
         Line2D([], [], marker='o', ls='', color=BLUE, ms=5, label='Exit (demand)'),
         Line2D([], [], marker='o', ls='', color=GRAY, ms=3, label='Junction'),
         Line2D([], [], marker='s', ls='', mfc='white', mec=INK, ms=6, label='Compressor'),
         Line2D([], [], marker='D', ls='', mfc='white', mec=INK, ms=5, label='Control valve'),
         Line2D([], [], color='#7a8a99', lw=0.8, label='Pipe, DN250'),
         Line2D([], [], color='#7a8a99', lw=3.6, label='Pipe, DN1000')]
    fig.legend(handles=h, loc='lower center', ncol=7, frameon=False, fontsize=8)
    plt.tight_layout(rect=(0, 0.06, 1, 1))
    plt.savefig(OUT + 'fig_networks.png', bbox_inches='tight'); plt.close()


def fig_capacity():
    df = pd.read_csv(OUT + 'gl134_capacity_by_day.csv', parse_dates=['date']).sort_values('date')
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw=dict(width_ratios=[2.2, 1]))
    ax = axes[0]
    ax.scatter(df['date'], df['alpha_star'].clip(upper=4), s=5, color=BLUE, lw=0, alpha=0.8)
    ax.axhline(1.0, color=GRAY, lw=1, ls='--')
    ax.text(df['date'].iloc[-1], 0.82, 'energy parity with historical NG demand', fontsize=7.5, color='#555555', ha='right')
    ax.text(df['date'].iloc[0], 4.08, 'search capped at 4', fontsize=7, color='#777777')
    ax.set_ylabel(r'max. H$_2$ load $\alpha^*$ (–)')
    ax.set_title(r'(a) Deliverable H$_2$ load per historical day (GasLib-134)', loc='left', fontsize=10)
    ax.grid(axis='y', color='#e6e6e6', lw=0.6); ax.set_ylim(0, 4.3)
    ax = axes[1]
    ax.scatter(df['ng_energy_MW'] / 1e3, df['alpha_star'].clip(upper=4), s=9, color=BLUE, alpha=0.55, lw=0)
    ax.axhline(1.0, color=GRAY, lw=1, ls='--')
    ax.set_xlabel('historical NG energy demand (GW, HHV)')
    ax.set_ylabel(r'$\alpha^*$ (–)')
    ax.set_title('(b) Capacity vs. demand level', loc='left', fontsize=10)
    ax.grid(color='#e6e6e6', lw=0.6); ax.set_ylim(bottom=0)
    plt.tight_layout()
    plt.savefig(OUT + 'fig_capacity.png', bbox_inches='tight'); plt.close()


if __name__ == '__main__':
    fig_maps()
    import os
    if os.path.exists(OUT + 'gl134_capacity_by_day.csv'):
        fig_capacity()
