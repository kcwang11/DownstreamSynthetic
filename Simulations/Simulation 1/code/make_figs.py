"""Figures (figures/sim*.pdf) and summary numbers (results/summary.json) for Section 4."""
import json
import os
import collections
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import RES, FIG

C1, C2, C3, C4, C7 = '#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#4a3aa7'
INK, INK2, GRID = '#0b0b0b', '#52514e', '#d9d8d4'
plt.rcParams.update({
    'font.size': 8.5, 'axes.titlesize': 9, 'axes.labelsize': 8.5, 'legend.fontsize': 7.0,
    'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'axes.edgecolor': INK2,
    'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
    'axes.spines.top': False, 'axes.spines.right': False, 'lines.linewidth': 1.5,
    'lines.markersize': 4.2, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.5,
    'legend.frameon': False, 'font.family': 'serif', 'mathtext.fontset': 'cm',
    'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
})
ACOL = {0.25: (C1, 'o'), 0.5: (C2, 's'), 1.0: (C3, '^'), 2.0: (C7, 'D')}



def load(name):
    return json.load(open(os.path.join(RES, name)))


def title(ax, s):
    ax.set_title(s, loc='left', color=INK, fontsize=9)


def slope(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = (x > 0) & (y > 0)
    return float(np.polyfit(np.log(x[ok]), np.log(y[ok]), 1)[0])


def ref(ax, x, y0, p, label=None, **kw):
    x = np.asarray(x, float)
    ax.plot(x, y0 * (x / x[0]) ** p, ls=':', color=INK2, lw=1.0, label=label, **kw)


def rmse(v, t):
    v = np.asarray(v)
    return float(np.sqrt(np.mean((v - t) ** 2)))


def save(fig, name):
    fig.savefig(os.path.join(FIG, name))
    plt.close(fig)


# ----------------------------------------------------------------------------
def fig1():
    pop = load('sim1_population.json')
    mc = load('sim1_mc.json')
    n = np.array([p['n'] for p in pop])
    fig, axs = plt.subplots(1, 2, figsize=(6.2, 2.25), constrained_layout=True)
    ax = axs[0]
    ax.loglog(n, [p['W_inf'] for p in pop], 'o-', color=C1, label=r'$W_\infty$ bound')
    ax.loglog(n, [p['MMD'] for p in pop], 's-', color=C3, label='Gaussian MMD')
    ax.loglog(n, [p['TV'] for p in pop], '^-', color=C2, label='TV')
    ref(ax, n, 0.5 * pop[0]['W_inf'], -0.5, label=r'slope $-1/2$')
    ax.set_xlabel('real sample size $n$')
    ax.set_ylabel(r'distance between $P_0$ and $\widehat P_n$')
    ax.legend(loc='lower left', ncol=2, fontsize=6.6)
    ax.set_ylim(1e-4, 1)
    title(ax, '(a) The learned law converges')
    ax = axs[1]
    b0 = pop[0]['beta_P']
    d = collections.defaultdict(list)
    for r in mc:
        d[(r['n'], r['m'] // r['n'])].append(r)
    for mult, col, mk in [(10, C2, 's'), (100, C7, 'D')]:
        ns = sorted(k[0] for k in d if k[1] == mult)
        mu = [np.mean([r['synthetic'] for r in d[(x, mult)]]) for x in ns]
        sd = [np.std([r['synthetic'] for r in d[(x, mult)]]) for x in ns]
        ax.errorbar(ns, mu, yerr=sd, fmt=mk + '-', color=col, capsize=2, lw=1.2,
                    label=fr'synthetic, $m={mult}n$')
    ns = sorted(k[0] for k in d if k[1] == 10)
    real = [np.mean([r['real'] for r in d[(x, 10)]]) for x in ns]
    sdr = [np.std([r['real'] for r in d[(x, 10)]]) for x in ns]
    ax.errorbar(ns, real, yerr=sdr, fmt='o-', color=C1, capsize=2, lw=1.2, label='real data')
    ax.axhline(b0, color=INK2, ls='--', lw=1.0)
    ax.text(2e4, b0 + 0.015, r'$\beta_0=0.125$', color=INK2, fontsize=7)
    ax.set_xscale('log')
    ax.set_ylim(-0.08, 0.3)
    ax.set_xlabel('real sample size $n$')
    ax.set_ylabel('estimated coefficient')
    ax.legend(loc='upper right', fontsize=6.6)
    title(ax, '(b) The synthetic coefficient does not')
    save(fig, 'sim1_failure.pdf')
    return fig


# ----------------------------------------------------------------------------

if __name__ == '__main__':
    fig1()
