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
def summarize_calibration():
    data = load('sim4_calibration.json')
    summary = dict(beta_hat_pop=data['beta_hat_pop'])
    for sweep in ('n', 'mcal', 'm'):
        rows = [row for row in data['rows'] if row['sweep'] == sweep]
        values = sorted({row[sweep] for row in rows})
        calibrated = [rmse([row['calibrated'] for row in rows if row[sweep] == value], 0.25) for value in values]
        ordinary = [rmse([row['uncalibrated'] for row in rows if row[sweep] == value], 0.25) for value in values]
        summary[sweep] = dict(vals=values, rmse_cal=calibrated, rmse_unc=ordinary, slope=slope(values[:-1], calibrated[:-1]))
        if sweep == "n":
            summary[sweep]["rmse_real"] = [rmse([row["real"] for row in rows if row[sweep] == value], 0.25) for value in values]
    return summary


if __name__ == '__main__':
    with open(os.path.join(RES, 'summary.json'), 'w') as out:
        json.dump({'sim4': summarize_calibration()}, out)
