"""Rerun the population part of Simulation 2 and plot log coefficient error against W1."""

import csv
from pathlib import Path
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from calculate import mixture_constant, warp_distance


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code" / "sim"))
from sim2_rates import NS_POP, pop_row


def main():
    # These are the releases used for the four rows in the main text.
    families = ("warp_0.25", "warp_0.5", "mixture")
    constant = mixture_constant()
    points = {family: [] for family in families}
    for family in families:
        for n in NS_POP:
            row = pop_row(family, n)
            w1 = row["delta"] * constant if family == "mixture" else warp_distance(row)
            points[family].append((n, row["beta_hat"], w1, np.log(row["err"])))

    # The two mixture curves coincide. Alternate their marker positions and
    # overlay a dashed line on a solid one without changing any coordinates.
    series = (
        ("1/4", "warp_0.25", "#2a78d6", "o", "-", 1),
        ("1/2", "warp_0.5", "#eb6834", "s", "-", 1),
        ("1", "mixture", "#1b9d70", "^", "-", (0, 2)),
        ("2", "mixture", "#4a3aa7", "D", (0, (3.5, 3.5)), (1, 2)),
    )
    plt.rcParams.update({
        "font.family": "serif", "mathtext.fontset": "cm", "font.size": 10.5,
        "axes.edgecolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#52514e",
        "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
    })
    fig, ax = plt.subplots(figsize=(5.5, 3.6), layout="constrained")
    with (HERE / "plotted_points.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["alpha", "family", "n", "beta_Phat", "W1", "ln_abs_beta_error"])
        for alpha, family, color, marker, line, marker_positions in series:
            for point in points[family]:
                writer.writerow((alpha, family, *point))
            _, _, w1, log_error = np.array(points[family]).T
            ax.plot(w1, log_error, color=color, linestyle=line, linewidth=1.6,
                    marker=marker, markevery=marker_positions, markersize=4.2,
                    label=rf"$\alpha={alpha}$")

    ax.set_xscale("log")
    ax.set_xlabel(r"$W_1(\widehat{P}_n,P_0)$")
    ax.set_ylabel(r"$\log\,|\beta(\widehat{P}_n)-\beta_0|$")
    ax.invert_xaxis()
    ax.set_axisbelow(True)
    ax.grid(which="major", color="#d9d8d4", linewidth=0.55)
    ax.legend(loc="lower left", ncol=2, frameon=False, handlelength=2.4,
              columnspacing=1.4, borderaxespad=0.45, fontsize=9.5)
    ax.margins(x=0.035, y=0.055)
    out = HERE.parent / "figures"
    out.mkdir(exist_ok=True)
    fig.savefig(out / "sim2_population_w1.pdf")
    fig.savefig(out / "sim2_population_w1.png", dpi=210)
    plt.close(fig)


if __name__ == "__main__":
    main()
