"""Plot the population coefficient errors from the main Simulation 3 table."""

import csv
from pathlib import Path
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code" / "sim"))
from sim3_conditional import NS_POP, pop_row


def main():
    # The first two curves coincide. Alternate their markers at the actual n values.
    series = (
        ("pair", r"Accurate joint law of $(X,Y)\mid Z$", "#2a78d6", "o", "-", (0, 2)),
        ("mean-only", r"Accurate $\mathrm{E}[Y\mid X,Z]$", "#1b9d70", "^", (0, (4, 4)), (1, 2)),
        ("separate", r"Independent draws from $X\mid Z$ and $Y\mid Z$", "#eb6834", "s", "-", 1),
    )
    plt.rcParams.update({
        "font.family": "serif", "mathtext.fontset": "cm", "font.size": 10.5,
        "axes.edgecolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#52514e",
        "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
    })
    fig, ax = plt.subplots(figsize=(5.5, 3.6), layout="constrained")
    with (ROOT / "results" / "sim3_plotted_points.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["distribution", "n", "beta_Phat", "abs_beta_error", "ln_abs_beta_error"])
        for family, label, color, marker, style, marker_positions in series:
            rows = [pop_row(family, n) for n in NS_POP]
            log_errors = np.log([row["err"] for row in rows])
            for row, value in zip(rows, log_errors):
                writer.writerow([family, row["n"], row["beta_hat"], row["err"], value])
            ax.plot(NS_POP, log_errors, color=color, linestyle=style, linewidth=1.6,
                    marker=marker, markevery=marker_positions, markersize=4.2, label=label)

    ax.set_xscale("log", base=2)
    ax.set_xticks(NS_POP[::2], [rf"$2^{{{power}}}$" for power in range(6, 21, 2)])
    ax.set_xlabel(r"real sample size $n$")
    ax.set_ylabel(r"$\log\,|\beta(\widehat{P}_n^{(j)})-\beta_0|$")
    ax.set_axisbelow(True)
    ax.grid(which="major", color="#d9d8d4", linewidth=0.55)
    ax.legend(loc="lower left", frameon=False, handlelength=2.4, fontsize=9.0)
    ax.margins(x=0.035, y=0.055)
    output = ROOT / "figures"
    output.mkdir(exist_ok=True)
    fig.savefig(output / "sim3_population_error.pdf")
    fig.savefig(output / "sim3_population_error.png", dpi=210)
    plt.close(fig)


if __name__ == "__main__":
    main()
