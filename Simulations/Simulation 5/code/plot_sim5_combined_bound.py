"""Plot the two Simulation 5 estimates against the coupling bound for all four alphas."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[1]


def main():
    rows = json.loads((ROOT / "results" / "sim5" / "summary.json").read_bytes())
    styles = (
        (0.25, "1/4", "#2a78d6", "o"),
        (0.5, "1/2", "#eb6834", "s"),
        (1, "1", "#1b9d70", "^"),
        (2, "2", "#4a3aa7", "D"),
    )
    plt.rcParams.update({
        "font.family": "serif", "mathtext.fontset": "cm", "font.size": 10.5,
        "axes.edgecolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#52514e",
        "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
    })
    fig, ax = plt.subplots(figsize=(5.5, 3.6), layout="constrained")
    handles = []
    for alpha, label, color, marker in styles:
        group = sorted((r for r in rows if r["alpha"] == alpha), key=lambda r: r["frequency"])
        bounds = [r["w1_coupling_bound"] for r in group]
        # Use the Simulation 2 markers. Alternate the markers for alpha 1 and 2
        # where the estimates coincide, while drawing the lines through every point.
        constrained_marks = {1: [0, 1, 2, 4], 2: [0, 1, 3]}.get(alpha, 1)
        nn_marks = {1: (0, 2), 2: (1, 2)}.get(alpha, 1)
        for field, line, face, marks in (
            ("constrained_mean_beta", "-", color, constrained_marks),
            ("ordinary_mean_beta", "--", "none", nn_marks),
        ):
            ax.plot(bounds, [r[field] for r in group], color=color, linestyle=line,
                    linewidth=1.6, marker=marker, markersize=4.2, markerfacecolor=face,
                    markevery=marks)
        handles.append(Line2D([], [], color=color, linestyle="none", marker=marker,
                              markersize=4.2, label=rf"$\alpha={label}$"))
    for beta, label, offset in ((0, "Real coefficient", 4), (-1, "Synthetic coefficient", -4)):
        ax.axhline(beta, linestyle=":", color="#52514e", linewidth=1.0, zorder=1.8)
        ax.annotate(label, (0.99, beta), xycoords=ax.get_yaxis_transform(),
                    xytext=(0, offset), textcoords="offset points", ha="right",
                    va="bottom" if offset > 0 else "top", fontsize=8.5, color="#52514e")
    for label, line in (("Constrained spline", "-"), ("5-NN", "--")):
        handles.append(Line2D([], [], color="#333333", linestyle=line, label=label))
    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set_xlabel(r"upper bound on $W_1(P_k^{(\alpha)}, P_0^{(\alpha)})$")
    ax.set_ylabel("estimated coefficient")
    ax.set_yticks([-1, -0.75, -0.5, -0.25, 0])
    ax.set_ylim(-1.13, 0.13)
    ax.set_axisbelow(True)
    ax.grid(which="major", color="#d9d8d4", linewidth=0.55)
    ax.margins(x=0.035)
    ax.legend(handles=handles, loc="center right", ncol=3, frameon=False,
              fontsize=9.5, handlelength=2.0, handletextpad=0.45, columnspacing=0.9)
    out = ROOT / "figures" / "sim5_combined_bound"
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"), dpi=210)
    plt.close(fig)


if __name__ == "__main__":
    main()
