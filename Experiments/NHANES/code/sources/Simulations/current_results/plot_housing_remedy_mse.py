"""Plot California Housing coefficient MSE and held-out joint W1 from saved runs."""

import csv
import json
from pathlib import Path

import matplotlib
import numpy as np
from scipy.stats import t

matplotlib.use("Agg")
import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent
RAW = HERE / "run_v1" / "tables" / "coefficient_raw.csv"
W1_CASES = HERE / "housing_w1_5000_20261124" / "run_v1" / "cases"
OUTPUT = HERE.parents[1] / "export figures" / "housing_remedy_mse"
METHODS = {
    "ordinary": "No remedy",
    "conditional": "Remedy 1",
    "calibrated": "Remedy 2",
    "constrained_spline": "Remedy 3\n(spline)",
    "constrained_nn": "Remedy 3\n(NN)",
}
SIZES = (500, 2000, 8000)
REPLICATIONS = 30


def coefficient_mse(raw, dataset, outcome, coordinates):
    errors = {(n, method): {} for n in SIZES for method in METHODS}
    with raw.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            if row["dataset"] != dataset or int(row["outcome"]) != outcome:
                continue
            n, rep = int(row["n"]), int(row["replication"])
            if int(row["m"]) != 20 * n:
                continue
            group = errors[n, row["method"]]
            if rep in group:
                raise ValueError(f"Duplicate {dataset} replication for {n}, {row['method']}, {rep}")
            estimate = np.asarray(json.loads(row["estimate"]))
            target = np.asarray(json.loads(row["target"]))
            if estimate.shape != (coordinates,) or target.shape != (coordinates,):
                raise ValueError(f"Expected {coordinates} coefficients in {dataset} replication {rep}")
            group[rep] = np.mean((estimate - target) ** 2)

    stats = {}
    for key, group in errors.items():
        if group.keys() != set(range(REPLICATIONS)):
            raise ValueError(f"Expected replications 0 through 29 for {key}")
        losses = np.asarray(list(group.values()))
        stats[key] = (losses.mean(), losses.std(ddof=1) / np.sqrt(len(losses)))
    return stats


def housing_mse():
    return coefficient_mse(RAW, "housing", 0, 1)


def housing_heldout_w1():
    stats = {}
    for n in SIZES:
        distances = []
        for rep in range(REPLICATIONS):
            path = W1_CASES / f"g0_n{n}_r{rep}.json"
            case = json.loads(path.read_bytes())
            draws = case["components"]["joint_ddpm"]["test_draws"]
            if (case["n"], case["replication"], case["real_test_records"],
                case["generated_records_per_comparison"], len(draws)) != (n, rep, 5000, 5000, 3):
                raise ValueError(f"Unexpected held-out comparison in {path}")
            distances.append(np.mean(draws))
        stats[n] = (np.mean(distances), np.std(distances, ddof=1) / np.sqrt(len(distances)))
    return stats


def set_plot_style():
    plt.rcParams.update({
        "font.family": "serif", "mathtext.fontset": "cm", "font.size": 10.5,
        "axes.edgecolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#52514e",
        "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
    })


def plot_remedy_panels(ax, ax_w1, stats, heldout):
    x = np.arange(len(METHODS))
    critical = t.ppf(0.975, df=REPLICATIONS - 1)
    dot_style = dict(fmt="o", markersize=4.2, capsize=3.0, elinewidth=1.2, capthick=1.2)
    for n, color, offset in zip(SIZES, ("#2a78d6", "#eb6834", "#1b9d70"), (-0.19, 0, 0.19)):
        means, ses = np.asarray([stats[n, method] for method in METHODS]).T
        ax.errorbar(x + offset, means, yerr=critical * ses, color=color, label=rf"$n={n}$", **dot_style)
        mean_w1, se_w1 = heldout[n]
        ax_w1.errorbar(n, mean_w1, yerr=critical * se_w1, color=color, **dot_style)
    ax.set_xticks(x, METHODS.values())
    ax.set_xlim(-0.5, len(METHODS) - 0.5)
    ax.set_yscale("log")
    ax.set_ylabel(r"MSE of $\widetilde{\beta}$")
    ax_w1.set_xscale("log", base=4)
    ax_w1.set_xticks(SIZES, [str(n) for n in SIZES])
    ax_w1.minorticks_off()
    ax_w1.margins(x=0.18)
    ax_w1.set_xlabel(r"training size $n$")
    ax_w1.set_ylabel(r"held-out $W_1(\widehat{P}_n, P_0)$")
    for axis in (ax, ax_w1):
        axis.set_axisbelow(True)
        axis.grid(axis="y", which="major", color="#d9d8d4", linewidth=0.55)


def main():
    set_plot_style()
    fig, (ax, ax_w1) = plt.subplots(1, 2, figsize=(7.4, 3.5), width_ratios=(3.3, 1),
                                    layout="constrained")
    plot_remedy_panels(ax, ax_w1, housing_mse(), housing_heldout_w1())
    ax.legend(loc="lower right", frameon=False, fontsize=9.5)
    ax_w1.set_ylim(0.30, 0.40)
    ax_w1.set_yticks(np.linspace(0.30, 0.40, 6))
    OUTPUT.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(OUTPUT.with_suffix(".pdf"))
    fig.savefig(OUTPUT.with_suffix(".png"), dpi=210)
    plt.close(fig)


if __name__ == "__main__":
    main()
