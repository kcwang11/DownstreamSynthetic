"""Plot NHANES coefficient MSE and held-out joint W1 from the selected replications."""

import json
from pathlib import Path
from shutil import copyfile

import numpy as np

from .plot_housing_remedy_mse import (
    REPLICATIONS, SIZES, coefficient_mse, plot_remedy_panels, plt, set_plot_style,
)


HERE = Path(__file__).resolve().parent
RAW = HERE / "nhanes_balanced_ddpm_full30_20261124/run_v1/tables/coefficient_raw.csv"
W1_CASES = HERE / "nhanes_w1_4000_20261124/run_v1/cases"
PROJECT = HERE.parents[1]
OUTCOMES = (("hdl", "HDL cholesterol"), ("sbp", "Systolic blood pressure"))


def nhanes_heldout_w1(outcome, group):
    stats = {}
    for n in SIZES:
        per_fit = []
        for rep in range(REPLICATIONS):
            path = W1_CASES / f"g{group}_n{n}_r{rep}.json"
            case = json.loads(path.read_bytes())
            draws = case["components"]["joint_ddpm"]["test_draws"]
            if (case["outcome"], case["n"], case["replication"], case["test_records"],
                case["generated_records_per_comparison"], len(draws)) != (outcome, n, rep, 4000, 4000, 3):
                raise ValueError(f"Unexpected held-out comparison in {path}")
            per_fit.append(np.mean(draws))
        stats[n] = (np.mean(per_fit), np.std(per_fit, ddof=1) / np.sqrt(len(per_fit)))
    return stats


def main():
    set_plot_style()
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.9), width_ratios=(3.3, 1),
                             sharey="col", layout="constrained")
    for idx, (outcome, title) in enumerate(OUTCOMES):
        ax, ax_w1 = axes[idx]
        stats = coefficient_mse(RAW, "nhanes", idx, coordinates=2)
        heldout = nhanes_heldout_w1(outcome, group=idx + 1)
        plot_remedy_panels(ax, ax_w1, stats, heldout)
        ax.set_title(title, loc="left", fontsize=11, pad=8)
    axes[0, 0].legend(loc="lower right", bbox_to_anchor=(1, 1.005), ncol=3,
                      frameon=False, fontsize=9, handlelength=1.1, columnspacing=0.9)
    axes[0, 1].set_ylim(1.54, 1.65)
    axes[0, 1].set_yticks(np.arange(1.54, 1.65, 0.02))
    out = PROJECT / "export figures" / "nhanes_remedy_mse"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"), dpi=210)
    plt.close(fig)
    copyfile(out.with_suffix(".pdf"), PROJECT / "figures" / "nhanes_remedy_mse.pdf")


if __name__ == "__main__":
    main()
