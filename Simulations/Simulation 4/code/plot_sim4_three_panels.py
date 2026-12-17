"""Remake the first three panels of the original Simulation 4 figure."""

from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "sim"))
from make_figs import C1, C2, C3, FIG, load, plt


def main():
    data = load("summary.json")["sim4"]
    panels = (("n", r"Real sample size $n$"),
              ("mcal", r"Pilot sample size $m_{\rm cal}$"),
              ("m", r"Final synthetic sample size $m$"))
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.5), sharey=True)
    fig.subplots_adjust(left=0.092, right=0.995, top=0.975, bottom=0.32, wspace=0.14)
    for ax, (sweep, xlabel) in zip(axes, panels):
        results = data[sweep]
        sizes = np.asarray(results["vals"])
        calibrated = results["rmse_cal"]
        ax.loglog(sizes, calibrated, "o-", color=C1, label="Calibrated")
        ax.loglog(sizes, results["rmse_unc"], "s--", color=C2, mfc="none",
                  lw=1.0, label="Uncalibrated")
        if sweep == "n":
            ax.loglog(sizes, results["rmse_real"], "^", color=C3, mfc="none",
                      label=r"Real-data estimate $\widehat{\beta}_n$")
        # Keep the original reference-line height for each sweep.
        reference = 0.7 * calibrated[0] * (sizes / sizes[0])**(-0.5)
        ax.loglog(sizes, reference, ":", color="black", lw=1.1,
                  label=r"Reference slope $-1/2$")
        ax.set_xlabel(xlabel)

    axes[0].set_ylabel(r"RMSE relative to $\beta_0=0.25$")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8,
               handlelength=2.5, columnspacing=1.7, bbox_to_anchor=(0.5, 0.01))
    out = Path(FIG) / "sim4_calibration_three_panels"
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"), dpi=210)
    plt.close(fig)


if __name__ == "__main__":
    main()
