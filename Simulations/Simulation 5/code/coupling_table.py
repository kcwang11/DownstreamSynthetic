"""Write the five rows of the Simulation 5 appendix table from the coupling calculations."""
import csv
import json
from pathlib import Path

TABLE = r"""\begin{table}[!ht]
\centering\small
\begin{tabular}{@{}rrrrr@{}}
\toprule
& \multicolumn{4}{c}{$W_1$ coupling upper bound}\\
\cmidrule(lr){2-5}
Frequency $k$ & $\alpha=1/4$ & $\alpha=1/2$ & $\alpha=1$ & $\alpha=2$\\
\midrule
@ROWS@
\bottomrule
\end{tabular}
\caption{Costs of the explicit coupling between each synthetic population and its real-population limit.}
\label{tab:sim5-coupling}
\end{table}"""


def main():
    work=Path.cwd()
    values=json.loads((work/"results/sim5/summary.json").read_bytes())
    bounds={(r["frequency"],r["alpha"]):r["w1_coupling_bound"] for r in values}
    alphas=(0.25,0.5,1,2)
    rows=[[str(k),*[format(bounds[k,a],".7f") for a in alphas]] for k in (1,8,64,512,4096)]
    with (work/"results/sim5/coupling_table.csv").open("w",newline="") as stream:
        w=csv.writer(stream)
        w.writerow(["frequency","alpha=1/4","alpha=1/2","alpha=1","alpha=2"])
        w.writerows(rows)
    lines=[" & ".join(row)+'\\\\' for row in rows]
    (work/"results/sim5/coupling_table.tex").write_text(TABLE.replace("@ROWS@",chr(10).join(lines))+chr(10),encoding="utf-8")

if __name__=="__main__":
    main()
