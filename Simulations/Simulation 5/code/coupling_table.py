"""Save the Simulation 5 coupling bounds as CSV."""
import csv
import json
from pathlib import Path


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


if __name__ == "__main__":
    main()
