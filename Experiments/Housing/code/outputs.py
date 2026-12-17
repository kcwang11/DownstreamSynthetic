"""Write the application figure or verify the printed appendix table."""
import argparse
import csv
import json
from pathlib import Path
import re
import sys

from real_data import BUILD, DATASET, GROUPS, RECORDS, ROOT, read
from reporting import recorded_appendix


def table(fresh):
    if fresh:
        with (BUILD / "appendix_diagnostics.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
    else:
        rows = recorded_appendix()
    by_key = {(row["family"], int(row["group"]), int(row["n"])): row for row in rows}
    tex = re.sub(r"(?<!\\)%[^\n]*", "", (ROOT / "paper/appendix.tex").read_text(encoding="utf-8"))
    label = r"\label{tab:memorization-observed-" + DATASET + "}"
    block, = [t for t in re.findall(r"\\begin\{table\}.*?\\end\{table\}", tex, re.S) if label in t]
    expected = [[c.strip().replace("$","").replace("{,}",",") for c in line.strip().removesuffix("\\\\").split("&")]
                for line in block.splitlines() if re.match(r"^\s*(500|2000|8000)\s*&", line)]
    actual = []
    for family in ("joint_ddpm", "conditional"):
        for g in GROUPS:
            for n in (500,2000,8000):
                r = by_key[family, g, n]
                actual.append([str(n), *[format(float(r[k]),".4f") for k in ("train_mse","test_mse","train_w1","test_w1")],
                               format(float(r["ct"]),".3f"), f"{int(r['tolerance_matches'])}/{int(r['generated_records']):,}"])
    if actual != expected:
        raise ValueError("The computed diagnostic rows differ from the paper.")
    print(f"Matched all {len(actual)} appendix rows.")


def figure(fresh):
    import importlib
    sys.path.insert(0,str(ROOT / "code/sources"))
    plot = importlib.import_module("Simulations.current_results.plot_" + DATASET + "_remedy_mse")
    plot.RAW = (BUILD if fresh else RECORDS) / "coefficients.csv"
    measured = read(BUILD / (DATASET+"_transport.json") if fresh else RECORDS / "transport" / (DATASET+".json"))
    folder = BUILD.parent / ("fresh_plot" if fresh else "recorded_plot")
    folder.mkdir(exist_ok=True,parents=True)
    plot.W1_CASES = folder / "cases"
    plot.W1_CASES.mkdir(exist_ok=True)
    for row in measured:
        (plot.W1_CASES / f"g{row.get('g',0)}_n{row['n']}_r{row['replication']}.json").write_text(json.dumps(row))
    if DATASET == "housing":
        plot.OUTPUT = BUILD.parent / "housing_remedy_mse"
    else:
        plot.PROJECT = folder
        (folder/"figures").mkdir(exist_ok=True)
    plot.main()
    if DATASET == "nhanes":
        import shutil
        for ext in ("pdf", "png"):
            shutil.copyfile(folder/"export figures"/("nhanes_remedy_mse."+ext), BUILD.parent/("nhanes_remedy_mse."+ext))
    print(BUILD.parent / (DATASET+"_remedy_mse.pdf"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("figure","tables"))
    p.add_argument("--from-runs",action="store_true")
    args = p.parse_args()
    (figure if args.stage == "figure" else table)(args.from_runs)

