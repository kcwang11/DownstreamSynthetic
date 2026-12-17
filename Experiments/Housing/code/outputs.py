"""Write the application figure or check the diagnostic results."""
import argparse
import csv
import json
from pathlib import Path
import sys

from real_data import BUILD, DATASET, DESIGN, RECORDS, ROOT, read
from reporting import recorded_appendix


def table(fresh):
    if fresh:
        with (BUILD / "appendix_diagnostics.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
    else:
        rows = recorded_appendix()
    with (DESIGN / "expected_diagnostics.csv").open(newline="") as f:
        expected = list(csv.DictReader(f))

    def key(row):
        return row["family"], int(row["group"]), int(row["n"])

    by_key = {key(row): row for row in rows}
    if len(rows) != len(expected) or set(by_key) != {key(row) for row in expected}:
        raise ValueError("Unexpected diagnostic groups or sample sizes.")
    for reference in expected:
        actual = by_key[key(reference)]
        for field in ("train_mse", "test_mse", "train_w1", "test_w1", "ct"):
            precision = 3 if field == "ct" else 4
            if format(float(actual[field]), f".{precision}f") != reference[field]:
                raise ValueError(f"Diagnostic mismatch for {key(reference)}: {field}")
        for field in ("tolerance_matches", "generated_records"):
            if int(actual[field]) != int(reference[field]):
                raise ValueError(f"Diagnostic mismatch for {key(reference)}: {field}")
    print(f"Matched all {len(rows)} diagnostic rows.")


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

