"""Current five-method tables: observed data, real-sample targets, GroupSort NN."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
SIM = ROOT.parent
RUN = ROOT / "run_v1"
REVISION = SIM / "observed_revision/run_v1"
ORIGINAL = SIM / "groupsort_full/results"
METHODS = ["ordinary", "conditional", "calibrated", "constrained_spline", "constrained_nn"]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def csv_rows(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def statistics(values):
    q = np.asarray(values, dtype=float)
    assert len(q) == 30 and np.isfinite(q).all()
    rms = float(np.sqrt(q.mean()))
    jack = np.sqrt((q.sum() - q) / (len(q) - 1))
    se = float(np.sqrt((len(q) - 1) / len(q) * np.sum((jack - jack.mean()) ** 2)))
    return rms, se


def table(dataset, rows):
    result = [r"\begin{table}[!h]", r"\centering", r"\renewcommand{\arraystretch}{1.15}",
              r"\begin{tabular}{|r|r|rrr|rr|}", r"\hline",
              r"$n$ & Empirical $W_1$ & No remedy & Remedy 1 & Remedy 2",
              r"& \multicolumn{2}{c|}{Remedy 3}\\", r"\cline{6-7}",
              r" & & & & & Spline & Constrained NN\\", r"\hline"]
    for row in rows:
        if dataset == "nhanes" and row["n"] == 500:
            result += [r"\multicolumn{7}{|c|}{" + ("HDL cholesterol" if row["outcome"] == 0 else "Systolic blood pressure") + r"}\\", r"\hline"]
        values = [f'{row["joint_w1"]:.4f}'] + [f'{row[m+"_rms_difference"]:.4f}' for m in METHODS]
        best = 1 + min(range(len(METHODS)), key=lambda i: row[METHODS[i] + "_rms_difference"])
        values[best] = r"\bf{" + values[best] + "}"
        errors = [f'({row["joint_w1_mcse"]:.4f})'] + [f'({row[m+"_mcse"]:.4f})' for m in METHODS]
        result += [str(row["n"]) + " & " + " & ".join(values) + r"\\",
                   " & " + " & ".join(errors) + r"\\", r"\hline"]
    if dataset == "nhanes":
        caption = r"NHANES, 30 replications at each training size $n$. Empirical $W_1$ compares 4,000 generated and 4,000 held-out real observations. Coefficient columns give RMS differences from $\widehat\beta_n$ over replications and both coefficient coordinates at $m=20n$, using No remedy, conditional generation (R1), calibration (R2), and constrained spline or neural regression (R3). standard errors appear in parentheses."
    else:
        caption = r"California Housing, 30 replications at each training size $n$. Empirical $W_1$ compares 5,000 generated and 5,000 held-out real observations. Coefficient columns give RMS differences from $\widehat\beta_n$ at $m=20n$, using No remedy, conditional generation (R1), calibration (R2), and constrained spline or neural regression (R3). standard errors appear in parentheses."
    result += [r"\end{tabular}", r"\caption{" + caption + "}", r"\label{tab:" + dataset + r"-observed}", r"\end{table}"]
    return "\n".join(result) + "\n"


def main(output_directory=None, conditional_override_path=None):
    root = Path(output_directory) if output_directory is not None else RUN / "tables"
    root.mkdir(exist_ok=True, parents=True)
    cells = [r for r in read(REVISION / "coefficient_cells.json") if r["m"] == 20 * r["n"]]
    assert len(cells) == 270
    conditional_path = ROOT/"conditional_revision/run_v1/result_overrides.json"
    corrected = ROOT/"autoregressive_revision/run_v1/result_overrides.json"
    if corrected.exists(): conditional_path = corrected
    conditional_structure = ROOT/"conditional_structure_revision/run_v1/result_overrides.json"
    if conditional_structure.exists(): conditional_path = conditional_structure
    active_path = ROOT / "current_remedy1_manifest.json"
    active = read(active_path) if active_path.exists() else None
    if active is not None:
        conditional_path = Path(active["result_overrides"])
        assert hashlib.sha256(conditional_path.read_bytes()).hexdigest() == active["result_overrides_sha256"]
    if conditional_override_path is not None:
        conditional_path = Path(conditional_override_path)
    conditional = read(conditional_path) if conditional_path.exists() else {}
    if active is not None or conditional_override_path is not None:
        assert len(conditional) == 270
        for value in conditional.values():
            assert hashlib.sha256(Path(value["source"]).read_bytes()).hexdigest() == value["sha256"]
    raw, groups, sources = [], defaultdict(list), {}
    for row in cells:
        dataset, outcome, n, rep = [row[k] for k in ["dataset", "outcome", "n", "replication"]]
        changed = dataset == "nhanes" and n in [500, 2000]
        source = (RUN if changed else ORIGINAL) / "cells" / f'{dataset}_o{outcome}_n{n}_r{rep}_m{20*n}.json'
        assert source.exists(), f"GroupSort is not complete: {source}"
        neural = read(source)
        np.testing.assert_array_equal(neural["target_beta"], row["target_beta"])
        assert neural["release_sha256"] == row["release_sha256"]
        sources[str(source)] = hashlib.sha256(source.read_bytes()).hexdigest()
        estimates = dict(row["estimates"], constrained_nn=neural["estimate"])
        conditional_key = f'{dataset}_o{outcome}_n{n}_r{rep}_m{20*n}'
        replacement = conditional.get(conditional_key)
        if replacement is not None:
            np.testing.assert_array_equal(replacement["target_beta"], row["target_beta"])
            estimates["conditional"] = replacement["estimate"]
        for method, estimate in estimates.items():
            q = float(np.mean((np.asarray(estimate) - row["target_beta"]) ** 2))
            groups[dataset, outcome, n, method].append(q)
            raw.append(dict(dataset=dataset, outcome=outcome, n=n, replication=rep, m=20*n,
                            method=method, estimate=json.dumps(estimate), target=json.dumps(row["target_beta"]),
                            mean_squared_coordinate_error=q,
                            neural_implementation="GroupSort" if method == "constrained_nn" else "",
                            reused=((replacement is None) if method == "conditional" else not changed if method == "constrained_nn" else row["reused"])))
    fidelity = {(r["dataset"], int(r["outcome"]), int(r["n"])): r
                for r in csv_rows(REVISION / "tables/main_results.csv")}
    rows = []
    for dataset, outcome, n in sorted({k[:3] for k in groups}):
        f = fidelity[dataset, outcome, n]
        row = dict(dataset=dataset, outcome=outcome, n=n, m=20*n, replications=30,
                   joint_w1=float(f["joint_w1"]), joint_w1_mcse=float(f["joint_w1_mcse"]))
        for method in METHODS:
            rms, mcse = statistics(groups[dataset, outcome, n, method])
            row[method + "_rms_difference"] = rms
            row[method + "_mcse"] = mcse
        rows.append(row)
    write_csv(root / "main_results.csv", rows)
    write_csv(root / "coefficient_raw.csv", raw)
    for dataset in ["housing", "nhanes"]:
        (root / f"{dataset}_observed.tex").write_text(table(dataset, [r for r in rows if r["dataset"] == dataset]), encoding="utf-8")
    source_report = root.parent / "report_sources.json" if output_directory is not None else RUN / "report_sources.json"
    source_report.write_text(json.dumps(dict(groupSort=sources, conditional_override_source=str(conditional_path) if conditional else None,
        conditional_overrides=len(conditional), active_conditional_manifest=str(active_path) if active is not None else None,
        uncertainty="Leave-one-replication-out jackknife; matches the working draft", rows=len(rows), method_records=len(raw)), indent=2) + "\n", encoding="utf-8")
    print(json.dumps(dict(status="tables_written", rows=len(rows), method_records=len(raw))))


if __name__ == "__main__":
    main()
