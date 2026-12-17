"""Feasibility counts only; no coefficient estimation or model selection.

Candidate: measured BMI/waist with HDL and systolic blood pressure, 2007-2018.
Counts are provisional pending the final published-specification coding audit.
"""
from pathlib import Path
import concurrent.futures
import hashlib
import io
import json
import time
import urllib.request

import numpy as np
import pandas as pd
import psutil

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "public_raw"
CYCLES = list(zip(range(2007, 2018, 2), "EFGHIJ"))
COMPONENTS = ["DEMO", "BMX", "BPX", "HDL", "SMQ", "ALQ", "PAQ"]


def fetch(task):
    year, suffix, component = task
    name = f"{component}_{suffix}"
    url = f"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{name}.xpt"
    path = RAW / f"{name}.xpt"
    if path.exists():
        payload = path.read_bytes()
    else:
        for attempt in range(3):
            try:
                payload = urllib.request.urlopen(url, timeout=45).read()
                if not payload.startswith(b"HEADER RECORD"):
                    raise ValueError(f"Not XPORT: {name}")
                path.write_bytes(payload)
                break
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(1 + attempt)
    frame = pd.read_sas(io.BytesIO(payload), format="xport")
    return (year, component), frame, {
        "name": name, "url": url, "rows": len(frame), "bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def harmonize(d, year):
    out = pd.DataFrame(index=d.index)
    out["age"] = d.RIDAGEYR
    out["sex"] = d.RIAGENDR.where(d.RIAGENDR.isin([1, 2]))
    out["race"] = d.RIDRETH1.where(d.RIDRETH1.isin([1, 2, 3, 4, 5]))
    out["poverty_income_ratio"] = d.INDFMPIR
    out["bmi"] = d.BMXBMI
    out["waist"] = d.BMXWAIST
    out["hdl"] = d.LBDHDD
    out["sbp"] = d[[f"BPXSY{i}" for i in [1, 2, 3]]].where(lambda x: x > 0).mean(axis=1)
    out["smoking"] = np.nan
    out.loc[d.SMQ020.eq(2), "smoking"] = 0
    out.loc[d.SMQ020.eq(1) & d.SMQ040.eq(3), "smoking"] = 1
    out.loc[d.SMQ020.eq(1) & d.SMQ040.isin([1, 2]), "smoking"] = 2
    out["alcohol_current"] = np.nan
    if "ALQ121" in d:
        out.loc[d.ALQ111.eq(2) | d.ALQ121.eq(0), "alcohol_current"] = 0
        out.loc[d.ALQ121.between(1, 10), "alcohol_current"] = 1
    else:
        out.loc[(d.ALQ101.eq(2) & d.ALQ110.eq(2)) | d.ALQ120Q.eq(0), "alcohol_current"] = 0
        out.loc[d.ALQ120Q.between(1, 365), "alcohol_current"] = 1
    # Leisure-time activity, preserving valid questionnaire skips as zero.
    mets = []
    for gate, days, minutes, intensity in [("PAQ650", "PAQ655", "PAD660", 8), ("PAQ665", "PAQ670", "PAD675", 4)]:
        v = pd.Series(np.nan, index=d.index)
        v.loc[d[gate].eq(2)] = 0
        valid = d[gate].eq(1) & d[days].between(1, 7) & d[minutes].between(10, 1439)
        v.loc[valid] = intensity * d.loc[valid, days] * d.loc[valid, minutes]
        mets.append(v)
    out["leisure_met_minutes_week"] = pd.concat(mets, axis=1).sum(axis=1, min_count=2)
    out["cycle"] = year
    out["mec_weight"] = d.WTMEC2YR
    out["pregnant_reported"] = d.RIDEXPRG.eq(1)
    return out


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    resource_start = {"physical_cpu": psutil.cpu_count(logical=False), "logical_cpu": psutil.cpu_count(),
                      "cpu_percent": psutil.cpu_percent(interval=1), "available_ram_bytes": psutil.virtual_memory().available}
    # Four I/O workers, one computational analysis instance; not model-training concurrency.
    frames, manifest = {}, []
    tasks = [(year, suffix, component) for year, suffix in CYCLES for component in COMPONENTS]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for key, frame, meta in pool.map(fetch, tasks):
            frames[key] = frame
            manifest.append(meta)
    counts, all_frames = [], []
    z = ["age", "sex", "race", "poverty_income_ratio", "smoking", "alcohol_current", "leisure_met_minutes_week", "cycle"]
    for year, _ in CYCLES:
        d = frames[year, "DEMO"]
        for component in COMPONENTS[1:]:
            d = d.merge(frames[year, component], on="SEQN", how="left", validate="one_to_one")
        h = harmonize(d, year)
        masks = {}
        masks["examined_age20plus_nonpregnant"] = h.age.ge(20) & h.mec_weight.gt(0) & ~h.pregnant_reported
        masks["measured_bmi_waist_both_outcomes"] = masks["examined_age20plus_nonpregnant"] & h[["bmi", "waist", "hdl", "sbp"]].notna().all(axis=1)
        masks["complete_candidate_z"] = masks["measured_bmi_waist_both_outcomes"] & h[z].notna().all(axis=1)
        masks["complete_candidate_z_bmi18_5to35"] = masks["complete_candidate_z"] & h.bmi.ge(18.5) & h.bmi.lt(35)
        masks["complete_candidate_z_bmi18_5plus"] = masks["complete_candidate_z"] & h.bmi.ge(18.5)
        row = {"cycle": f"{year}-{year+1}", **{k: int(v.sum()) for k, v in masks.items()}}
        counts.append(row)
        all_frames.append(h.loc[masks["complete_candidate_z_bmi18_5to35"]].copy())
    cohort = pd.concat(all_frames, ignore_index=True)
    report = {"status": "feasibility_only_not_frozen_protocol", "resource_start": resource_start,
              "files": manifest, "counts": counts,
              "totals": {k: sum(r[k] for r in counts) for k in counts[0] if k != "cycle"},
              "named_z_dimension": len(z), "named_z": z,
              "candidate_encoded_z_dimension": 1 + 1 + 4 + 1 + 2 + 1 + 1 + 5,
              "bmi_waist_correlation_candidate_cohort": float(cohort[["bmi", "waist"]].corr().iloc[0, 1]),
              "process_peak_rss_bytes": psutil.Process().memory_info().peak_wset,
              "limitations": ["Current alcohol use is an availability screen, not yet the source paper's exact alcohol coding.",
                              "Physical activity coding is modern leisure MET minutes, not yet an exact reproduction of NHANES III activity categories.",
                              "Mean first three valid systolic readings is provisional pending final measurement protocol.",
                              "Only reported pregnancy is excluded; public pregnancy information has age-related availability limitations.",
                              "No coefficient, association direction, or remedy result was computed."]}
    (ROOT / "cohort_feasibility.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ["status", "resource_start", "counts", "totals", "named_z_dimension", "candidate_encoded_z_dimension", "bmi_waist_correlation_candidate_cohort", "process_peak_rss_bytes", "limitations"]}, indent=2))


if __name__ == "__main__":
    main()
