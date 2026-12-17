"""Download the public NHANES components for the 2007–2018 survey cycles."""

from __future__ import annotations

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from run import component

    component("download")
    raise SystemExit

import time
import urllib.request

from run import logs

CYCLES = list(zip(range(2007, 2018, 2), "EFGHIJ"))
COMPONENTS = ["DEMO", "BMX", "BPX", "HDL", "SMQ", "ALQ", "PAQ"]


def fetch(task):
    year, suffix, component = task
    name = f"{component}_{suffix}"
    url = f"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{name}.xpt"
    path = logs("download") / f"{name}.xpt"
    if path.exists():
        with path.open("rb") as stream:
            if stream.read(13) != b"HEADER RECORD":
                raise ValueError(f"Not XPORT: {path}")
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

    return path


def download():
    for year, suffix in CYCLES:
        for name in COMPONENTS:
            fetch((year, suffix, name))
    return logs("download")
