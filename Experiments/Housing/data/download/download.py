"""Fetch or reuse the California Housing dataset using scikit-learn."""

from __future__ import annotations

import sys
from pathlib import Path

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from run import component

    component("download")
    raise SystemExit

from sklearn.datasets import fetch_california_housing

from run import logs, write


def download():
    folder = logs("download")
    frame = fetch_california_housing(data_home=str(folder), as_frame=True).frame
    if len(frame) != 20640:
        raise ValueError("Expected 20,640 census block groups.")
    write(folder / "download.json", dict(rows=len(frame), columns=list(frame.columns)))
    return frame
