"""Replay the Housing no remedy tuning procedure."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from study import CODE, GROUPS, execute, prepare
import argparse

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage",choices=["all","joint","regression"],default="all")
    args=p.parse_args()
    for stage in (("joint","regression") if args.stage=="all" else (args.stage,)):
        execute(Path(__file__).with_name("tune_housing_pilots.py"),stage)

if __name__ == "__main__":
    main()
