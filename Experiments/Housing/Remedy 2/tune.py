"""Replay the Housing remedy 2 tuning procedure."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from study import CODE, GROUPS, execute, prepare
import argparse

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit-shared",action="store_true",help="Rerun the joint generator and regression tuning.")
    args=parser.parse_args()
    print("Calibration used b=0 and an independent pilot of size m. It had no separate hyperparameter search.")
    if args.refit_shared:
        execute(ROOT / "No remedy/tune.py")

if __name__ == "__main__":
    main()
