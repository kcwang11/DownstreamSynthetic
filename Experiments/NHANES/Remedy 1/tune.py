"""Replay the NHANES remedy 1 tuning procedure."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from study import CODE, GROUPS, execute, prepare
import argparse

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=['boosting', 'diffusion', 'pilot']+["all"],default="all")
    parser.add_argument("--group",type=int,choices=GROUPS)
    parser.add_argument("--n",type=int,choices=[500,2000,8000])
    args=parser.parse_args()
    groups=GROUPS if args.group is None else [args.group]
    sizes=[500,2000,8000] if args.n is None else [args.n]
    prepare(groups,sizes,[0])
    for stage in (['boosting', 'diffusion', 'pilot'] if args.stage=="all" else [args.stage]):
        if stage=="boosting":
            execute(CODE / "tuning_support.py",stage,"--group",*groups,"--n",*sizes)
        elif stage=="diffusion":
            for g in groups:
                for n in sizes:
                    execute(Path(__file__).with_name("tune_conditional.py"),"search",g,n)
        else:
            prepare(GROUPS,[500,2000,8000],range(2))
            execute(Path(__file__).with_name("tune_nhanes_pilot.py"),"all")

if __name__ == "__main__":
    main()
