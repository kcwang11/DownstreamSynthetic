"""Replay the Housing remedy 3 tuning procedure."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from study import CODE, GROUPS, execute, prepare
import argparse

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=['splines', 'groupsort', 'stopping']+["all"],default="all")
    parser.add_argument("--group",type=int,choices=GROUPS)
    parser.add_argument("--n",type=int,choices=[500,2000,8000])
    args=parser.parse_args()
    groups=GROUPS if args.group is None else [args.group]
    sizes=[500,2000,8000] if args.n is None else [args.n]
    prepare(groups,sizes,[0])
    for stage in (['splines', 'groupsort', 'stopping'] if args.stage=="all" else [args.stage]):
        if stage=="stopping":
            # The stopping comparison uses the winning stage-two network for each response.
            from tuning_path import missing_network_search
            for g in groups:
                if missing_network_search(g):
                    execute(CODE / "tuning_support.py","groupsort","--group",g)
        execute(CODE / "tuning_support.py","groupsort-stopping" if stage=="stopping" else stage,"--group",*groups)

if __name__ == "__main__":
    main()
