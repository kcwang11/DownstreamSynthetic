"""Read-only NHANES preparation/run progress; never starts a job."""
import argparse
import datetime
import json
from pathlib import Path
import time


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--watch',action='store_true');parser.add_argument('--interval',type=float,default=10);args=parser.parse_args()
    root=Path(__file__).resolve().parent/'nhanes_tuned_ddpm_full30_20261124/run_v2'
    while True:
        if (root/'status.json').exists():
            x=json.loads((root/'status.json').read_text());counts=x.get('counts',{});stamp=datetime.datetime.now().strftime('%H:%M:%S')
            line=' | '.join(f"{name} {counts.get(name,0)}/{90 if name=='Z' else 180}" for name in ['means','Z','inputs','response','analysis'])
            print(f"{stamp} | {x['state']} | {line}",flush=True)
            if x.get('error'):print(x['error'],flush=True)
            if (root/'tuning/status.json').exists() and x['state'].startswith('tuning'):print(json.loads((root/'tuning/status.json').read_text()),flush=True)
        else:print('Not prepared; no run has started.',flush=True)
        if not args.watch:break
        time.sleep(max(1,args.interval))


if __name__=='__main__':
    try:main()
    except KeyboardInterrupt:pass
