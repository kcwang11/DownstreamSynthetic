"""Identify the numerical packages and binary libraries loaded by a replay interpreter."""
import argparse
import hashlib
from importlib import metadata
import json
from pathlib import Path
import platform
import sys

import numpy
import scipy
import sklearn
import torch
from threadpoolctl import threadpool_info


def record(kind):
    packages = ["numpy","scipy","torch","scikit-learn","pandas","joblib","threadpoolctl"]
    if kind=="cpu":
        packages.extend(["POT","numba","llvmlite","psutil","matplotlib","pillow","fonttools","kiwisolver","contourpy"])
    builds={}
    for path in (Path(sys.prefix)/"conda-meta").glob("*.json"):
        data=json.loads(path.read_bytes())
        builds[data["name"]]=data
    distributions={}
    for name in packages:
        d=metadata.distribution(name)
        installer=(d.read_text("INSTALLER") or "").strip()
        info=dict(version=d.version,installer=installer)
        build=builds.get(name.lower())
        if installer=="conda" and build and build["version"]==d.version:
            info.update(build=build["build"],artifact=build.get("url"),sha256=build.get("sha256"))
        distributions[name]=info
    libraries=[]
    for lib in threadpool_info():
        file=Path(lib["filepath"])
        with file.open("rb") as f:
            libraries.append(dict(library=file.name,api=lib["internal_api"],version=lib["version"],
                                  sha256=hashlib.file_digest(f,"sha256").hexdigest()))
    return dict(python=sys.version,platform=platform.platform(),machine=platform.machine(),torch_runtime=torch.__version__,
                cuda=torch.version.cuda,device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
                distributions=distributions,libraries=libraries)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind",choices=["cpu","cuda"])
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    report=json.dumps(record(args.kind),indent=2)
    if args.output:
        args.output.write_text(report+"\n",encoding="utf8")
    else:
        print(report)

