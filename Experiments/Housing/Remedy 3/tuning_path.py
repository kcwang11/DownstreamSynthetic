from pathlib import Path
import os

def missing_network_search(group):
    root=Path(__file__).resolve().parents[1]
    out=Path(os.environ.get("DOWNSTREAM_BUILD",root/"build"))/"tuning"
    targets=(("income","house_value"),("bmi","waist","hdl"),("sbp",))[group]
    return any(not (out/f"groupsort_{name}_stage2.json").exists() for name in targets)
