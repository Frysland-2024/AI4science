"""Read local task state without executing anything."""
import argparse
import json
from pathlib import Path
if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    a=p.parse_args()
    for name in ("task.json","state.json"):
        path=a.folder/name
        if path.exists():
            print(name, json.dumps(json.loads(path.read_text(encoding="utf-8-sig")),indent=2))
    print("lock_present:", (a.folder/"run.lock").exists())
