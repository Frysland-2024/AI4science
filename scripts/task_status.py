"""Read local task state without executing anything."""
import argparse
import json
from pathlib import Path
if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    a=p.parse_args()
    folder=a.folder if a.folder.is_absolute() else (Path(__file__).resolve().parents[1]/a.folder)
    for name in ("task.json","state.json"):
        path=folder/name
        if path.exists():
            print(name, json.dumps(json.loads(path.read_text(encoding="utf-8-sig")),indent=2))
    print("lock_present:", (folder/"run.lock").exists())
