"""Local, explicitly approved sequential tasks. No shell, no automatic retries."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)

def run(folder, approval):
    folder = Path(folder).resolve()
    spec = load(folder / "task.json")
    digest = hashlib.sha256((folder / "task.json").read_bytes()).hexdigest()
    if approval != digest:
        raise ValueError("Explicit task manifest SHA256 approval required")
    if spec.get("formal_execution") != "LOCKED":
        raise ValueError("Only engineering tasks supported")
    steps = spec["steps"]
    if not steps or len({s["id"] for s in steps}) != len(steps):
        raise ValueError("Unique nonempty steps required")
    for s in steps:
        if not isinstance(s["argv"], list) or not s["argv"] or not all(isinstance(x,str) for x in s["argv"]):
            raise ValueError("argv must be a nonempty string list")
        if not 0 < s["timeout_seconds"] <= 21600:
            raise ValueError("Bounded timeout required")
    lock = folder / "run.lock"
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.close(fd)
    path = folder / "state.json"
    try:
        state = load(path) if path.exists() else {"manifest_sha256":digest,"completed":[]}
        if state["manifest_sha256"] != digest:
            raise ValueError("Manifest changed; use a new task directory")
        if state.get("status") in ("RUNNING","FAILED"):
            raise RuntimeError("Inspect interrupted/failed step before manual recovery")
        if state["completed"] != [s["id"] for s in steps[:len(state["completed"])]]:
            raise ValueError("Invalid completion prefix")
        for s in steps[len(state["completed"]):]:
            state.update(status="RUNNING", next=s["id"], runner_pid=os.getpid(), updated=time.time())
            save(path,state)
            try:
                with (folder / "execution.log").open("ab") as log:
                    log.write(("\nSTEP "+s["id"]+"\n").encode())
                    log.flush()
                    result=subprocess.run(s["argv"],cwd=spec["cwd"],stdout=log,stderr=subprocess.STDOUT,timeout=s["timeout_seconds"],shell=False)
                if result.returncode:
                    raise RuntimeError("exit code "+str(result.returncode))
            except Exception as exc:
                state.update(status="FAILED",error=str(exc),updated=time.time())
                save(path,state)
                raise
            state["completed"].append(s["id"])
            state.update(status="READY",next=None,updated=time.time())
            save(path,state)
        state.update(status="COMPLETE",next=None,updated=time.time())
        save(path,state)
    finally:
        lock.unlink()

if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--approve-sha256",required=True)
    a=p.parse_args()
    run(a.folder,a.approve_sha256)
