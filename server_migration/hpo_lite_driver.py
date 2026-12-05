"""Replay and ledger driver; module has no executable training entry point."""
from hashlib import sha256
from pathlib import Path
import os

from hpo_lite_4x2 import next_stage
from hpo_lite_evidence import append_result, exact_rung_score, read_ledger

def replay(root, source_sha256, guarded_backend, *, max_new_receipts=None):
    """The supplied backend owns budget, authorization, and artifact creation."""
    root=Path(root)
    if max_new_receipts is not None and (type(max_new_receipts) is not int or max_new_receipts<0):
        raise ValueError("invalid receipt cap")
    lock=root/"study.lock"
    ledger=root/"ledger.json"
    with lock.open("x",encoding="ascii") as stream:
        stream.write(str(os.getpid()))
    new=0
    try:
        while True:
            history=read_ledger(ledger,source_sha256)
            plan=next_stage(history)
            if not plan["jobs"] or (max_new_receipts is not None and new>=max_new_receipts):
                return dict(plan,new=new)
            job=plan["jobs"][0]
            result=guarded_backend(job)
            if any(result.get(key)!=job[key] for key in ("candidate","start","target")):
                raise ValueError("backend receipt does not match scheduled job")
            append_result(ledger,source_sha256,result)
            new+=1
    finally:
        lock.unlink()

def run_cpu_fixture(root, *, max_new_receipts=None):
    root=Path(root)
    ids=tuple(f"fixture-{i}" for i in range(6))
    ident=sha256(b"CPU fixture only; not V11 production evidence").hexdigest()
    def fake(job):
        name=f'{job["candidate"]}-{job["target"]}.fixture'
        target=root/name
        payload=repr(job).encode()
        if target.exists():
            if target.read_bytes()!=payload:
                raise ValueError("conflicting fixture artifact")
        else:
            with target.open("xb") as stream:
                stream.write(payload)
        history=[dict(step=job["target"],
                      profiles={p:{"macro_f1":.8} for p in ids})]
        return dict(candidate=job["candidate"],start=job["start"],target=job["target"],
                    score=exact_rung_score(history,job["target"],ids),
                    checkpoint=name,checkpoint_sha256=sha256(payload).hexdigest())
    return replay(root,ident,fake,max_new_receipts=max_new_receipts)
