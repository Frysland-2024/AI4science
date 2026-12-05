"""Assemble source-bound engineering evidence, never an owner authorization."""
from pathlib import Path
import re
import subprocess
import sys
from datetime import datetime, timezone

from phase2380_campaign import source_identity, target_identity
from phase2380_runtime import BACKENDS, ENGINEERING, HERE, SOURCE, STAGE0_SCHEMA, digest, publish, read


def check(arguments, log, *, accept_error=None):
    process=subprocess.run([sys.executable,*arguments],cwd=SOURCE,
        stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors="replace",timeout=480)
    with log.open("x",encoding="utf8") as f:
        f.write(process.stdout)
    if accept_error is None and process.returncode:
        raise RuntimeError(f"regression failed; see {log}")
    if accept_error is not None and (process.returncode==0 or accept_error not in process.stdout):
        raise RuntimeError(f"gate was not exercised; see {log}")
    return process.stdout


def seal(backend):
    source=source_identity(backend)
    target=target_identity()
    root=ENGINEERING/backend/source[:16]
    probe_file=root/"probe.json"
    probe=read(probe_file)
    if (probe["source"]!=source or probe["target"]!=target or probe["backend"]!=backend
            or probe["status"]!="PASS" or probe["formal_epochs"]!=0 or probe["heldout_accessed"] is not False):
        raise RuntimeError("verified bounded probe for this exact source required")
    validation=root/("cpu_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    validation.mkdir(exist_ok=False)
    logs={name:validation/(name+".log") for name in ("pytest","no_approval","holdout_denied","docs_sync","docs_consistency")}
    text=check(["-m","pytest","-q","server_migration/tests"],logs["pytest"])
    passed=re.search(r"(\d+) passed",text)
    if not passed or int(passed[1])<170:
        raise RuntimeError("full regression receipt is incomplete")
    check(["server_migration/phase2380_campaign.py","--run"],logs["no_approval"],
          accept_error="formal launch requires distinct owner approval")
    check(["server_migration/phase2380_campaign.py","--rruff"],logs["holdout_denied"],
          accept_error="unrecognized arguments: --rruff")
    check(["scripts/sync_docs.py","--check"],logs["docs_sync"])
    check(["scripts/check_docs_consistency.py","--root","."],logs["docs_consistency"])
    if source_identity(backend)!=source:
        raise RuntimeError("source changed during CPU checks")
    artifact={"status":"PASS","source":source,"tests_passed":int(passed[1]),
        "formal_denied":True,"heldout_denied":True,
        "logs":{n:{"name":p.relative_to(root).as_posix(),"sha256":digest(p)} for n,p in logs.items()}}
    cpu=validation/"cpu.json";publish(cpu,artifact)
    stage={"schema":STAGE0_SCHEMA,"status":"PASS","source":source,"target":target,"backend":backend,
        "heldout_accessed":False,"formal_epochs":0,"scope":"local bounded engineering only, not launch authorization",
        "evidence":{n:{"name":p.relative_to(root).as_posix(),"sha256":digest(p)}
                  for n,p in {"cpu":cpu,"probe":probe_file}.items()}}
    publish(root/"stage0.json",stage)
    print(str(root/"stage0.json"))


if __name__=="__main__":
    if len(sys.argv)!=2 or sys.argv[1] not in BACKENDS:
        raise SystemExit("usage: phase2380_acceptance.py gpu-native-gen2")
    seal(sys.argv[1])
