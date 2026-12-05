"""Seal current-code Stage 0 from bounded GPU and CPU evidence only."""
from pathlib import Path
import re
import math
import subprocess
import sys
import shutil
from datetime import datetime, timezone

from phase2380_campaign import HISTORICAL_RECEIPT, source_commit, source_identity, target_identity
from phase2_paired_plan import budget_hours
from phase2380_runtime import BACKENDS, ENGINEERING, HERE, SOURCE, STAGE0_SCHEMA, digest, publish, read

def check(arguments, log, *, accept_error=None, executable=None):
    process=subprocess.run([executable or sys.executable,*arguments],cwd=SOURCE,
        stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors="replace",timeout=900)
    with log.open("x",encoding="utf8") as f:
        f.write(process.stdout)
    if accept_error is None and process.returncode:
        raise RuntimeError(f"regression failed; see {log}")
    if accept_error is not None and (process.returncode==0 or accept_error not in process.stdout):
        raise RuntimeError(f"gate was not exercised; see {log}")
    return process.stdout

def latest_probe(backend,source):
    base=ENGINEERING/backend/source[:16]/"attempts"
    candidates=sorted(base.glob("*/probe.json"),key=lambda p:p.stat().st_mtime,reverse=True)
    for path in candidates:
        row=read(path)
        if row.get("source")==source and row.get("status")=="PASS":
            return path
    raise RuntimeError("no successful bounded probe for the exact current source")

def seal(backend, probe_path=None):
    source=source_identity(backend)
    commit=source_commit()
    target=target_identity()
    probe_file=Path(probe_path).resolve(strict=True) if probe_path else latest_probe(backend,source)
    root=probe_file.parent
    probe=read(probe_file)
    if (probe.get("source")!=source or probe.get("source_commit")!=commit or probe.get("target")!=target
            or probe.get("backend")!=backend or probe.get("status")!="PASS"
            or probe.get("formal_epochs")!=0 or probe.get("heldout_accessed") is not False):
        raise RuntimeError("verified bounded probe for this exact source commit and target required")
    full_file=root/"full_validation.json"
    rate_file=root/"erm_throughput.json"
    full=read(full_file);rate=read(rate_file)
    if (full.get("source")!=source or full.get("both_arms")!=["js","erm"]
            or full.get("parents_per_profile")!=23245 or len(full.get("profiles",[]))!=6
            or full.get("views_per_parent")!=2 or full.get("metrics_discarded") is not True
            or rate.get("source")!=source or rate.get("optimizer_updates")!=256
            or rate.get("arm")!="erm" or rate.get("formal_epochs")!=0):
        raise RuntimeError("complete full Validation or measured ERM evidence missing")
    validation=root/("cpu_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    validation.mkdir(exist_ok=False)
    logs={name:validation/(name+".log") for name in
          ("pytest","no_approval","holdout_denied","legacy_run_denied","legacy_final_denied","docs_sync","docs_consistency","daily_schedule","schedule_preview")}
    text=check(["-m","pytest","-q","server_migration/tests"],logs["pytest"])
    passed=re.search(r"(\d+) passed",text)
    if not passed or int(passed[1])<170:
        raise RuntimeError("full regression receipt is incomplete")
    check(["server_migration/phase2380_campaign.py","--run"],logs["no_approval"],
          accept_error="formal launch requires distinct owner approval")
    check(["server_migration/phase2380_campaign.py","--rruff"],logs["holdout_denied"],
          accept_error="unrecognized arguments: --rruff")
    for mode,name in (("run","legacy_run_denied"),("final","legacy_final_denied")):
        check(["server_migration/one_click_v11.py","--mode",mode],logs[name],
              accept_error="BLOCKED: the legacy V11 launcher")
    check(["scripts/sync_docs.py","--check"],logs["docs_sync"])
    check(["scripts/check_docs_consistency.py","--root","."],logs["docs_consistency"])
    schedule=check(["-NoProfile","-ExecutionPolicy","Bypass","-File",
                    "server_migration/register_v11_paired380_daily.ps1","-Mode","Status"],logs["daily_schedule"], executable="powershell.exe")
    if "NOT_INSTALLED: AI4science-V11-Paired380" not in schedule:
        raise RuntimeError("formal daily schedule must remain uninstalled before owner start approval")
    preview=check(["-NoProfile","-ExecutionPolicy","Bypass","-File",
                   "server_migration/register_v11_paired380_daily.ps1","-Mode","Preview"],logs["schedule_preview"], executable="powershell.exe")
    if "PREVIEW_ONLY_NOT_INSTALLED" not in preview:
        raise RuntimeError("daily task construction was not verified without registration")
    if source_identity(backend)!=source or source_commit()!=commit:
        raise RuntimeError("source commit changed during CPU checks")
    artifact={"status":"PASS","source":source,"source_commit":commit,"target":target,"backend":backend,
        "tests_passed":int(passed[1]),"formal_denied":True,"heldout_denied":True,
        "logs":{n:{"name":p.relative_to(root).as_posix(),"sha256":digest(p)} for n,p in logs.items()}}
    cpu=validation/"cpu.json";publish(cpu,artifact)
    historical_copy=root/"gen2_historical_receipt.json"
    if historical_copy.exists():
        if digest(historical_copy)!=digest(HISTORICAL_RECEIPT):
            raise RuntimeError("historical Gen 2 receipt copy conflicts with existing evidence")
    else:
        shutil.copyfile(HISTORICAL_RECEIPT,historical_copy)
    historical=read(HISTORICAL_RECEIPT)
    checks=historical["checks"]
    js_rate=min(checks[f"full_epoch_A{i}"]["train_rate_conservative"] for i in range(4))
    historic_val_rate=min(checks[f"full_epoch_A{i}"]["validation_rate"] for i in range(4))
    seconds=full["elapsed_seconds_by_arm"]
    if (set(seconds)!={"js","erm"} or any(type(x) not in (int,float) or not math.isfinite(x) or x<=0 for x in seconds.values())):
        raise ValueError("current-code complete Validation runtime is missing")
    current_val_rate=full["parents_per_profile"]*len(full["profiles"])/max(seconds.values())
    val_rate=min(historic_val_rate,current_val_rate)
    measured_erm=read(rate_file)
    runtime_estimate={
        "schema":"v11-paired380-runtime-estimate-v1",
        "historical_gen2_receipt_sha256":digest(historical_copy),
        "js_conservative_parents_per_second":js_rate,
        "erm_measured_parents_per_second":measured_erm["parents_per_second"],
        "validation_profile_parent_pairs_per_second":val_rate,
        "historical_validation_profile_parent_pairs_per_second":historic_val_rate,
        "current_validation_profile_parent_pairs_per_second":current_val_rate,
        "base_380":budget_hours(js_rate,val_rate,erm_rate=measured_erm["parents_per_second"]),
    }
    checkpoint_files={
        "js_checkpoint":root/"js/trials/gpu_micro_smoke/last.pt",
        "erm_checkpoint":root/"erm/trials/gpu_micro_smoke/last.pt",
        "erm_rate_checkpoint":root/"erm_rate_probe/trials/gpu_micro_smoke/last.pt",
        "erm_rate_result":root/"erm_rate_probe/trials/gpu_micro_smoke/result_step_256.json",
        "historical_gen2_receipt":historical_copy,
    }
    receipt_files={"probe":probe_file,"full_validation":full_file,"erm_throughput":rate_file,"cpu":cpu}|checkpoint_files
    stage={"schema":STAGE0_SCHEMA,"status":"PASS","source":source,"source_commit":commit,
        "target":target,"backend":backend,"heldout_accessed":False,"formal_epochs":0,
        "scope":"local bounded engineering only, not launch authorization",
        "runtime_estimate":runtime_estimate,
        "evidence":{n:{"name":p.resolve().relative_to(root.resolve()).as_posix(),"sha256":digest(p)}
            for n,p in receipt_files.items()}}
    publish(root/"stage0.json",stage)
    print(str(root/"stage0.json"))

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("backend",choices=BACKENDS)
    parser.add_argument("--probe",type=Path)
    args=parser.parse_args()
    seal(args.backend,args.probe)
