"""Local-only gate and protocol for the V11 380-epoch engineering candidate."""
from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import socket
import subprocess
from tempfile import NamedTemporaryFile

from phase2_paired_plan import load_plan, paired_should_stop
from hpo_lite_night_budget import POLICY

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent
def repository_home(source):
    source = Path(source).resolve()
    common = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "--path-format=absolute", "--git-common-dir"],
        text=True, encoding="utf-8"
    ).strip()
    return Path(common).resolve(strict=True).parent


HOME = repository_home(SOURCE)
DATA = HOME / "xrd_robustness/data/merged_154975_v11/training_records.v1.jsonl"
PACK = HOME / "_local/gpu_native_train_full_pack_20261205"
PANEL = HOME / "server_runs/v11_a0_js_optuna/validation_panels_v11"
STUDY = HOME / "_local/v11_paired380_formal_study"
ENGINEERING = HOME / "_local/v11_paired380_engineering"
STEPS = 6780
BACKENDS = ("gpu-native-gen2", "gpu-native")
PEAK_MANIFEST = DATA.parent / "train/manifests/peak_cache_manifest.v7.reflection.csv"
FROZEN_PEAK_MANIFEST = "0903dbd19f3f0837aa6e0b78b0c03b3698bf291325e72a884383e2321d69037e"
FROZEN_MANIFEST = "7f169d555de18b4dd811e18a67196acee317733864a1232fa719a861104333dd"
FROZEN_PANEL_FILE = "2daad084b19d4a1219c6ad5f0f5a90ac3a004942d1936038f2c2dfdc0cd6e482"
FROZEN_PANEL_CANONICAL = "e6c1d1b8e86b972736f962e82d17e6ba69d042f200de23f818fa4bf61d671675"
STAGE0_SCHEMA = "v11-paired380-stage0-v1"
APPROVAL_SCHEMA = "v11-paired380-local-owner-launch-v1"
SHA = re.compile("[a-f0-9]{64}")
ARMS = ("js", "erm")


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def canonical(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def publish(path, record):
    """Create immutable receipts, without overwriting a prior decision."""
    path = Path(path)
    if path.is_symlink():
        raise ValueError("receipt must not be a symlink")
    if path.exists():
        if read(path) != record:
            raise ValueError(f"refuse to replace receipt: {path.name}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    part = None
    try:
        with NamedTemporaryFile(dir=path.parent, suffix=".partial", delete=False) as f:
            part = Path(f.name)
            f.write((json.dumps(record, indent=2, sort_keys=True, allow_nan=False)+chr(10)).encode())
            f.flush()
            os.fsync(f.fileno())
        os.link(part, path)
    finally:
        if part:
            part.unlink(missing_ok=True)


def tensor_digest(values):
    h = hashlib.sha256()
    for value in values:
        if hasattr(value, "detach"):
            value = value.detach().cpu().contiguous().numpy()
        elif not value.flags.c_contiguous:
            value = value.copy(order="C")
        h.update(repr((tuple(value.shape), str(value.dtype))).encode())
        h.update(memoryview(value).cast("B"))
    return h.hexdigest()


def record_pair_identity(path, h):
    publish(path, {"sha256": h})


def pair_plan(js, erm):
    """Select the next common exposure; recover when one arm finished first."""
    bounds = set(range(10, 101, 10))
    for h in (js, erm):
        if any(type(k) is not int or k not in bounds for k in h):
            raise ValueError("invalid completed exposure")
        if h and set(h) != set(range(10, max(h)+1, 10)):
            raise ValueError("missing exact paired-rung results")
    a, b = max(js, default=0), max(erm, default=0)
    if abs(a-b) not in (0, 10):
        raise ValueError("one arm exceeded one common-validation interval")
    if a != b:
        return {"arm": "js" if a<b else "erm", "target": max(a,b)}
    if a and paired_should_stop(js, erm):
        return {"arm": None, "target": a}
    if a>=100:
        raise ValueError("beyond paired cap")
    return {"arm": "js", "target": a+10}


def _artifact_path(root, item):
    rel = Path(item["name"])
    p = (root/rel).resolve(strict=True)
    if rel.is_absolute() or rel.drive or ".." in rel.parts or not p.is_relative_to(root) or digest(p)!=item["sha256"]:
        raise ValueError("receipt artifact outside bounds or changed")
    return p


def _artifact(root,item):
    return read(_artifact_path(root,item))


def verify_gate(approval, stage0, *, source, target, backend, source_commit=None):
    """Require distinct post-engineering authorization; cannot generate it."""
    if backend not in BACKENDS or not SHA.fullmatch(source):
        raise ValueError("invalid native source or backend")
    stage0 = Path(stage0).resolve(strict=True)
    stage = read(stage0)
    if (stage.get("schema")!=STAGE0_SCHEMA or stage.get("status")!="PASS" or stage.get("source")!=source
            or not isinstance(stage.get("source_commit"),str) or not re.fullmatch(r"[0-9a-f]{40}",stage["source_commit"])
            or stage.get("target")!=target or stage.get("backend")!=backend
            or source_commit is not None and stage.get("source_commit")!=source_commit
            or stage.get("heldout_accessed") is not False or stage.get("formal_epochs")!=0):
        raise ValueError("new source-bound Stage 0 required; historical 480 receipts are invalid")
    entries=stage["evidence"]
    required_entries={"probe","full_validation","erm_throughput","cpu","js_checkpoint","erm_checkpoint",
        "erm_rate_checkpoint","erm_rate_result","historical_gen2_receipt"}
    if set(entries)!=required_entries:
        raise ValueError("Stage 0 must bind checkpoints, throughput, historical Gen 2 and CPU evidence")
    probe=_artifact(stage0.parent,entries["probe"])
    cpu=_artifact(stage0.parent,entries["cpu"])
    js_checkpoint=_artifact_path(stage0.parent,entries["js_checkpoint"])
    erm_checkpoint=_artifact_path(stage0.parent,entries["erm_checkpoint"])
    rate_checkpoint=_artifact_path(stage0.parent,entries["erm_rate_checkpoint"])
    rate_result_path=_artifact_path(stage0.parent,entries["erm_rate_result"])
    historical_path=_artifact_path(stage0.parent,entries["historical_gen2_receipt"])
    rate_result=read(rate_result_path)
    historical=read(historical_path)
    if (probe.get("source")!=source or probe.get("target")!=target or probe.get("backend")!=backend
            or probe.get("status")!="PASS" or probe.get("paired_steps")!=[4,8]
            or probe.get("initialization_match") is not True or probe.get("view_stream_match") is not True
            or probe.get("resume_exact") is not True or probe.get("full_inputs_verified") is not True
            or probe.get("source_commit")!=stage.get("source_commit")
            or probe.get("full_validation_sha256")!=entries["full_validation"]["sha256"]
            or probe.get("erm_throughput_sha256")!=entries["erm_throughput"]["sha256"]
            or probe.get("heldout_accessed") is not False
            or digest(js_checkpoint)!=probe.get("arm_checkpoint_sha256",{}).get("js")
            or digest(erm_checkpoint)!=probe.get("arm_checkpoint_sha256",{}).get("erm")
            or cpu.get("source")!=source or cpu.get("source_commit")!=stage.get("source_commit")
            or cpu.get("status")!="PASS" or cpu.get("formal_denied") is not True
            or cpu.get("heldout_denied") is not True):
        raise ValueError("incomplete or non-source-bound engineering evidence")
    full= _artifact(stage0.parent,entries["full_validation"])
    throughput= _artifact(stage0.parent,entries["erm_throughput"])
    if (full.get("source")!=source or full.get("status")!="PASS" or full.get("parents_per_profile")!=23245
            or full.get("views_per_parent")!=2 or len(full.get("profiles",[]))!=6
            or full.get("both_arms")!=["js","erm"] or full.get("heldout_accessed") is not False
            or full.get("source_commit")!=stage.get("source_commit")
            or full.get("checkpoint_sha256_by_arm")!={"js":digest(js_checkpoint),"erm":digest(erm_checkpoint)}
            or throughput.get("source")!=source or throughput.get("source_commit")!=stage.get("source_commit")
            or throughput.get("status")!="PASS"
            or throughput.get("arm")!="erm" or throughput.get("optimizer_updates")!=256
            or type(throughput.get("training_seconds")) not in (int,float) or throughput["training_seconds"]<=0
            or type(throughput.get("parents_per_second")) not in (int,float) or throughput["parents_per_second"]<=0
            or throughput.get("checkpoint_sha256")!=digest(rate_checkpoint)
            or throughput.get("result_sha256")!=digest(rate_result_path)
            or rate_result.get("completed_steps")!=256
            or rate_result.get("last_checkpoint_sha256")!=digest(rate_checkpoint)
            or historical.get("checks") is None):
        raise ValueError("full six-profile Validation and measured ERM throughput are required")
    logs=cpu.get("logs")
    if (type(cpu.get("tests_passed")) is not int or cpu["tests_passed"]<170 or not isinstance(logs,dict)
            or set(logs)!={"pytest","no_approval","holdout_denied","legacy_run_denied","legacy_final_denied","docs_sync","docs_consistency","daily_schedule","schedule_preview"}):
        raise ValueError("full source-bound CPU log set is required")
    for item in logs.values():
        _artifact_path(stage0.parent,item)
    schedule_text=_artifact_path(stage0.parent,logs["daily_schedule"]).read_text(encoding="utf8")
    if "NOT_INSTALLED: AI4science-V11-Paired380" not in schedule_text:
        raise ValueError("the formal daily task must remain uninstalled until owner authorization")

    preview=_artifact(root=stage0.parent,item=logs["schedule_preview"])
    if (preview.get("Status")!="PREVIEW_ONLY_NOT_INSTALLED" or preview.get("TaskPresent") is not False
            or preview.get("DailyAt")!="01:00" or preview.get("DisallowStartIfOnBatteries") is not True
            or preview.get("StopIfGoingOnBatteries") is not False):
        raise ValueError("unarmed schedule policy evidence missing")

    from phase2_paired_plan import budget_hours
    checks=historical["checks"]
    js_rate=min(checks[f"full_epoch_A{i}"]["train_rate_conservative"] for i in range(4))
    historic_val_rate=min(checks[f"full_epoch_A{i}"]["validation_rate"] for i in range(4))
    seconds=full["elapsed_seconds_by_arm"]
    if (set(seconds)!={"js","erm"} or any(type(x) not in (int,float) or not math.isfinite(x) or x<=0 for x in seconds.values())):
        raise ValueError("current-code complete Validation runtime is missing")
    current_val_rate=full["parents_per_profile"]*len(full["profiles"])/max(seconds.values())
    val_rate=min(historic_val_rate,current_val_rate)
    runtime_estimate={
        "schema":"v11-paired380-runtime-estimate-v1",
        "historical_gen2_receipt_sha256":digest(historical_path),
        "js_conservative_parents_per_second":js_rate,
        "erm_measured_parents_per_second":throughput["parents_per_second"],
        "validation_profile_parent_pairs_per_second":val_rate,
        "historical_validation_profile_parent_pairs_per_second":historic_val_rate,
        "current_validation_profile_parent_pairs_per_second":current_val_rate,
        "base_380":budget_hours(js_rate,val_rate,erm_rate=throughput["parents_per_second"]),
    }
    if stage.get("runtime_estimate")!=runtime_estimate:
        raise ValueError("Stage 0 runtime estimate is missing or inconsistent with measured rates")

    request=read(approval)
    expected={"schema":APPROVAL_SCHEMA,"decision":"APPROVE_V11_PAIRED_BASE_380",
              "stage0_sha256":digest(stage0),"source":source,"target":target,"backend":backend,
              "runtime_policy":POLICY,"budgets":{"hpo":180,"js":100,"erm":100,"base":380,"reserve":0},
              "heldout_scoring":False}
    if any(request.get(k)!=v for k,v in expected.items()) or set(request)!=set(expected)|{"approved_by","approved_gpu_hours"}:
        raise ValueError("explicit owner authorization for this exact 380 local campaign is required")
    owner=request["approved_by"]
    hours=request["approved_gpu_hours"]
    required_hours=runtime_estimate["base_380"]["estimated_hours_with_30pct_headroom"]
    if (not isinstance(owner,str) or not owner.strip() or type(hours) not in (int,float)
            or not math.isfinite(hours) or not 0<hours<=168 or hours<required_hours):
        raise ValueError("owner identity or GPU-hour cap is invalid or below the conservative 380-epoch estimate")
    return hours


@dataclass(frozen=True)
class Session:
    approval: Path
    stage0: Path
    source: str
    source_commit: str
    target: dict
    backend: str
    approval_hash: str
    stage0_hash: str


def verify_runtime_trial(args, name, horizon):
    if (getattr(args,"execution_target",None)!="local" or args.train_backend not in BACKENDS
            or (args.batch_size,args.microbatch_size,args.sampling_mode)!=(16,16,"epoch_shuffle")):
        raise ValueError("nonlocal or changed frozen training settings")
    if args.mode=="paired380_engineering":
        if (name!="gpu_micro_smoke" or horizon!=40 or args.eval_every!=4
                or args.stage0_rung_unit_steps!=4 or args.paired_arm not in ARMS):
            raise ValueError("disposable engineering horizon does not authorize a formal epoch")
        return
    if args.mode=="paired380_rate_probe":
        if (name!="gpu_micro_smoke" or horizon!=256 or args.eval_every!=256
                or args.stage0_rung_unit_steps!=256 or args.paired_arm!="erm"):
            raise ValueError("ERM throughput probe is bounded to 256 disposable updates")
        return
    ctx=getattr(args,"paired380_session",None)
    if (type(ctx) is not Session or ctx.backend!=args.train_backend or args.eval_every!=10*STEPS
            or digest(ctx.approval)!=ctx.approval_hash or digest(ctx.stage0)!=ctx.stage0_hash):
        raise ValueError("missing or changed owner authorization")
    verify_gate(ctx.approval,ctx.stage0,source=ctx.source,source_commit=ctx.source_commit,
                target=ctx.target,backend=ctx.backend)
    if args.mode=="paired380_hpo" and horizon==50*STEPS and re.fullmatch(r"A[0-3]-(anchor|lambda12)",name):
        return
    if (args.mode=="paired380_final" and horizon==100*STEPS and args.paired_arm in ARMS
            and name=="paired_"+args.paired_arm):
        return
    raise ValueError("unscheduled trial name, horizon, or objective")


CRYSTAL_SYSTEMS=("cubic","hexagonal","tetragonal","orthorhombic","trigonal","monoclinic","triclinic")
LITERATURE_COMPARISON_FIELDS=("citation","dataset","class_order","metric","metric_definition","value","uncertainty","notes")

def literature_comparison_record(record):
    """Validate a source-attributed comparison row; this does not fetch literature."""
    if not isinstance(record,dict) or set(record)!=set(LITERATURE_COMPARISON_FIELDS):
        raise ValueError("literature record fields differ from the frozen comparison schema")
    if (not all(isinstance(record[k],str) and record[k].strip()
                for k in ("citation","dataset","metric","metric_definition","notes"))
            or tuple(record["class_order"])!=CRYSTAL_SYSTEMS
            or type(record["value"]) not in (int,float) or not math.isfinite(record["value"])
            or record["uncertainty"] is not None and
                (type(record["uncertainty"]) not in (int,float) or not math.isfinite(record["uncertainty"]) or record["uncertainty"]<0)):
        raise ValueError("invalid attributed literature-comparison value")
    return dict(schema="ai4science-v11-literature-comparison-v1",**record)

def scoring_contract(result, domain, *, fixture=False):
    """Freeze a two-arm export request. Official held-outs are not callable here."""
    if domain not in ("synthetic_test","rruff_cu1011"):
        raise ValueError("unsupported independent measure")
    if not fixture:
        raise ValueError("official held-out remains locked; needs a separate frozen-pair evaluation authorization")
    if (result.get("scope")!="fixture" or result.get("frozen") is not True or result.get("reserve_decision")!="none"
            or not SHA.fullmatch(result.get("source",""))
            or set(result.get("arms",{}))!=set(ARMS)):
        raise ValueError("two source-bound frozen fixture arms and reserve decision required")
    manifest={}
    for arm in ARMS:
        row=result["arms"][arm]
        sha=row.get("checkpoint_sha256")
        epoch=row.get("selected_epoch")
        if (not isinstance(sha,str) or not SHA.fullmatch(sha)
                or type(epoch) is not int or epoch<50):
            raise ValueError("selected checkpoint source and epoch must be frozen for both arms")
        manifest[arm]=dict(checkpoint_sha256=sha,selected_epoch=epoch)
    return dict(schema="ai4science-v11-paired-score-fixture-v1",domain=domain,mode="fixture_only",
        source_sha256=result["source"],checkpoint_source="paired_validation_export.arms.selected_checkpoint",
        checkpoints=manifest,heldout_accessed=False)

def simulated_score_export(result, domain, samples):
    """Exercise all seven crystal-system metrics with fixture rows only."""
    request=scoring_contract(result,domain,fixture=True)
    if set(samples)!=set(ARMS):
        raise ValueError("two fixture arms required")
    labels=samples["js"]["labels"]
    if (not isinstance(labels,list) or not labels
            or any(type(x) is not int or x<0 or x>=len(CRYSTAL_SYSTEMS) for x in labels)):
        raise ValueError("fixture labels must use the frozen seven-class order")
    scores={}
    for arm in ARMS:
        row=samples[arm]
        pred=row.get("predictions")
        if (row.get("labels")!=labels or not isinstance(pred,list) or len(pred)!=len(labels)
                or any(type(x) is not int or x<0 or x>=len(CRYSTAL_SYSTEMS) for x in pred)):
            raise ValueError("fixture evaluation membership or class domain differs")
        matrix=[[0 for _ in CRYSTAL_SYSTEMS] for _ in CRYSTAL_SYSTEMS]
        for truth,guess in zip(labels,pred):
            matrix[truth][guess]+=1
        per=[]
        for idx,name in enumerate(CRYSTAL_SYSTEMS):
            tp=matrix[idx][idx]
            support=sum(matrix[idx])
            predicted=sum(matrix[r][idx] for r in range(len(CRYSTAL_SYSTEMS)))
            precision=tp/predicted if predicted else 0.0
            recall=tp/support if support else 0.0
            f1=2*precision*recall/(precision+recall) if precision+recall else 0.0
            per.append(dict(crystal_system=name,support=support,precision=precision,recall=recall,f1=f1))
        accuracy=sum(matrix[i][i] for i in range(len(CRYSTAL_SYSTEMS)))/len(labels)
        scores[arm]=dict(accuracy=accuracy,macro_f1=sum(x["f1"] for x in per)/len(per),
                         per_crystal_system=per,confusion_matrix=matrix,rows=len(labels))
    return dict(request,scores=scores,delta=dict(
        accuracy=scores["js"]["accuracy"]-scores["erm"]["accuracy"],
        macro_f1=scores["js"]["macro_f1"]-scores["erm"]["macro_f1"],
        per_crystal_system_f1=[scores["js"]["per_crystal_system"][i]["f1"]-
                               scores["erm"]["per_crystal_system"][i]["f1"]
                               for i in range(len(CRYSTAL_SYSTEMS))]))
