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
from tempfile import NamedTemporaryFile

from phase2_paired_plan import load_plan, paired_should_stop
from hpo_lite_night_budget import POLICY

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent
HOME = SOURCE.parent.parent
DATA = HOME / "xrd_robustness/data/merged_154975_v11/training_records.v1.jsonl"
PACK = HOME / "_local/gpu_native_train_full_pack_20261205"
PANEL = HOME / "server_runs/v11_a0_js_optuna/validation_panels_v11"
STUDY = HOME / "_local/v11_paired380_formal_study"
ENGINEERING = HOME / "_local/v11_paired380_engineering"
STEPS = 6780
BACKENDS = ("gpu-native-gen2", "gpu-native")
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


def verify_gate(approval, stage0, *, source, target, backend):
    """Require distinct post-engineering authorization; cannot generate it."""
    if backend not in BACKENDS or not SHA.fullmatch(source):
        raise ValueError("invalid native source or backend")
    stage0 = Path(stage0).resolve(strict=True)
    stage = read(stage0)
    if (stage.get("schema")!=STAGE0_SCHEMA or stage.get("status")!="PASS" or stage.get("source")!=source
            or stage.get("target")!=target or stage.get("backend")!=backend
            or stage.get("heldout_accessed") is not False or stage.get("formal_epochs")!=0):
        raise ValueError("new source-bound Stage 0 required; historical 480 receipts are invalid")
    entries=stage["evidence"]
    if set(entries)!={"probe","cpu"}:
        raise ValueError("Stage 0 must bind target and CPU evidence")
    probe=_artifact(stage0.parent,entries["probe"])
    cpu=_artifact(stage0.parent,entries["cpu"])
    if (probe.get("source")!=source or probe.get("target")!=target or probe.get("backend")!=backend
            or probe.get("status")!="PASS" or probe.get("paired_steps")!=[4,8]
            or probe.get("initialization_match") is not True or probe.get("view_stream_match") is not True
            or probe.get("resume_exact") is not True or probe.get("full_inputs_verified") is not True
            or probe.get("heldout_accessed") is not False
            or cpu.get("source")!=source or cpu.get("status")!="PASS"
            or cpu.get("formal_denied") is not True or cpu.get("heldout_denied") is not True):
        raise ValueError("incomplete or non-source-bound engineering evidence")
    logs=cpu.get("logs")
    if (type(cpu.get("tests_passed")) is not int or cpu["tests_passed"]<170 or not isinstance(logs,dict)
            or set(logs)!={"pytest","no_approval","holdout_denied","docs_sync","docs_consistency"}):
        raise ValueError("full source-bound CPU log set is required")
    for item in logs.values():
        _artifact_path(stage0.parent,item)

    request=read(approval)
    expected={"schema":APPROVAL_SCHEMA,"decision":"APPROVE_V11_PAIRED_BASE_380",
              "stage0_sha256":digest(stage0),"source":source,"target":target,"backend":backend,
              "runtime_policy":POLICY,"budgets":{"hpo":180,"js":100,"erm":100,"base":380,"reserve":0},
              "heldout_scoring":False}
    if any(request.get(k)!=v for k,v in expected.items()) or set(request)!=set(expected)|{"approved_by","approved_gpu_hours"}:
        raise ValueError("explicit owner authorization for this exact 380 local campaign is required")
    owner=request["approved_by"]
    hours=request["approved_gpu_hours"]
    if not isinstance(owner,str) or not owner.strip() or type(hours) not in (int,float) or not math.isfinite(hours) or not 0<hours<=168:
        raise ValueError("invalid owner identity or local runtime cap")
    return hours


@dataclass(frozen=True)
class Session:
    approval: Path
    stage0: Path
    source: str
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
    ctx=getattr(args,"paired380_session",None)
    if (type(ctx) is not Session or ctx.backend!=args.train_backend or args.eval_every!=10*STEPS
            or digest(ctx.approval)!=ctx.approval_hash or digest(ctx.stage0)!=ctx.stage0_hash):
        raise ValueError("missing or changed owner authorization")
    verify_gate(ctx.approval,ctx.stage0,source=ctx.source,target=ctx.target,backend=ctx.backend)
    if args.mode=="paired380_hpo" and horizon==50*STEPS and re.fullmatch(r"A[0-3]-(anchor|lambda12)",name):
        return
    if (args.mode=="paired380_final" and horizon==100*STEPS and args.paired_arm in ARMS
            and name=="paired_"+args.paired_arm):
        return
    raise ValueError("unscheduled trial name, horizon, or objective")


def scoring_contract(result, domain, *, fixture=False):
    """Freeze a two-arm export request. Official held-outs are not callable here."""
    if domain not in ("synthetic_test","rruff_cu1011"):
        raise ValueError("unsupported independent measure")
    if not fixture:
        raise ValueError("official held-out remains locked; needs a separate frozen-pair evaluation authorization")
    if (result.get("scope")!="fixture" or result.get("frozen") is not True or result.get("reserve_decision")!="none"
            or set(result.get("arms",{}))!=set(ARMS)):
        raise ValueError("two frozen fixture arms and reserve decision required")
    hashes={a:result["arms"][a]["checkpoint_sha256"] for a in ARMS}
    if any(not SHA.fullmatch(v) for v in hashes.values()):
        raise ValueError("missing frozen checkpoint digest")
    return dict(domain=domain, mode="fixture_only", checkpoints=hashes, heldout_accessed=False)

def simulated_score_export(result, domain, samples):
    """Exercise the two-arm scorer and export, using fixture classes only."""
    request=scoring_contract(result,domain,fixture=True)
    if set(samples)!=set(ARMS):
        raise ValueError("two fixture arms required")
    scores={}
    labels=samples["js"]["labels"]
    for arm in ARMS:
        row=samples[arm]
        pred=row["predictions"]
        if row["labels"]!=labels or not labels or len(pred)!=len(labels):
            raise ValueError("fixture evaluation membership differs")
        classes=sorted(set(labels))
        per=[]
        for c in classes:
            true=sum(a==c and b==c for a,b in zip(labels,pred))
            denom=sum(a==c for a in labels)+sum(b==c for b in pred)
            per.append(2*true/denom)
        scores[arm]={"macro_f1":sum(per)/len(per),"rows":len(labels)}
    return dict(request,scores=scores,delta=scores["js"]["macro_f1"]-scores["erm"]["macro_f1"])
