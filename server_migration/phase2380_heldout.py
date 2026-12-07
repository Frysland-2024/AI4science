"""Separately authorize and score the frozen V11 pair. Never called by training."""
import argparse
import hashlib
import io
import json
from pathlib import Path

from cross_process_lock import process_lock
from phase2_delivery import TEST_SHARD_SHA, TEST_INDEX_SHA, TRAINVAL_SHA
from phase2_paired_plan import load_plan, paired_receipt_is_matched
from phase2380_campaign import campaign_complete, require_clean_revision, SIM
from phase2380_runtime import ARMS, DATA, HOME, SHA, STEPS, STUDY, canonical, digest, publish, read

DOMAINS = ("synthetic_test", "rruff_1036")
SCORE_SCHEMA = "v11-paired380-heldout-result-v1"
SYNTHETIC_RENDERER = "gen2_cuda_fp64_exact_single_parent_cpu_fallback"


def pair_contract(study, domain):
    """Record the frozen run/evaluator identity, without opening any held-out input."""
    if domain not in DOMAINS:
        raise ValueError("only the two frozen held-out domains are accepted")
    identity = read(study / "identity.json")
    export_path = study / "paired_validation_export.json"
    export = read(export_path)
    source = identity.get("source", "")
    plan = load_plan()
    if (not SHA.fullmatch(source) or identity.get("policy") != plan["epochs"]
            or not all(SHA.fullmatch(identity.get(k, "")) for k in ("approval_sha256", "stage0_sha256"))
            or not campaign_complete(source, study)
            or not paired_receipt_is_matched(*(export["arms"][a] for a in ARMS))):
        raise RuntimeError("completed, source-bound 380-only Validation pair required")
    arms = {}
    for arm in ARMS:
        row = export["arms"][arm]
        check = study / "trials" / ("paired_" + arm) / "best.pt"
        expected = row["checkpoint_sha256"]
        if not SHA.fullmatch(expected) or digest(check) != expected:
            raise RuntimeError("selected checkpoint missing or changed: " + arm)
        if row["simulator_sha256"] != digest(SIM):
            raise RuntimeError("scoring simulator differs from the frozen pair")
        arms[arm] = dict(checkpoint_sha256=expected, selected_epoch=row["selected_epoch"],
                         architecture=row["architecture"], lambda_js=row["lambda_js"])
    result = dict(schema="v11-paired380-heldout-contract-v1", domain=domain,
                  evaluator_commit=require_clean_revision(), training_source=source,
                  training_identity_sha256=digest(study/"identity.json"),
                  validation_export_sha256=digest(export_path), arms=arms)
    if domain == "synthetic_test":
        result.update(n=23245, raw_rows=23246, test_shard_sha256=TEST_SHARD_SHA,
                      test_index_sha256=TEST_INDEX_SHA, trainval_sha256=TRAINVAL_SHA,
                      profiles=plan["pair"]["validation_profiles"], render_seed=20260721,
                      precision="fp32", simulator_sha256=digest(SIM), renderer=SYNTHETIC_RENDERER)
    else:
        from xrd_robustness.evaluation.rruff_1036 import MANIFEST_SHA256, INPUTS_SHA256
        result.update(n=1036, manifest_sha256=MANIFEST_SHA256, inputs_sha256=INPUTS_SHA256,
                      synthetic_test_score_sha256=rruff_prerequisite(study,result))
    return result


def rruff_prerequisite(study, contract):
    path = study / "heldout_paired380" / "synthetic_test" / "score.json"
    row = read(path)
    test_contract = read(path.parent/"contract.json")
    raw_approval = (path.parent/"approval.json").read_bytes()
    authorize(test_contract,json.loads(raw_approval),{})
    keys = ("training_source", "training_identity_sha256", "validation_export_sha256", "arms")
    profiles = load_plan()["pair"]["validation_profiles"]
    if (row.get("schema") != SCORE_SCHEMA or row.get("status") != "complete"
            or row.get("domain") != "synthetic_test" or row.get("n") != 23245
            or row.get("heldout_accessed") is not True
            or test_contract.get("domain") != "synthetic_test" or test_contract.get("n") != 23245
            or test_contract.get("profiles") != profiles
            or row.get("approval_sha256") != hashlib.sha256(raw_approval).hexdigest()
            or row.get("contract_sha256") != canonical(test_contract)
            or set(row.get("scores",{})) != set(ARMS)
            or any(row.get(k) != contract[k] or test_contract.get(k) != contract[k] for k in keys)):
        raise RuntimeError("same-pair authorized Synthetic Test must finish before RRUFF")
    for arm in ARMS:
        score = row["scores"][arm]
        items = score.get("profiles",{})
        if set(items) != set(profiles):
            raise RuntimeError("complete six-profile Synthetic Test required for RRUFF")
        values = [items[k].get("macro_f1") for k in profiles]
        if (any(type(x) not in (float,int) or not 0<=x<=1 for x in values)
                or type(score.get("mean_ood_macro_f1")) not in (float,int)
                or not 0<=score["mean_ood_macro_f1"]<=1
                or abs(score["mean_ood_macro_f1"] - sum(values)/len(values)) > 1e-12):
            raise RuntimeError("invalid frozen Synthetic Test score summary")
    return digest(path)


def authorize(contract, approval, evidence):
    required = dict(schema="v11-paired380-heldout-approval-v1", approved=True, domain=contract["domain"],
                    evaluation_contract_sha256=canonical(contract), evidence_sha256=evidence)
    if (not isinstance(approval, dict) or set(approval) != set(required)|{"owner","date"}
            or approval["approved"] is not True or any(approval.get(k)!=v for k,v in required.items())
            or not isinstance(approval["owner"],str) or not approval["owner"].strip()
            or not isinstance(approval["date"],str) or not approval["date"].strip()):
        raise RuntimeError("separate owner approval required for this exact held-out contract")


def load_model(study, arm, contract, libs):
    import one_click_v11 as runner
    _, torch, _, _, _, _, _, model_cls, config_cls, _, _ = libs
    row = contract["arms"][arm]
    data = (study/"trials"/("paired_"+arm)/"best.pt").read_bytes()
    if hashlib.sha256(data).hexdigest() != row["checkpoint_sha256"]:
        raise RuntimeError("checkpoint changed after contract freeze")
    ckpt = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    params = runner.v11_architecture_trial_params(row["architecture"],row["lambda_js"])
    if (ckpt["step"] != STEPS*row["selected_epoch"] or ckpt["contract"]["paired_arm"] != arm
            or ckpt["contract"].get("params") != params):
        raise RuntimeError("checkpoint epoch, arm or recipe differs from the frozen selection")
    model = model_cls(runner.v11_model_config(params,config_cls,allow_matched_erm=(arm == "erm")))
    model.load_state_dict(ckpt["model"],strict=True)
    return model


def deltas(a, b, keys):
    return {k:a[k]-b[k] for k in keys}


def synthetic(study, contract, args, libs, device):
    import one_click_v11 as runner
    from phase2_delivery import load_test_records
    from phase2380_synthetic_gen2 import Gen2Eval, parity_gate, validation_fixture

    if device.type != "cuda" or contract.get("renderer") != SYNTHETIC_RENDERER:
        raise RuntimeError("Synthetic Test requires the approved CUDA Gen2 renderer")
    if digest(SIM) != contract["simulator_sha256"]:
        raise RuntimeError("scoring simulator changed")
    np,torch,_,_,load_peaks,reference,build_factory,_,_,sampler,_ = libs
    sim = read(SIM)
    factory = runner.factory(sim,contract["render_seed"],sampler,build_factory)
    fixture = validation_fixture(DATA, HOME/"xrd_robustness/data/mp_processed/peak_tables_v7_reflection")
    models = {arm:load_model(study,arm,contract,libs).to(device).eval() for arm in ARMS}
    dest = study/"heldout_paired380"/"synthetic_test"
    engine = Gen2Eval(factory,sim["line_profile"],np,torch,reference,contract["profiles"],device)
    scores = {}
    try:
        fixture_peaks = load_peaks(fixture)
        parity = {arm:parity_gate(engine,fixture,fixture_peaks,models[arm]) for arm in ARMS}
        publish(dest/"gen2_validation_parity.json",parity)
        records = load_test_records(HOME/"structure_library/merged_154975_parent_split_20261103/test_structures.jsonl.gz",
                                    DATA.parent, DATA)
        peaks = load_peaks(records)
        render_libs = (*libs[:5],engine.render,*libs[6:])
        for arm,model in models.items():
            engine.fallbacks = engine.gpu_parents = 0
            profiles = runner.validate(model,records,peaks,factory,device,render_libs,16,contract["profiles"],use_bf16=False)
            total = len(records)*len(contract["profiles"])
            if not engine.gpu_parents or engine.gpu_parents+engine.fallbacks != total:
                raise RuntimeError("Gen2 renderer did not account for every test parent/profile")
            scores[arm] = dict(profiles=profiles,mean_ood_macro_f1=sum(x["macro_f1"] for x in profiles.values())/len(profiles),
                               gen2_gpu_parents=engine.gpu_parents,capacity_fallback_parents=engine.fallbacks)
    finally:
        engine.close()
    delta = deltas(scores["js"],scores["erm"],("mean_ood_macro_f1",))
    delta["profile_macro_f1"] = {k:scores["js"]["profiles"][k]["macro_f1"]-scores["erm"]["profiles"][k]["macro_f1"]
                                  for k in contract["profiles"]}
    return scores,delta,None


def rruff(study, contract, args, libs, device):
    from phase2_delivery import calculate_scores
    from xrd_robustness.evaluation.rruff_1036 import load_frozen_inputs
    np,torch,*_ = libs
    ids,spectra,labels = load_frozen_inputs(args.manifest,args.inputs)
    scores,prob = {},{}
    for arm in ARMS:
        model = load_model(study,arm,contract,libs).to(device).eval()
        with torch.inference_mode():
            prob[arm] = np.concatenate([
                torch.softmax(model(torch.from_numpy(spectra[k:k+64].copy()).to(device))["logits"].float(),dim=-1).cpu().numpy()
                for k in range(0,len(ids),64)])
        scores[arm] = calculate_scores(labels,prob[arm])
    delta = deltas(scores["js"],scores["erm"],("accuracy","macro_f1","ece"))
    return scores,delta,dict(sample_ids=np.asarray(ids),labels=labels,js=prob["js"],erm=prob["erm"])


def run(study, args):
    import one_click_v11 as runner
    if not args.approval:
        raise ValueError("held-out access requires separate owner approval")
    if not study.is_dir():
        raise RuntimeError("no completed training study; held-out remains locked")
    with process_lock(study/".paired380.lock"):
        contract = pair_contract(study,args.domain)
        proof, proof_bytes = {},{}
        if args.domain == "rruff_1036":
            for key,path in (("measurement_provenance",args.provenance),("label_exceptions",args.labels)):
                if path is None:
                    raise ValueError("RRUFF requires both owner gate dispositions")
                raw_proof = path.read_bytes()
                value = json.loads(raw_proof)
                if (value.get("gate")!=key or value.get("status")!="APPROVED"
                        or value.get("manifest_sha256") != contract["manifest_sha256"]
                        or value.get("inputs_sha256") != contract["inputs_sha256"]
                        or not all(value.get(k) for k in ("owner","date","disposition"))):
                    raise ValueError("invalid RRUFF owner gate: "+key)
                proof[key]=hashlib.sha256(raw_proof).hexdigest()
                proof_bytes[key]=raw_proof
            if args.manifest is None or args.inputs is None:
                raise ValueError("manifest and frozen inputs paths are required")
        raw_approval = args.approval.read_bytes()
        authorize(contract,json.loads(raw_approval),proof)
        dest = study/"heldout_paired380"/args.domain
        dest.mkdir(parents=True,exist_ok=False)  # never overwrite or silently retry a partially opened held-out
        approval_sha = hashlib.sha256(raw_approval).hexdigest()
        publish(dest/"inference_started.json",dict(approval_sha256=approval_sha,contract_sha256=canonical(contract)))
        publish(dest/"contract.json",contract)
        with (dest/"approval.json").open("xb") as stream:
            stream.write(raw_approval)
        for name,raw in proof_bytes.items():
            with (dest/(name+".json")).open("xb") as stream:
                stream.write(raw)
        libs = runner.ctx_libraries()
        np,torch,*_ = libs
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        evaluator = synthetic if args.domain == "synthetic_test" else rruff
        scores,delta,pred = evaluator(study,contract,args,libs,device)
        out = dict(contract,schema=SCORE_SCHEMA,status="complete",approval_sha256=approval_sha,
                   contract_sha256=canonical(contract),scores=scores,paired_js_minus_erm=delta,heldout_accessed=True)
        if pred is not None:
            with (dest/"predictions.npz").open("xb") as stream:
                np.savez_compressed(stream,**pred)
            out["predictions_sha256"]=digest(dest/"predictions.npz")
        publish(dest/"score.json",out)
        return out


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("action",choices=("contract","score"))
    p.add_argument("domain",choices=DOMAINS)
    for arg in ("approval","manifest","inputs","provenance","labels"):
        p.add_argument("--"+arg,type=Path)
    args=p.parse_args()
    if args.action=="score" and not args.approval:
        p.error("separate owner approval required; training approval cannot authorize held-out scoring")
    print(json.dumps(pair_contract(STUDY,args.domain) if args.action=="contract" else run(STUDY,args),indent=2))


if __name__=="__main__":
    main()
