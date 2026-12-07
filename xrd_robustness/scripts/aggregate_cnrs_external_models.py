"""Compare already-produced probability files without running any model."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

CLASSES = ("triclinic", "monoclinic", "orthorhombic", "tetragonal", "trigonal", "hexagonal", "cubic")
NCLASS = len(CLASSES)
CNRS461_SHA = "507d93e014900ba9e20f873785d3d6032aa9de2f93f3d581dcebd31ab094d8f6"
REFERENCE = "V11 ERM"
RANDOM = "Uniform random (theory)"
MAJORITY = "Majority class (descriptive)"


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def ratio(a, b):
    return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b != 0)


def rates(matrix):
    diag = np.diagonal(matrix, axis1=-2, axis2=-1)
    true = matrix.sum(axis=-1)
    pred = matrix.sum(axis=-2)
    return (ratio(diag.sum(axis=-1), true.sum(axis=-1)),
            ratio(2 * diag, true + pred).mean(axis=-1),
            ratio(diag, true).mean(axis=-1))


def ece(p, y):
    conf = p.max(1)
    correct = p.argmax(1) == y
    bins = np.linspace(0., 1., 16)
    result = 0.
    # Match the V11 metric: calibration bins are (lo, hi].
    for i in range(15):
        m = (conf > bins[i]) & (conf <= bins[i + 1])
        if m.any():
            result += m.mean() * abs(float(correct[m].mean() - conf[m].mean()))
    return float(result)


def row_metrics(y, p):
    pred = p.argmax(1)
    m = np.bincount(y * NCLASS + pred, minlength=NCLASS**2).reshape(NCLASS, NCLASS)
    acc, f1, bal = rates(m)
    d = m.diagonal()
    precision = ratio(d, m.sum(0))
    recall = ratio(d, m.sum(1))
    f = ratio(2 * d, m.sum(0) + m.sum(1))
    details = [dict(crystal_system=k, precision=precision[i], recall=recall[i], f1=f[i],
                    predicted_count=int(m.sum(0)[i]), true_count=int(m.sum(1)[i]), correct=int(d[i]))
               for i, k in enumerate(CLASSES)]
    return dict(accuracy=float(acc), macro_f1=float(f1), balanced_accuracy=float(bal), ece=ece(p, y),
                correct=int(d.sum()), confusion_matrix=m.tolist(), per_class=details, n=len(y))


def load_prediction(spec, ids, y):
    path = Path(spec["path"])
    actual = sha(path)
    if actual != spec["sha256"]:
        raise ValueError("Prediction hash mismatch: " + spec["name"])
    with np.load(path, allow_pickle=False) as z:
        order = tuple(z["classes"].tolist())
        if len(order) != NCLASS or set(order) != set(CLASSES):
            raise ValueError("Class order invalid")
        if list(z["scan_ids"]) != ids or not np.array_equal(np.array([CLASSES.index(k) for k in order])[z["labels"]], y):
            raise ValueError("Cohort order or labels differ")
        p = z["probabilities"][:, [order.index(k) for k in CLASSES]].astype(np.float64)
        if p.shape != (len(ids), NCLASS) or not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(1), 1, atol=1e-6):
            raise ValueError("Invalid class probabilities")
        edge = z["edge_fill"].astype(bool) if "edge_fill" in z.files else np.zeros(len(y), dtype=bool)
        if edge.shape != y.shape:
            raise ValueError("Invalid edge-fill mask")
    return p, edge


def boot(y, groups, probabilities, seed, reps):
    _, codes = np.unique(groups, return_inverse=True)
    g = int(codes.max() + 1)
    if g < 2:
        raise ValueError("At least two measurement groups required")
    rng = np.random.default_rng(seed)
    samples = rng.multinomial(g, np.full(g, 1/g), size=reps).astype(float)
    collected = {}
    for name, p in probabilities.items():
        pred = p.argmax(1)
        clusters = np.bincount(codes*NCLASS**2+y*NCLASS+pred, minlength=g*NCLASS**2).reshape(g, NCLASS**2)
        matrices = (samples @ clusters).reshape(reps, NCLASS, NCLASS)
        collected[name] = rates(matrices)[:2]
    intervals = {}
    for name, point in collected.items():
        k = {}
        for i, key in enumerate(("accuracy", "macro_f1")):
            k[key] = np.quantile(point[i], [.025,.975]).tolist()
            k["delta_vs_erm_" + key] = np.quantile(point[i]-collected[REFERENCE][i], [.025,.975]).tolist()
        intervals[name] = k
    return intervals, g


def compile_result(config, out):
    out.mkdir(parents=True, exist_ok=True)
    if sha(config["direct_manifest"]) != CNRS461_SHA:
        raise ValueError("Wrong CNRS frozen membership")
    cohort = read_csv(config["direct_manifest"])
    if len(cohort) != 461 or any(z["status"] != "direct" or z["array_index"] != str(i) for i,z in enumerate(cohort)):
        raise ValueError("Cohort rows differ")
    ids = [z["scan_id"] for z in cohort]
    if len(set(ids)) != 461:
        raise ValueError("Duplicates")
    y = np.array([CLASSES.index(z["crystal_system"]) for z in cohort], dtype=np.int64)
    grouping_path = Path(config["grouping_manifest"])
    if sha(grouping_path) != config["grouping_sha256"]:
        raise ValueError("Grouping manifest SHA mismatch")
    source = {z["scan_id"]:z for z in read_csv(grouping_path)}
    if any(not source[z["scan_id"]]["parent_id"] or source[z["scan_id"]]["file_sha256"] != z["raw_sha256"] for z in cohort):
        raise ValueError("Unlinked scan or identity mismatch in historical groups")
    group = np.array([source[i]["parent_id"] for i in ids])
    probs, edges, sources, times = {}, {}, {}, {}
    for spec in config["models"]:
        k = spec["name"]
        if k in probs:
            raise ValueError("Duplicate model name")
        probs[k], edges[k] = load_prediction(spec, ids, y)
        sources[k], times[k] = spec["source"], spec.get("elapsed_seconds")
    primary_edge = edges["CNN11"]
    if np.count_nonzero(primary_edge) != 11:
        raise ValueError("CNN11 historical strict cohort changed")
    common_edge = np.logical_or.reduce(list(edges.values()))
    # Existing V11/OpenAlphaDiffract paths supply no edge-fill mask because all scans had their native support.
    masks = {"full461": np.ones(len(y), dtype=bool), "strict450": ~primary_edge}
    if np.any(common_edge != primary_edge):
        masks["stricter_common"] = ~common_edge
    panels = {}
    summary_rows, per_class_rows, observations, conf_rows, ci_rows = [], [], [], [], []
    for panel, mask in masks.items():
        labels = y[mask]
        sample_counts = np.bincount(labels,minlength=NCLASS)
        plurality = int(sample_counts.argmax())
        fixed = np.broadcast_to(np.eye(NCLASS)[plurality], (len(labels),NCLASS))
        concrete = {MAJORITY: fixed, **{k:v[mask] for k,v in probs.items()}}
        ci, ngroups = boot(labels,group[mask],concrete,20261207,int(config.get("bootstrap_reps",10000)))
        preval = sample_counts / len(labels)
        theory_f1 = float((2*preval/NCLASS/(preval+1/NCLASS)).mean())
        panel_results = {RANDOM:dict(accuracy=1/NCLASS,macro_f1=theory_f1,balanced_accuracy=1/NCLASS,ece=None,correct=len(labels)/NCLASS,n=len(labels))}
        corrects = {}
        for name,p in concrete.items():
            z = row_metrics(labels,p)
            z["bootstrap95"] = ci[name]
            panel_results[name] = z
            for row in z["per_class"]:
                per_class_rows.append(dict(panel=panel,model=name,**row))
            for i,k in enumerate(CLASSES):
                conf_rows.append(dict(panel=panel,model=name,true_crystal_system=k,**dict(zip(CLASSES,z["confusion_matrix"][i]))))
            for metric,interval in ci[name].items():
                ci_rows.append(dict(panel=panel,model=name,metric=metric,lower=interval[0],upper=interval[1],groups=ngroups))
            if name != MAJORITY:
                pred=p.argmax(1)
                corrects[name]=(pred==labels)
                if panel=="full461":
                    for i in range(len(ids)):
                        observations.append(dict(model=name,scan_id=ids[i],true_class=CLASSES[y[i]],predicted_class=CLASSES[pred[i]],edge_fill=bool(edges[name][i]),**dict(zip(CLASSES,p[i].tolist()))))
        ext = [corrects[k] for k in corrects if sources[k].startswith("SimXRD")]
        common_wrong = int((~np.logical_or.reduce(ext)).sum()) if ext else None
        pair_counts = {}
        for k,ok in corrects.items():
            ref=corrects[REFERENCE]
            pair_counts[k] = dict(model_only=int((ok & ~ref).sum()), erm_only=int((ref & ~ok).sum()), both=int((ref & ok).sum()), neither=int((~(ref | ok)).sum()))
        for name, vals in panel_results.items():
            summary_rows.append(dict(panel=panel,model=name,source=sources.get(name,"None"),n=vals["n"],correct=vals["correct"],
                                     accuracy=vals["accuracy"],macro_f1=vals["macro_f1"],balanced_accuracy=vals["balanced_accuracy"],ece=vals["ece"],
                                     inference_seconds=times.get(name)))
        shared = {a:{b:int((~oa & ~ob).sum()) for b,ob in corrects.items()} for a,oa in corrects.items()}
        panels[panel] = dict(n=len(labels),historical_groups=ngroups,all_simxrd_wrong=common_wrong,
                             all_models_wrong=int((~np.logical_or.reduce(list(corrects.values()))).sum()),
                             pairwise_shared_errors=shared, paired_vs_erm=pair_counts,models=panel_results)
    audit=dict(labels=list(CLASSES),release_sha256=CNRS461_SHA,grouping_sha256=config["grouping_sha256"],
               bootstrap=dict(replicates=int(config.get("bootstrap_reps",10000)),seed=20261207,unit="historical parent_id; paired cluster draws, estimates remain scan-level"),
               source_protocol={x["name"]:x.get("protocol","") for x in config["models"]}, edge_fills={k:int(v.sum()) for k,v in edges.items()},
               timing_note="Elapsed wall times describe the recorded CPU runs only; batch and concurrency differ. Shared repeats re-use full inference.",
               random_note="Population plug-in macro F1 for independent uniform guesses; expected ACC/balanced ACC=1/7; ECE not assigned.",
               majority_note="Selected by this cohort's own class counts, descriptive only; unit confidence on that class.",
               preprocess_note="Strict450 inherits the original CNN11 no-fill IDs. If any other fill occurs within it, stricter_common is also reported.",
               panels=panels)
    (out/"summary.json").write_text(json.dumps(audit,indent=2,allow_nan=False)+"\n",encoding="utf8")
    for name,rows in (("summary.csv",summary_rows),("per_class.csv",per_class_rows),("confusion.csv",conf_rows),("paired_cluster_bootstrap.csv",ci_rows),("per_scan_predictions.csv",observations)):
        write_csv(out/name,rows)
    return audit, summary_rows


def figures(out, audit, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    full = [z for z in rows if z["panel"]=="full461"]
    labels=[z["model"] for z in full]
    cols=[[z["model"], z["source"], f"{100*z['accuracy']:.2f}%",f"{100*z['macro_f1']:.2f}%",f"{100*z['balanced_accuracy']:.2f}%",f"{z['ece']:.3f}" if z["ece"] is not None else "n/a"] for z in full]
    fig,ax=plt.subplots(figsize=(12.4,6.1),layout="constrained")
    ax.axis("off")
    ax.set_title("Zero-shot crystal-system classification on CNRS-461", fontsize=18, weight="bold", loc="left",pad=14,color="#102c45")
    table=ax.table(cellText=cols,colLabels=["Model","Training source","Top-1 ACC","Macro-F1","Balanced ACC","ECE"],
                   cellLoc="center",colLoc="center",bbox=[0,.15,1,.78],colWidths=[.25,.23,.13,.13,.15,.11])
    table.auto_set_font_size(False); table.set_fontsize(11)
    for (r,c),cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor("#174663" if r==0 else "#e7f2f7" if r%2 else "#f3f6f8")
        if r==0: cell.set_text_props(color="white",weight="bold")
        if r>0 and c<=1: cell.set_text_props(ha="left")
    ax.text(0,.095,"Same 461 measured scans and labels; model-native preprocessing. SimXRD rows: InformedXRD checkpoints (230 SG probabilities summed to 7 systems).",transform=ax.transAxes,fontsize=9)
    ax.text(0,.055,"Majority is a descriptive cohort-prior reference. OpenAlphaDiffract is the public single MP-trained model, not the published ensemble.",transform=ax.transAxes,fontsize=9)
    ax.text(0,.015,"Transformer: batch size 1 for scan independence. Publisher batch-32 behavior is reported separately.",transform=ax.transAxes,fontsize=9)
    for ext in ["png","svg"]:
        fig.savefig(out/f"group_meeting_cnrs461_english.{ext}",dpi=240,bbox_inches="tight")
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,5.4),layout="constrained")
    x=np.arange(len(labels))
    ax.bar(x-.18,[z["accuracy"]*100 for z in full],.36,label="Top-1 ACC")
    ax.bar(x+.18,[z["macro_f1"]*100 for z in full],.36,label="Macro-F1")
    ax.set_xticks(x,labels,rotation=30,ha="right")
    ax.set_ylabel("Score (%)");ax.set_title("CNRS-461 • external model comparison");ax.legend()
    fig.savefig(out/"model_comparison.png",dpi=190);plt.close(fig)
    actual=[(k,z) for k,z in audit["panels"]["full461"]["models"].items() if k not in (MAJORITY,RANDOM)]
    fig,axs=plt.subplots(2,4,figsize=(14,7.8),layout="constrained",squeeze=False)
    ab=["Tri","Mon","Ort","Tet","Trg","Hex","Cub"]
    for ax,(k,z) in zip(axs.ravel(),actual):
        m=np.array(z["confusion_matrix"])
        ax.imshow(ratio(m,m.sum(1,keepdims=True)),vmin=0,vmax=1,cmap="Blues")
        ax.set_title(k)
        ax.set_xticks(range(7),ab,rotation=40,ha="right");ax.set_yticks(range(7),ab)
        ax.set_xlabel("Predicted");ax.set_ylabel("True")
        for i,j in np.ndindex(m.shape):
            ax.text(j,i,str(m[i,j]),ha="center",va="center",fontsize=6,color="white" if m[i,j]*1.9>m[i].sum() else "black")
    for ax in axs.ravel()[len(actual):]: ax.axis("off")
    fig.suptitle("CNRS-461 confusion matrices • cell counts, row-normalized color")
    fig.savefig(out/"confusion_matrices.png",dpi=190);plt.close(fig)
    markdown=["# Zero-shot crystal-system classification on CNRS-461","",
              "| Model | Training source | Top-1 ACC | Macro-F1 | Balanced ACC | ECE |","|---|---|---:|---:|---:|---:|"]
    markdown += ["|"+"|".join(row)+"|" for row in cols]
    markdown += ["","Same measured scans and labels; model-native preprocessing. The majority reference uses the test-set class distribution. The OpenAlphaDiffract result is from its public single model, not the ensemble. InformedXRD outputs were marginalized from 230 space groups to seven crystal systems.",""]
    (out/"group_meeting_cnrs461_english.md").write_text("\n".join(markdown),encoding="utf8")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("config",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--figures",action="store_true")
    args=p.parse_args()
    audit,rows=compile_result(json.loads(args.config.read_bytes()),args.out)
    if args.figures: figures(args.out,audit,rows)


if __name__=="__main__":
    main()
