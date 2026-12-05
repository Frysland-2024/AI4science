"""Read-only configuration and safeguards for the V11 380+200 plan.

This module does not train, authorize, open held-out data, or create a GPU job.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

PLAN = Path(__file__).with_suffix(".json")
LEGACY_BLOCK = (
    "BLOCKED: the legacy V11 launcher does not implement the active 380-epoch "
    "JS/ERM paired plan. Use phase2_campaign.py --plan. Execution is DEFERRED."
)


def load_plan():
    p = json.loads(PLAN.read_text(encoding="utf8"))
    expected = dict(hpo=180, js=100, erm=100, base=380, reserve=200, max_with_reserve=580)
    if (p.get("schema") != "ai4science-v11-hpo-lite-paired-plan-v1"
            or p.get("formal_launch_enabled") is not False or p.get("epochs") != expected
            or p["hpo"]["rungs"] != [[10, 8], [20, 4], [50, 2]]
            or p["hpo"]["architectures"] != ["A0", "A1", "A2", "A3"]
            or p["hpo"]["lambda_values"] != [25.7305, 12.0]
            or p["hpo"]["independent_erm_hpo"] is not False
            or p["hpo"]["pilot_epoch_credit"] != 0
            or p["pair"]["seed"] != 20261106 or p["pair"]["erm_js_weight"] != 0
            or p["pair"]["same_two_perturbed_views"] is not True
            or p["pair"]["same_ce_supervision_on_both_views"] is not True
            or p["pair"]["early_stop"]["both_arms_required"] is not True
            or len(set(p["pair"]["validation_profiles"])) != 6
            or p["reserve"]["default"] != "off"
            or p["reserve"]["owner_approval_required"] is not True
            or p["heldout"] != {"test": "locked", "rruff_cu1011": "locked", "decisions_before_opening": True}
            or p["runtime"]["cloud_authorized"] is not False):
        raise ValueError("V11 paired policy differs from the frozen 380+200 design or lost a gate")
    return p


def budget_hours(js_rate, erm_rate, validation_rate, *, include_reserve_scenario=False):
    """Conservative planning from separate measured JS/ERM and Validation rates."""
    if any(type(x) not in (float, int) or not math.isfinite(x) or x <= 0
           for x in (js_rate, erm_rate, validation_rate)):
        raise ValueError("finite positive JS, ERM and Validation rates required")
    p = load_plan()
    pair, e = p["pair"], p["epochs"]
    val_interval = pair["early_stop"]["validation_interval_epochs"]
    hpo_passes=0
    previous=0
    for target,candidates in p["hpo"]["rungs"]:
        hpo_passes+=candidates*((target-previous)//val_interval)
        previous=target
    val_passes=hpo_passes+2*(e["js"]//val_interval)
    hpo_epochs=e["hpo"]
    training_seconds = (
        (hpo_epochs + e["js"]) * pair["train_parents"] / js_rate
        + e["erm"] * pair["train_parents"] / erm_rate
    )
    validation_passes = val_passes
    epochs = e["base"]
    if include_reserve_scenario:
        reserve_epochs = e["reserve"]
        epochs += reserve_epochs
        reserve_pair_epochs = reserve_epochs
        training_seconds += reserve_pair_epochs * pair["train_parents"] / min(js_rate, erm_rate)
        validation_passes += reserve_epochs // val_interval
    return dict(epochs=epochs, validation_passes=validation_passes,
                includes_reserve_epochs=include_reserve_scenario,
                train_rates_parents_per_second={"js_conservative":js_rate,"erm_measured":erm_rate},
                validation_rate_profile_parent_pairs_per_second=validation_rate,
                estimated_hours_with_30pct_reserve=1.30/3600*(
                    training_seconds +
                    validation_passes*len(pair["validation_profiles"])*pair["validation_parents"]/validation_rate))


def paired_receipt_is_matched(js, erm):
    """Metadata guard for the base pair; artifact hashes still require readback."""
    p = load_plan()
    digest_fields = (
        "train_sha256", "validation_sha256", "simulator_sha256",
        "initial_state_sha256", "view_stream_sha256", "shared_recipe_sha256",
    )
    required = {"arm","lambda_js","seed","architecture","completed_epochs",
                "ce_on_both_views",*digest_fields}
    if not all(isinstance(row, dict) and required <= row.keys() for row in (js, erm)):
        return False
    epochs = js["completed_epochs"]
    return (
        js["arm"] == "js" and erm["arm"] == "erm"
        and type(js["lambda_js"]) in (int,float) and js["lambda_js"] in p["hpo"]["lambda_values"]
        and type(erm["lambda_js"]) in (int,float) and erm["lambda_js"] == p["pair"]["erm_js_weight"]
        and type(js["seed"]) is int and type(erm["seed"]) is int
        and js["seed"] == erm["seed"] == p["pair"]["seed"]
        and js["architecture"] in p["hpo"]["architectures"] and js["architecture"] == erm["architecture"]
        and js["ce_on_both_views"] is True and erm["ce_on_both_views"] is True
        and type(epochs) is int and type(erm["completed_epochs"]) is int
        and p["pair"]["early_stop"]["earliest_epoch"] <= epochs <= p["epochs"]["js"]
        and epochs % p["pair"]["early_stop"]["validation_interval_epochs"] == 0
        and epochs == erm["completed_epochs"]
        and all(isinstance(js[k], str) and re.fullmatch("[a-f0-9]{64}",js[k])
                and js[k] == erm[k] for k in digest_fields)
    )


def paired_should_stop(js_history, erm_history):
    """Apply the prospective common-stop rule to synthetic Val histories."""
    plan = load_plan()
    rule = plan["pair"]["early_stop"]
    cap = plan["epochs"]["js"]
    step = rule["validation_interval_epochs"]
    histories = (js_history, erm_history)
    if any(not isinstance(h, dict) or not h or any(type(e) is not int for e in h)
           for h in histories):
        raise ValueError("both arms require integer common validation epochs")
    latest = max(js_history)
    expected = set(range(step, latest + 1, step))
    if (not step <= latest <= cap or latest % step
            or any(set(h) != expected or any(type(v) not in (int, float)
                   or not math.isfinite(v) or not 0 <= v <= 1 for v in h.values())
                   for h in histories)):
        raise ValueError("both arms require complete matching synthetic validation histories")
    if latest == cap:
        return True
    first = rule["earliest_epoch"]
    if latest < first:
        return False

    def plateau_at(history):
        best, stalled = history[first], 0
        for e in range(first + step, latest + 1, step):
            if history[e] > best + rule["min_improvement"]:
                best, stalled = history[e], 0
            else:
                stalled += 1
        return stalled >= rule["patience_checks"]

    return all(plateau_at(h) for h in histories)


def reserve_recommendation(report):
    """Never schedule/approve training. Do not accept Test/RRUFF input."""
    fields = {"domain", "matched_exposure", "stable", "js_only_instability",
              "augmentation_evidence_gap", "profile_deltas", "recent_means"}
    if not isinstance(report, dict) or set(report) != fields or report["domain"] != "synthetic_validation":
        raise ValueError("reserve accepts only the predeclared synthetic Validation record")
    if any(type(report[k]) is not bool for k in
           ("matched_exposure", "stable", "js_only_instability", "augmentation_evidence_gap")):
        raise ValueError("explicit integrity flags required")
    p = load_plan()["reserve"]
    deltas, recent = report["profile_deltas"], report["recent_means"]
    if (not isinstance(deltas, list) or len(deltas) != 6
            or not isinstance(recent, list) or len(recent) != 3
            or any(type(x) not in (int, float) or not math.isfinite(x) or not -1 <= x <= 1
                   for x in deltas + recent)):
        raise ValueError("six profile deltas and three common-rung mean deltas required")
    mean = math.fsum(deltas)/6
    eps = p["practical_delta"]
    decisive_mixed = any(d >= eps for d in deltas) and any(d <= -eps for d in deltas)
    recent_reversal = any(d > 0 for d in recent) and any(d < 0 for d in recent)
    if not report["matched_exposure"] or not report["stable"]:
        proposal = "stop_audit"
    elif report["augmentation_evidence_gap"]:
        proposal = "aug_only"
    elif (abs(mean) <= eps or math.isclose(abs(mean),eps,rel_tol=0,abs_tol=1e-12)
          or decisive_mixed or recent_reversal):
        proposal = "paired_seed"
    elif report["js_only_instability"]:
        proposal = "js_repeat"
    else:
        proposal = "none"
    return dict(proposal=proposal, epochs_upper_bound=p["epochs_caps"].get(proposal, 0),
                authorized=False, domain="synthetic_validation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--js-rate", type=float)
    parser.add_argument("--erm-rate", type=float)
    parser.add_argument("--val-rate", type=float)
    parser.add_argument("--reserve-scenario", action="store_true")
    a = parser.parse_args()
    supplied=(a.js_rate,a.erm_rate,a.val_rate)
    if all(x is None for x in supplied) and not a.reserve_scenario:
        value = load_plan()
    elif all(x is not None for x in supplied):
        value = budget_hours(a.js_rate,a.erm_rate,a.val_rate,include_reserve_scenario=a.reserve_scenario)
    else:
        parser.error("budget estimate requires JS, ERM, and Validation throughput rates")
    print(json.dumps(value, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
