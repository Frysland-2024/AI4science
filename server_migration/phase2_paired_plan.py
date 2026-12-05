"""Read-only configuration and safeguards for the V11 380-only plan.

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
    expected = dict(hpo=180, js=100, erm=100, total_cap=380)
    if (p.get("schema") != "ai4science-v11-hpo-lite-380-only-plan-v2"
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
            or p.get("follow_on_training") != {
                "planned": False,
                "reconsideration": "requires a new owner decision and a separately revised plan"
            }
            or p["heldout"] != {"test": "locked", "rruff_cu1011": "locked", "decisions_before_opening": True}
            or p["runtime"]["cloud_authorized"] is not False):
        raise ValueError("V11 paired policy differs from the frozen 380-only plan or lost a gate")
    return p


def budget_hours(train_rate, validation_rate):
    """Uniform-rate planning for the 380-epoch cap; ERM rate is a proxy until measured."""
    if any(type(x) not in (float, int) or not math.isfinite(x) or x <= 0
           for x in (train_rate, validation_rate)):
        raise ValueError("finite positive rates required")
    p = load_plan()
    pair, e = p["pair"], p["epochs"]
    n = e["total_cap"]
    passes = n // pair["early_stop"]["validation_interval_epochs"]
    return dict(total_epoch_cap=n, validation_passes=passes,
                estimated_hours_with_30pct_headroom=1.30/3600*(
                    n*pair["train_parents"]/train_rate +
                    passes*len(pair["validation_profiles"])*pair["validation_parents"]/validation_rate))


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-rate", type=float)
    parser.add_argument("--val-rate", type=float)
    args = parser.parse_args()
    if args.train_rate is None and args.val_rate is None:
        value = load_plan()
    elif args.train_rate is not None and args.val_rate is not None:
        value = budget_hours(args.train_rate, args.val_rate)
    else:
        parser.error("budget estimate requires both throughput rates")
    print(json.dumps(value, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
