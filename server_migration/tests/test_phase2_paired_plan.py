import json
import math
import os
from pathlib import Path
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from phase2_paired_plan import budget_hours, load_plan, reserve_recommendation

ROOT = Path(__file__).resolve().parents[2]


def test_380_is_the_only_base_and_reserve_is_disabled():
    p = load_plan()
    assert p["epochs"] == dict(hpo=180, js=100, erm=100, base=380, reserve=200, max_with_reserve=580)
    assert p["formal_launch_enabled"] is False
    assert p["reserve"]["default"] == "off"
    assert p["reserve"]["owner_approval_required"] is True
    assert len(p["hpo"]["architectures"]) * len(p["hpo"]["lambda_values"]) == 8
    assert p["pair"]["seed"] == 20261106 and p["pair"]["erm_js_weight"] == 0


def test_budget_does_not_include_disabled_reserve():
    base = budget_hours(500, 450, 2000)
    assert base["epochs"] == 380 and base["validation_passes"] == 38
    assert base["includes_reserve_epochs"] is False
    reserve=budget_hours(500,450,2000,include_reserve_scenario=True)
    assert reserve["epochs"] == 580 and reserve["validation_passes"]==58
    assert reserve["estimated_hours_with_30pct_reserve"]>base["estimated_hours_with_30pct_reserve"]
    with pytest.raises(ValueError):
        budget_hours(float("nan"), 450, 2000)


@pytest.mark.parametrize("diffs,expected", [
    ([.02] * 6, "none"),
    ([.004] * 6, "paired_seed"),
    ([.02] * 5 + [-.02], "paired_seed"),
    ([.012] * 6, "none"),
])
def test_reserve_uses_only_preregistered_validation_rules(diffs, expected):
    report = dict(domain="synthetic_validation", matched_exposure=True,
                  stable=True, js_only_instability=False, augmentation_evidence_gap=False,
                  profile_deltas=diffs, recent_means=[.012,.012,.012])
    assert reserve_recommendation(report)["proposal"] == expected
    assert reserve_recommendation(report)["authorized"] is False
    with pytest.raises(ValueError):
        reserve_recommendation(dict(report, domain="rruff"))
    with pytest.raises(ValueError):
        reserve_recommendation(dict(report, test_score=.8))


def test_stability_and_ablation_are_explicit_not_automatic():
    r = dict(domain="synthetic_validation", matched_exposure=True, stable=True,
             js_only_instability=False, augmentation_evidence_gap=False,
             profile_deltas=[.02]*6, recent_means=[.02,.02,.02])
    assert reserve_recommendation(dict(r, matched_exposure=False))["proposal"] == "stop_audit"
    assert reserve_recommendation(dict(r, augmentation_evidence_gap=True))["proposal"] == "aug_only"
    assert reserve_recommendation(dict(r, js_only_instability=True))["proposal"] == "js_repeat"
    assert reserve_recommendation(dict(r, recent_means=[.02,-.02,.02]))["proposal"] == "paired_seed"


@pytest.mark.parametrize("command", [
    ["server_migration/one_click_v11.py","--mode","run"],
    ["server_migration/one_click_v11.py","--mode","final"],
    ["server_migration/phase2_campaign.py","--campaign","absent.json","--output","unused"],
    ["server_migration/phase2_stage0.py","--output","unused","--max-minutes","5"],
    ["server_migration/phase2_delivery.py","score-rruff","--study","missing"],
    ["server_migration/phase2_delivery.py","score-test","--study","missing"],
])
def test_retired_cli_modes_refuse_before_input_or_device_access(command):
    result=subprocess.run([sys.executable,*command],cwd=ROOT,env={**os.environ,"CUDA_VISIBLE_DEVICES":"-1"},
                          capture_output=True,text=True)
    assert result.returncode != 0
    assert "380-epoch" in result.stdout+result.stderr
    assert not ROOT.joinpath("unused").exists()


def test_current_campaign_plan_is_read_only_and_displays_380():
    result=subprocess.run([sys.executable,"server_migration/phase2_campaign.py","--plan"],cwd=ROOT,
                          capture_output=True,text=True,check=True)
    assert json.loads(result.stdout)["epochs"]["base"]==380


def test_pair_compares_view_exposure_and_loss_not_seed_variance():
    from phase2_paired_plan import paired_receipt_is_matched
    common = {"seed":20261106,"architecture":"A2","train_sha256":"1"*64,
              "validation_sha256":"2"*64,"simulator_sha256":"3"*64,"initial_state_sha256":"4"*64,
              "view_stream_sha256":"5"*64,"shared_recipe_sha256":"6"*64,
              "ce_on_both_views":True,"completed_epochs":80}
    js = dict(common,arm="js",lambda_js=12)
    erm = dict(common,arm="erm",lambda_js=0)
    assert paired_receipt_is_matched(js,erm)
    assert not paired_receipt_is_matched(js,dict(erm,completed_epochs=90))
    assert not paired_receipt_is_matched(js,dict(erm,view_stream_sha256="7"*64))
    assert not paired_receipt_is_matched(js,dict(erm,lambda_js=12))
    assert not paired_receipt_is_matched(js,dict(erm,seed=20261107))


def test_early_stop_must_be_at_a_common_boundary_and_plateau_in_both_arms():
    from phase2_paired_plan import paired_should_stop
    js = {e:.7 for e in range(10,81,10)}
    erm = {e:.6 for e in range(10,81,10)}
    assert paired_should_stop(js,erm)
    assert not paired_should_stop(js,erm | {80:.62})
    with pytest.raises(ValueError):
        paired_should_stop(js,{k:v for k,v in erm.items() if k<80})
    assert paired_should_stop(js|{90:.71,100:.72},erm|{90:.61,100:.62})
