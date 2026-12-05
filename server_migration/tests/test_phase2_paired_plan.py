import json
import math
import os
from pathlib import Path
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from phase2_paired_plan import budget_hours, load_plan

ROOT = Path(__file__).resolve().parents[2]


def test_380_is_the_entire_current_plan():
    p = load_plan()
    assert p["epochs"] == dict(hpo=180, js=100, erm=100, total_cap=380)
    assert p["formal_launch_enabled"] is False
    assert "reserve" not in p and "reserve" not in p["epochs"]
    assert p["follow_on_training"]["planned"] is False
    assert len(p["hpo"]["architectures"]) * len(p["hpo"]["lambda_values"]) == 8
    assert p["pair"]["seed"] == 20261106 and p["pair"]["erm_js_weight"] == 0


def test_budget_estimator_covers_only_380_epochs():
    plan = budget_hours(500, 2000)
    assert plan["total_epoch_cap"] == 380 and plan["validation_passes"] == 38
    assert "includes_reserve_epochs" not in plan
    measured=budget_hours(500,2000,erm_rate=400)
    assert measured["total_epoch_cap"]==380 and measured["erm_rate_basis"]=="measured"
    assert measured["estimated_hours_with_30pct_headroom"]>plan["estimated_hours_with_30pct_headroom"]
    with pytest.raises(TypeError):
        budget_hours(500,2000,include_reserve_scenario=True)

    with pytest.raises(ValueError):
        budget_hours(float("nan"), 2000)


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
    assert json.loads(result.stdout)["epochs"]["total_cap"]==380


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
