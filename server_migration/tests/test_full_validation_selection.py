import importlib.util
import json
import hashlib
import subprocess
import sys
import tempfile
import unittest
import types
from unittest import mock
from pathlib import Path
from types import SimpleNamespace

script=Path(__file__).resolve().parents[1]/"one_click_v11.py"
sys.path.insert(0,str(script.parent))
spec=importlib.util.spec_from_file_location("v11full",script)
mod=importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

def fixture_science_contract(**extra):
    base={
        "schema":"v11_154975_gradient_informed_three_parameter_v3",
        "payload_contract_version":"v11-laptop-gradient-portable-20261110.12",
        "implementation_sha256":{"runner":"fixture"},
        "source_manifest_sha256":"fixture",
        "simulator_config_sha256":"fixture",
        "training_rows":108483,"training_parents":108478,
        "architecture_presets":{},"fixed_optimizer":{"learning_rate":2e-4},
        "batch_size_parents":16,"sampling_mode":"epoch_shuffle",
        "training_precision":"bf16_if_supported_else_fp32",
        "gradient_gate_contract":{"warmup_min_parent_epochs":5},
    }
    return {**base,**extra}


class ValidationSelection(unittest.TestCase):
    def test_hpo_session_budget_pauses_at_optimizer_step_and_keeps_trial_incomplete(self):
        with mock.patch.object(mod.time,"monotonic",return_value=101.0):
            snapshots=[]
            with self.assertRaises(mod.V11BudgetPause):
                mod.pause_v11_at_safe_boundary(100.0,75,70,
                                              lambda:snapshots.append(75))
            self.assertEqual(snapshots,[75])
            with self.assertRaises(mod.V11BudgetPause):
                mod.pause_v11_at_safe_boundary(100.0,75,75,
                                              lambda:snapshots.append(0))
            self.assertEqual(snapshots,[75])
            mod.pause_v11_at_safe_boundary(120.0,75,70,
                                          lambda:snapshots.append(0))
            self.assertEqual(snapshots,[75])

    def test_stage0_budget_estimate_counts_eight_train_trials_and_confirmation(self):
        expected_train=108478*(8*50+2*100)
        expected_val=23245*6*(8*5+2*10)
        hours=mod.estimate_cuifa_hpo_gpu_hours(1000,2000,trials=8)
        self.assertAlmostEqual(hours,1.3*(expected_train/1000+expected_val/2000)/3600)
        self.assertGreater(mod.estimate_cuifa_hpo_gpu_hours(
            1000,2000,trials=8,hpo_steps=678000),hours)
        for bad in (0,float("nan"),-20):
            with self.assertRaises(ValueError):
                mod.estimate_cuifa_hpo_gpu_hours(bad,2000)

    def test_stage0_evidence_and_separate_approval_fail_closed(self):
        from datetime import datetime,timezone
        with tempfile.TemporaryDirectory() as t:
            base=Path(t)
            science=fixture_science_contract(
                implementation_sha256={"server_migration/one_click_v11.py":"a"*64},
                max_new_trials=8,
                hpo_steps=339000,confirmation_steps=678000,
                eval_interval_steps=67800)
            checks={}
            for name in ("peak_cache","cuda_train","full_validation",
                         "resume_parity","throughput"):
                log=base/(name+".json")
                log.write_text(json.dumps({"status":"PASS","check":name}),encoding="utf-8")
                checks[name]={"status":"PASS","path":log.name,
                              "sha256":hashlib.sha256(log.read_bytes()).hexdigest()}
            stage={"schema":"ai4science-cuifa-stage0-v1","status":"PASS",
                   "hostname":"CUIFA-RTX","gpu_name":"RTX 4070 Ti SUPER",
                   "batch_size_parents":16,"validation_parent_count":23245,
                   "validation_profile_count":6,
                   "runner_sha256":"a"*64,
                   "science_identity_sha256":mod.gradient_science_identity(science),
                   "source_manifest_sha256":"fixture",
                   "simulator_config_sha256":"fixture",
                   "completed_at_utc":datetime.now(timezone.utc).isoformat(),
                   "train_parents_per_second":1000,
                   "validation_profile_parents_per_second":2000,
                   "checks":checks}
            receipt=base/"receipt.json"
            approval_file=base/"approval.json"
            receipt.write_text(json.dumps(stage),encoding="utf-8")
            approval={"schema":"ai4science-v11-hpo-approval-v1",
                      "decision":"APPROVE_CUIFA_V11_HPO",
                      "stage0_receipt_sha256":hashlib.sha256(receipt.read_bytes()).hexdigest(),
                      "runner_sha256":"a"*64,
                      "approved_by":"owner","approved_gpu_hours":100}
            approval_file.write_text(json.dumps(approval),encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError,"required"):
                mod.verify_cuifa_stage0_approval(None,None,science,
                                                  expected_host="CUIFA-RTX",
                                                  expected_gpu="RTX 4070 Ti SUPER")
            passed=mod.verify_cuifa_stage0_approval(
                receipt,approval_file,science,
                expected_host="CUIFA-RTX",expected_gpu="RTX 4070 Ti SUPER")
            self.assertEqual(passed["status"],"PASS")
            self.assertLess(passed["estimated_hpo_plus_confirmation_gpu_hours"],100)
            # New target machines need their own complete, SHA-bound evidence and approval.
            for gpu in ("NVIDIA GeForce RTX 3090", "NVIDIA GeForce RTX 4090"):
                stage.update(schema="ai4science-target-stage0-v1", hostname="CLOUD-01", gpu_name=gpu)
                receipt.write_text(json.dumps(stage), encoding="utf-8")
                approval.update(decision="APPROVE_V11_HPO",
                                stage0_receipt_sha256=hashlib.sha256(receipt.read_bytes()).hexdigest())
                approval_file.write_text(json.dumps(approval), encoding="utf-8")
                self.assertEqual(mod.verify_cuifa_stage0_approval(
                    receipt, approval_file, science, expected_host="CLOUD-01", expected_gpu=gpu)["status"], "PASS")
                with self.assertRaisesRegex(RuntimeError, "host"):
                    mod.verify_cuifa_stage0_approval(
                        receipt, approval_file, science, expected_host="CLOUD-01", expected_gpu="different GPU")
            stage.update(schema="ai4science-cuifa-stage0-v1", hostname="CUIFA-RTX", gpu_name="RTX 4070 Ti SUPER")
            receipt.write_text(json.dumps(stage), encoding="utf-8")
            approval.update(decision="APPROVE_CUIFA_V11_HPO",
                            stage0_receipt_sha256=hashlib.sha256(receipt.read_bytes()).hexdigest())
            approval_file.write_text(json.dumps(approval), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError,"host"):
                mod.verify_cuifa_stage0_approval(
                    receipt,approval_file,science,expected_host="WRONG-PC",
                    expected_gpu="RTX 4070 Ti SUPER")
            approval["approved_gpu_hours"]=1
            approval_file.write_text(json.dumps(approval),encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError,"estimated"):
                mod.verify_cuifa_stage0_approval(
                    receipt,approval_file,science,expected_host="CUIFA-RTX",
                    expected_gpu="RTX 4070 Ti SUPER")
            approval["approved_gpu_hours"]=100
            approval_file.write_text(json.dumps(approval),encoding="utf-8")
            (base/"throughput.json").write_text("TAMPERED",encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError,"hash mismatch"):
                mod.verify_cuifa_stage0_approval(
                    receipt,approval_file,science,expected_host="CUIFA-RTX",
                    expected_gpu="RTX 4070 Ti SUPER")

    def test_final_authorization_is_separate_and_binds_all_inputs(self):
        with tempfile.TemporaryDirectory() as t:
            base = Path(t)
            receipt, recommendation, contract_file, approval = [base / x for x in
                ("stage.json", "recommendation.json", "contract.json", "final_approval.json")]
            for p in (receipt, recommendation, contract_file):
                p.write_text(p.name, encoding="utf-8")
            data = {"schema": "ai4science-v11-final-approval-v1", "decision": "APPROVE_V11_FINAL",
                    "approved_by": "owner", "stage0_receipt_sha256": mod.digest(receipt),
                    "recommendation_sha256": mod.digest(recommendation),
                    "contract_sha256": mod.digest(contract_file)}
            approval.write_text(json.dumps(data), encoding="utf-8")
            self.assertEqual(mod.verify_final_approval(approval, receipt, recommendation, contract_file)["status"], "PASS")
            for artifact in (receipt, recommendation, contract_file):
                previous = artifact.read_text(encoding="utf-8")
                artifact.write_text("tampered", encoding="utf-8")
                with self.assertRaisesRegex(RuntimeError, "Final training blocked"):
                    mod.verify_final_approval(approval, receipt, recommendation, contract_file)
                artifact.write_text(previous, encoding="utf-8")
            data["decision"] = "APPROVE_V11_HPO"
            approval.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "Final training blocked"):
                mod.verify_final_approval(approval, receipt, recommendation, contract_file)

    def test_budget_only_payload_cache_transition_is_fail_closed(self):
        previous={
            "payload_contract_version":"v11-parent-epoch-microbatch-20261109.7",
            "render_source_sha256":{"physics":"unchanged-hash"},
            "source_manifest_sha256":"same-train-validation-manifest",
            "simulation_config_sha256":"same-simulator",
            "parent_count":23245,
            "profiles":["ood_noise","ood_texture"],
        }
        current={**previous,"payload_contract_version":"v11-parent-epoch-budget-20261109.8"}
        self.assertTrue(mod.legacy_validation_panel_identity_compatible(previous,current))
        self.assertFalse(mod.legacy_validation_panel_identity_compatible(
            {**previous,"render_source_sha256":{"physics":"changed"}},current))
        self.assertFalse(mod.legacy_validation_panel_identity_compatible(
            previous,{**current,"parent_count":23244}))
        self.assertFalse(mod.legacy_validation_panel_identity_compatible(
            previous,{**current,"simulation_config_sha256":"changed"}))
        self.assertFalse(mod.legacy_validation_panel_identity_compatible(
            {**previous,"payload_contract_version":"unexpected"},current))
        self.assertFalse(mod.legacy_validation_panel_identity_compatible(
            previous,{**current,"payload_contract_version":"v11-future"}))

    def test_reject_legacy_four_dim_hpo_schema(self):
        with self.assertRaisesRegex(ValueError,"lambda_js, middle_stride, kernel_size"):
            mod.resolve_v11_trial_params({
                "learning_rate":2e-4,"lambda_js":60.0,
                "weight_decay":1e-4,"scheduler":"cosine_5pct_floor"})

    def test_focused_v11_science_choices_and_fixed_training_recipe(self):
        self.assertEqual(list(mod.V11_ARCHITECTURES), ["A0","A1","A2","A3"])
        self.assertEqual(mod.V11_FIXED_OPTIMIZER,
                         {"learning_rate":2e-4,"weight_decay":1e-4,
                          "scheduler":"cosine_5pct_floor"})
        for architecture,(strides,kernel) in mod.V11_ARCHITECTURES.items():
            chosen=mod.v11_architecture_trial_params(architecture,60.0)
            resolved=mod.resolve_v11_trial_params(chosen)
            self.assertEqual(resolved["learning_rate"],2e-4)
            self.assertEqual(resolved["weight_decay"],1e-4)
            self.assertEqual(resolved["architecture"],architecture)
            self.assertEqual(len(chosen),3)
            from xrd_robustness.models.ml4pxrd_resnet1d import (
                ML4PXRDResNet1DConfig, ML4PXRDResNet1D)
            config=mod.v11_model_config(chosen,ML4PXRDResNet1DConfig)
            self.assertEqual(config.stage_transition_strides,strides)
            self.assertEqual(config.residual_kernel_size,kernel)
            model=ML4PXRDResNet1D(config)
            self.assertEqual(model.stages[2][0].conv1.stride,strides[1])
            self.assertEqual(model.stages[2][0].conv1.kernel_size,kernel)
            self.assertEqual(model.embedding.in_features,
                             model.final_channels*model.final_length)
        baseline=ML4PXRDResNet1D(ML4PXRDResNet1DConfig(model_id="18"))
        tuned=ML4PXRDResNet1D(mod.v11_model_config(
            mod.v11_architecture_trial_params("A0",60.0),ML4PXRDResNet1DConfig))
        self.assertEqual(baseline.parameter_count,13008839)
        self.assertEqual(baseline.parameter_count,tuned.parameter_count)
        for bad in ({"lambda_js":60.0,"middle_stride":3,"kernel_size":9},
                    {"lambda_js":60.0,"middle_stride":4,"kernel_size":9,"learning_rate":1e-4},
                    {"lambda_js":float("nan"),"middle_stride":4,"kernel_size":9},
                    {"lambda_js":200.0,"middle_stride":4,"kernel_size":9}):
            with self.assertRaises(ValueError):
                mod.resolve_v11_trial_params(bad)

    def test_cached_validation_panels_reuse_after_training_only_version_bump(self):
        old={"payload_contract_version":"v11-parent-epoch-microbatch-20261109.7",
             "render_source_sha256":{"physics":"same"},"parent_count":23245}
        new={**old,"payload_contract_version":"v11-focused-science-cpu-20261109.9"}
        self.assertTrue(mod.legacy_validation_panel_identity_compatible(old,new))
        intermediate={**old,"payload_contract_version":"v11-parent-epoch-budget-20261109.8"}
        self.assertTrue(mod.legacy_validation_panel_identity_compatible(intermediate,new))
        self.assertFalse(mod.legacy_validation_panel_identity_compatible(
            {**old,"render_source_sha256":{"physics":"changed"}},new))

    def test_first_whole_train_R_range_reinstated_with_v9_R_anchor(self):
        ratio=0.06817264222714081
        window=mod.derive_train_only_js_range(ratio)
        self.assertEqual(window["low"],3.0)
        self.assertAlmostEqual(window["high"],29.337281564301204,places=7)
        self.assertAlmostEqual(window["anchor"]*ratio,1.754115194414842,places=9)
        self.assertAlmostEqual(window["reference_R_range"][0],3.0*ratio,places=9)
        self.assertAlmostEqual(window["reference_R_range"][1],2.0,places=9)
        self.assertTrue(window["R_upper_is_hpo_design_target_not_safety_law"])
        self.assertTrue(3.0<window["anchor"]<window["high"])
        # Cross-run R is a REFERENCE calibration, not a claim that A1/A2/A3
        # will have the same physical gradient ratio as learned A0.
        v9=mod.derive_train_only_js_range(0.029235)
        self.assertAlmostEqual(v9["anchor"],60.0,delta=0.01)
        for bad in (0.0,float("nan"),1e-12,1e5):
            with self.assertRaises(ValueError):
                mod.derive_train_only_js_range(bad)

    def test_frozen_train_report_hash_is_stable_across_lf_and_crlf(self):
        reports=(
            ("gradient_gate_v11_train_108478.json",
             mod.V11_ORIGINAL_WHOLE_TRAIN_REPORT_SHA),
            ("gradient_gate_v11_v9style_train_108478.json",
             mod.V11_SUPPLEMENTARY_SAFETY_REPORT_SHA),
        )
        with tempfile.TemporaryDirectory() as tmp:
            for filename,expected in reports:
                original=(mod.ROOT/"server_migration"/filename).read_bytes()
                lf=original.replace(b"\r\n",b"\n").replace(b"\r",b"\n")
                crlf=lf.replace(b"\n",b"\r\n")
                for ending,payload in (("lf",lf),("crlf",crlf)):
                    path=Path(tmp)/f"{filename}.{ending}"
                    path.write_bytes(payload)
                    self.assertEqual(mod.digest_crlf_normalized(path),expected)

    def test_r_first_gate_is_built_only_from_immutable_laptop_train_reports(self):
        gate=mod.make_r_reference_gate_from_frozen_reports(fixture_science_contract())
        ratio=gate["median_per_batch_js_ce_gradient_ratio"]
        self.assertAlmostEqual(ratio,0.06817264222714081)
        self.assertEqual(gate["parents_scanned"],108478)
        self.assertEqual(gate["batches_scanned"],6780)
        self.assertEqual(gate["reference_whole_train_gradient_sha256"],
                         mod.V11_ORIGINAL_WHOLE_TRAIN_REPORT_SHA)
        self.assertEqual(gate["supporting_v9style_safety_sha256"],
                         mod.V11_SUPPLEMENTARY_SAFETY_REPORT_SHA)
        self.assertAlmostEqual(gate["lambda_window"]["high"],29.337281564301204)
        self.assertAlmostEqual(gate["lambda_window"]["anchor"]*ratio,
                               mod.V9_SELECTED_REFERENCE_R)
        self.assertEqual(gate["v9style_train_safety_audit"]["sampled_train_parents"],704)
        self.assertTrue(gate["training_only"])
        self.assertFalse(gate["validation_access"])

    def test_v9_style_train_only_combined_gradient_safety_is_direction_aware(self):
        # CE=(1,0), JS=(-0.01,1) is a transparent two-vector test;
        # lambda>2 gradient influence alone must not imply rejection.
        import math
        raw_ratio=math.hypot(-0.01,1.0)
        cosine=-0.01/raw_ratio
        for lam in (0.3,3.,30.,60.):
            result=mod.v9style_combined_gradient_metrics(raw_ratio,cosine,lam)
            expected=(1.0-0.01*lam,lam)
            expected_norm=math.hypot(*expected)
            self.assertAlmostEqual(result["combined_to_ce_gradient_ratio"],expected_norm)
            self.assertAlmostEqual(result["combined_ce_cosine"],expected[0]/expected_norm)
        self.assertGreater(mod.v9style_combined_gradient_metrics(
            raw_ratio,cosine,60.)["weighted_js_ce_ratio"],2.0)
        with self.assertRaises(ValueError):
            mod.v9style_combined_gradient_metrics(0.,0.,30.)
        with self.assertRaises(ValueError):
            mod.v9style_combined_gradient_metrics(0.1,float("nan"),30.)

    def test_v9_safety_report_cannot_pass_misaligned_or_explosive_probe(self):
        safe={"training_only":True,"validation_access":False,"batches":44,
              "sampled_train_parents":704,"sampled_train_ids_sha256":"a"*64,
              "lambda_probes":[{"lambda_js":lam,"status":"PASS","n_batches":44,
                                "median_combined_ce_cosine":0.5,
                                "p10_combined_ce_cosine":0.02,
                                "max_combined_to_ce_ratio":40.}
                               for lam in (0.3,3.,30.,60.)]}
        self.assertTrue(mod.validate_v9style_safety(safe))
        bad=json.loads(json.dumps(safe))
        bad["lambda_probes"][-1]["median_combined_ce_cosine"]=-0.1
        with self.assertRaisesRegex(RuntimeError,"safety failed"):
            mod.validate_v9style_safety(bad)
        bad=json.loads(json.dumps(safe))
        bad["lambda_probes"][-1]["max_combined_to_ce_ratio"]=60.
        with self.assertRaisesRegex(RuntimeError,"safety failed"):
            mod.validate_v9style_safety(bad)
        with self.assertRaisesRegex(RuntimeError,"probes not locked"):
            mod.validate_v9style_safety({**safe,"lambda_probes":safe["lambda_probes"][:-1]})

    def test_three_knobs_and_gradient_bound_2x2_architecture_contrasts(self):
        gate={"lambda_window":{"low":5.0,"high":80.0}}
        good=mod.v11_architecture_trial_params("A2",60.0)
        self.assertTrue(mod.assert_gradient_lambda(good,gate))
        for bad in (4.0,81.0):
            with self.assertRaisesRegex(RuntimeError,"outside frozen"):
                mod.assert_gradient_lambda({**good,"lambda_js":bad},gate)
        controls=[types.SimpleNamespace(
            params=mod.v11_architecture_trial_params(arch,60.0),
            state="COMPLETE",value=score) for arch,score in
            [("A0",0.70),("A1",0.72),("A2",0.71),("A3",0.69)]]
        evidence=mod.architecture_peak_preservation_screen(
            controls,expected_lambda=60.0)
        self.assertAlmostEqual(evidence["stride_2_vs_4_at_kernel9"],0.02)
        self.assertAlmostEqual(evidence["kernel_5_vs_9_at_stride2"],-0.01)
        with self.assertRaisesRegex(RuntimeError,"not comparable"):
            mod.architecture_peak_preservation_screen(
                [*controls[:3],controls[0]],expected_lambda=60.0)

    def test_train_state_requires_recent_learning_stability(self):
        history=[{"epoch":i,"accuracy":0.45,"mean_ce":v}
                 for i,v in enumerate((1.50,1.40,1.30,1.28,1.26),start=1)]
        self.assertTrue(mod.train_state_ready(history))
        self.assertFalse(mod.train_state_ready(history[:4]))
        self.assertFalse(mod.train_state_ready(
            history[:-1]+[{"epoch":5,"accuracy":0.45,"mean_ce":1.0}]))
        self.assertFalse(mod.train_state_ready(
            history[:-1]+[{"epoch":5,"accuracy":0.10,"mean_ce":1.26}]))
        # 20 full warmup epochs and excellent Train fit are evidence of a
        # learned reference, even when CE is still improving quickly.
        epoch20=[{"epoch":i,"accuracy":0.90,"mean_ce":0.3}
                 for i in range(1,19)]
        epoch20.extend([
            {"epoch":19,"accuracy":0.99877,"mean_ce":0.11147},
            {"epoch":20,"accuracy":0.99387,"mean_ce":0.08357},
        ])
        self.assertTrue(mod.train_state_ready(epoch20))
        self.assertFalse(mod.train_state_ready(
            epoch20[:-1]+[{"epoch":20,"accuracy":0.60,"mean_ce":0.08357}]))
        self.assertFalse(mod.train_state_ready(
            epoch20[:-1]+[{"epoch":20,"accuracy":0.99387,"mean_ce":0.5}]))

    def test_train_only_gate_requires_real_learned_state_and_all_train_parents(self):
        parents=[types.SimpleNamespace(material_id=f"train_{i:06}") for i in range(108478)]
        contract=fixture_science_contract()
        gate={"status":"TRAIN_ONLY_GRADIENT_GATE_PASS",
              "science_identity_sha256":mod.gradient_science_identity(contract),
              "training_only":True,"validation_access":False,
              "batches_scanned":6780,"full_train_expected_batches":6780,
              "whole_train_coverage_verified":True,"learned_state_stable":True,
              "median_batch_trunk_cosine":-0.2,"q10_batch_trunk_cosine":-0.5,
              "q90_batch_trunk_cosine":0.4,"full_train_trunk_cosine":-0.1,
              "full_train_whole_model_cosine":0.15,
              "training_parent_ids_sha256":hashlib.sha256(
                  "\n".join(p.material_id for p in parents).encode()).hexdigest(),
              "parents_scanned":len(parents),"warmup_parent_epochs":5,
              "warmup_train_parent_count":20480,
              "warmup_train_parent_ids_sha256":"a"*64,
              "learned_state_accuracy":0.40,"learned_state_ce":1.5,
              "median_per_batch_js_ce_gradient_ratio":0.029235,
              "lambda_window":mod.derive_train_only_js_range(0.029235),
              "reference_whole_train_gradient_sha256":mod.V11_ORIGINAL_WHOLE_TRAIN_REPORT_SHA,
              "supporting_v9style_safety_sha256":mod.V11_SUPPLEMENTARY_SAFETY_REPORT_SHA,
              "v9style_train_safety_audit":{
                  "training_only":True,"validation_access":False,
                  "sampled_train_parents":704,"batches":44,
                  "sampled_train_ids_sha256":"b"*64,
                  "lambda_probes":[{"lambda_js":weight,"status":"PASS","n_batches":44,
                                    "median_combined_ce_cosine":0.6,
                                    "p10_combined_ce_cosine":0.1,
                                    "max_combined_to_ce_ratio":10.0}
                                    for weight in (0.3,3.,30.,60.)]}}
        self.assertEqual(mod.validate_train_only_gradient_gate(
            gate,contract,parents),gate["lambda_window"])
        with self.assertRaisesRegex(RuntimeError,"whole|coverage|identity|parent"):
            mod.validate_train_only_gradient_gate(
                {**gate,"parents_scanned":108477},contract,parents)
        with self.assertRaisesRegex(RuntimeError,"before meaningful learning"):
            mod.validate_train_only_gradient_gate(
                {**gate,"learned_state_accuracy":0.1},contract,parents)
        with self.assertRaisesRegex(RuntimeError,"incomplete cohort"):
            mod.validate_train_only_gradient_gate(
                {**gate,"batches_scanned":1280},contract,parents)
        with self.assertRaisesRegex(RuntimeError,"supplementary"):
            mod.validate_train_only_gradient_gate(
                {**gate,"supporting_v9style_safety_sha256":"0"*64},contract,parents)
        with self.assertRaisesRegex(RuntimeError,"contract"):
            mod.validate_train_only_gradient_gate(
                gate,fixture_science_contract(schema="different"),parents)

    def test_optuna_multivariate_tpe_proposes_three_bounded_knobs(self):
        try:
            import optuna
        except ImportError:
            self.skipTest("Optuna not installed in this test environment")
        optuna.logging.set_verbosity(optuna.logging.ERROR)
        gate=mod.derive_train_only_js_range(0.029235)
        study=optuna.create_study(
            sampler=optuna.samplers.TPESampler(
                seed=20261103,n_startup_trials=4,multivariate=True))
        for arch in mod.V11_ARCHITECTURES:
            study.enqueue_trial(mod.v11_architecture_trial_params(
                arch,gate["anchor"]))
        for _ in range(8):
            t=study.ask()
            params={"lambda_js":t.suggest_float(
                        "lambda_js",gate["low"],gate["high"],log=True),
                    "middle_stride":t.suggest_categorical("middle_stride",[2,4]),
                    "kernel_size":t.suggest_categorical("kernel_size",[5,9])}
            self.assertTrue(mod.assert_gradient_lambda(
                params,{"lambda_window":gate}))
            study.tell(t,0.7+(params["middle_stride"]==2)*0.01
                       +(params["kernel_size"]==9)*0.02)
        self.assertEqual(len(study.trials),8)
        self.assertEqual({mod.resolve_v11_trial_params(t.params)["architecture"]
                          for t in study.trials[:4]},set(mod.V11_ARCHITECTURES))

    def fixture(self,root):
        rows=[];recs=[]
        for i in range(7):
            for split in ("train","validation"):
                mid=f"{split}_{i:02d}"
                rows.append({"material_id":mid,"split":split,"label":i,
                             "parent_structure_id":f"{split}_parent_{i}"})
                recs.append(SimpleNamespace(material_id=mid,split=split,label=i))
        rows.append({"material_id":"validation_03_alias","split":"validation","label":3,
                     "parent_structure_id":"validation_parent_3"})
        recs.append(SimpleNamespace(material_id="validation_03_alias",split="validation",label=3))
        p=root/"rows.jsonl"
        self.save(p,rows)
        return p,rows,recs

    def save(self,path,rows):
        path.write_text("".join(json.dumps(row)+"\n" for row in rows),encoding="utf-8")

    def select(self,path,recs):
        return mod.full_parent_disjoint_records(path,recs,
            expected_rows={"train":7,"validation":8},
            expected_parents={"train":7,"validation":7})

    def test_full_coverage_dedup_hash_repeat(self):
        with tempfile.TemporaryDirectory() as tmp:
            path,rows,recs=self.fixture(Path(tmp))
            train,val,audit=self.select(path,recs)
            self.assertEqual(len(train),7)
            self.assertEqual(len(val),7)
            self.assertEqual({r.label for r in val},set(range(7)))
            self.assertEqual(audit["deduplicated_aliases"]["validation"],1)
            self.assertEqual(audit["validation_mode"],"FULL_PARENT_DISJOINT")
            self.assertIn("validation_03",{r.material_id for r in val})
            self.assertEqual(audit["frozen_parent_mapping_sha256"],
                             self.select(path,recs)[2]["frozen_parent_mapping_sha256"])

    def test_parent_leakage_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path,rows,recs=self.fixture(Path(tmp))
            rows[9]["parent_structure_id"]="train_parent_1"
            self.save(path,rows)
            with self.assertRaisesRegex(ValueError,"Cross-split parent"):
                self.select(path,recs)

    def test_alias_label_conflict_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path,rows,recs=self.fixture(Path(tmp))
            rows[-1]["label"]=4
            recs[-1].label=4
            self.save(path,rows)
            with self.assertRaisesRegex(ValueError,"Conflicting labels"):
                self.select(path,recs)

    def test_missing_rows_rejected_not_resampled(self):
        with tempfile.TemporaryDirectory() as tmp:
            path,rows,recs=self.fixture(Path(tmp))
            rows.pop(0);recs.pop(0)
            self.save(path,rows)
            with self.assertRaisesRegex(ValueError,"Frozen split row count"):
                self.select(path,recs)

    def test_study_lock_rejects_same_process_reentry_and_releases(self):
        with tempfile.TemporaryDirectory() as tmp:
            lock=Path(tmp)/"study.lock"
            with mod.exclusive_file_lock(lock):
                with self.assertRaisesRegex(RuntimeError,"already held"):
                    with mod.exclusive_file_lock(lock):
                        pass
                probe=(
                    "import sys\n"
                    "sys.path.insert(0,sys.argv[1])\n"
                    "from one_click_v11 import exclusive_file_lock\n"
                    "try:\n"
                    "    with exclusive_file_lock(sys.argv[2]): print('ACQUIRED')\n"
                    "except RuntimeError: print('BLOCKED')\n"
                )
                child=subprocess.run(
                    [sys.executable,"-c",probe,str(script.parent),str(lock)],
                    capture_output=True,text=True,timeout=10,check=True,
                )
                self.assertEqual(child.stdout.strip(),"BLOCKED")
            with mod.exclusive_file_lock(lock):
                self.assertTrue(lock.is_file())

    def test_completed_trial_reuse_checks_contract_and_checkpoint_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            study=Path(tmp)
            name="hpo_000"
            root=study/"trials"/name
            root.mkdir(parents=True)
            params={"lambda_js":60.0,"middle_stride":4,"kernel_size":9}
            args=SimpleNamespace(batch_size=16,eval_every=100)
            contract_sha="c"*64
            panel_sha="a"*64
            cfg={"params":params,"seed":123,"max_steps":100,
                 "batch_size":args.batch_size,"eval_every":args.eval_every,
                 "microbatch_size":16,"sampling_mode":"random_batch",
                 "sim_config_sha256":mod.digest(mod.XRD/"configs/simulation.v11_tch_pseudo_voigt.json"),
                 "validation_mode":"FULL_PARENT_DISJOINT","validation_parent_count":23245,
                 "training_parent_count":108478,"validation_panel_index_sha256":panel_sha,
                 "experiment_contract_sha256":contract_sha}
            (root/"contract.json").write_text(json.dumps(cfg),encoding="utf-8")
            best=b"chosen checkpoint";last=b"latest checkpoint"
            (root/"best.pt").write_bytes(best);(root/"last.pt").write_bytes(last)
            row={"status":"completed","name":name,"seed":123,"parameters":params,
                 "completed_steps":100,"validation_unique_parents":23245,
                 "profiles":list(mod.VALIDATION_OOD_PROFILES),
                 "best_validation_ood_macro_f1":0.71,
                 "best_checkpoint_sha256":__import__("hashlib").sha256(best).hexdigest(),
                 "last_checkpoint_sha256":__import__("hashlib").sha256(last).hexdigest()}
            (root/"result.json").write_text(json.dumps(row),encoding="utf-8")
            checked=mod.validate_completed_trial_artifacts(
                study,name,params,123,100,args,contract_sha,panel_sha,expected_score=0.71)
            self.assertEqual(checked["status"],"completed")
            (root/"best.pt").write_bytes(b"altered")
            with self.assertRaisesRegex(RuntimeError,"checkpoint hash mismatch"):
                mod.validate_completed_trial_artifacts(
                    study,name,params,123,100,args,contract_sha,panel_sha)

    def test_validation_panels_reuse_mmap_hashes_and_fail_closed_on_corruption(self):
        import numpy as np
        records=[SimpleNamespace(material_id=f"validation_{i}",label=i) for i in range(2)]
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            fake_xrd=root/"xrd_robustness"
            cache=fake_xrd/"data"/"merged_154975_v11"
            config=fake_xrd/"configs"/"simulation.v11_tch_pseudo_voigt.json"
            (cache).mkdir(parents=True)
            config.parent.mkdir(parents=True)
            manifest=cache/"training_records.v1.jsonl"
            manifest.write_text("synthetic frozen manifest\n",encoding="utf-8")
            config.write_text("synthetic config\n",encoding="utf-8")
            study=root/"study"
            panel_root=study/"validation_panels_v11"
            panel_root.mkdir(parents=True)
            render_sources=(
                "server_migration/v11_prefetch.py",
                "server_migration/verify_peak_cache.py",
                "xrd_robustness/src/xrd_robustness/physics.py",
                "xrd_robustness/src/xrd_robustness/simulator_v11.py",
                "xrd_robustness/src/xrd_robustness/peak_cache.py",
                "xrd_robustness/src/xrd_robustness/training/runner.py",
            )
            cache_source={"manifest_sha256":"m"*64,"aggregate_cache_sha256":"a"*64}
            ids_sha=__import__("hashlib").sha256(
                "\n".join(record.material_id for record in records).encode("utf-8")
            ).hexdigest()
            identity={
                "version":"v11-full-validation-dual-view-cache-v1",
                "payload_contract_version":mod.PAYLOAD_CONTRACT_VERSION,
                "render_source_sha256":{name:"f"*64 for name in render_sources},
                "source_manifest_sha256":mod.digest(manifest),
                "validation_peak_cache_source":cache_source,
                "simulation_config_sha256":mod.digest(config),
                "parent_ids_sha256":ids_sha,"parent_count":2,
                "render_epoch":0,"render_step":0,"render_seed":20260721,
                "profiles":list(mod.VALIDATION_OOD_PROFILES),
                "data_shape":[2,3501],"dtype":"float32",
                "meaning":"simulated Validation only, no Test or RRUFF",
            }
            entries={}
            for index,profile in enumerate(mod.VALIDATION_OOD_PROFILES):
                paths=[panel_root/(profile+".first.npy"),panel_root/(profile+".second.npy")]
                np.save(paths[0],np.full((2,3501),index,dtype=np.float32))
                np.save(paths[1],np.full((2,3501),index+1,dtype=np.float32))
                entries[profile]={"sha256":[mod.digest(path) for path in paths],
                                  "n_parents":2,"profile":profile}
            index_path=panel_root/"panel_index.json"
            index_path.write_text(json.dumps({"identity":identity,"entries":entries}),encoding="utf-8")
            sim={"profiles":list(mod.VALIDATION_OOD_PROFILES)}
            libs=(np,None,None,None,None,None,None,None,None,object(),None)
            with mock.patch.object(mod,"XRD",fake_xrd), \
                 mock.patch.object(mod,"audit_validation_peak_inputs",return_value=cache_source), \
                 mock.patch.object(mod,"implementation_fingerprints",return_value={
                     name:"f"*64 for name in render_sources
                 }):
                panels,index_sha=mod.prepare_validation_panels(
                    records,{},sim,libs,study,expected_parents=2)
                self.assertEqual(index_sha,mod.canonical_digest(json.loads(index_path.read_text(encoding="utf-8"))))
                self.assertIsInstance(panels[mod.VALIDATION_OOD_PROFILES[0]][0],np.memmap)
                self.assertFalse(panels[mod.VALIDATION_OOD_PROFILES[0]][0].flags.writeable)
                del panels
                with mod.exclusive_file_lock(panel_root/".prepare.lock"):
                    with self.assertRaisesRegex(RuntimeError,"already held"):
                        mod.prepare_validation_panels(records,{},sim,libs,study,expected_parents=2)
                corrupted=panel_root/(mod.VALIDATION_OOD_PROFILES[0]+".first.npy")
                np.save(corrupted,np.full((2,3501),9,dtype=np.float32))
                with self.assertRaisesRegex(RuntimeError,"cache corrupted"):
                    mod.prepare_validation_panels(records,{},sim,libs,study,expected_parents=2)

    def test_final_gate_matches_complete_optuna_trials_and_confirmations(self):
        with tempfile.TemporaryDirectory() as tmp:
            study=Path(tmp)
            args=SimpleNamespace(batch_size=16,eval_every=100,trials=2,
                                 hpo_steps=200,confirm_steps=300)
            params={"lambda_js":60.0,"middle_stride":4,"kernel_size":9}
            contract_obj=fixture_science_contract(hpo_seed=123,confirmation_seeds=[201,202])
            contract_file=study/"contract.json"
            contract_file.write_text(json.dumps(contract_obj),encoding="utf-8")
            gate_file=study/"gradient_gate.json"
            gradient_gate={"status":"TRAIN_ONLY_GRADIENT_GATE_PASS",
                           "science_identity_sha256":mod.gradient_science_identity(contract_obj),
                           "lambda_window":mod.derive_train_only_js_range(0.029235)}
            gate_file.write_text(json.dumps(gradient_gate),encoding="utf-8")
            gate_sha=mod.digest(gate_file)
            panel_index=study/"validation_panels_v11"/"panel_index.json"
            panel_index.parent.mkdir(parents=True)
            panel_index.write_text("{\"frozen\":true}\n",encoding="utf-8")
            panel_sha=mod.canonical_digest(json.loads(panel_index.read_text(encoding="utf-8")))
            contract_sha=mod.digest(contract_file)
            sim_sha=mod.digest(mod.XRD/"configs/simulation.v11_tch_pseudo_voigt.json")

            def save_trial(name,seed,steps,score,*,checkpoints=True):
                root=study/"trials"/name
                root.mkdir(parents=True)
                hashes={}
                for filename,contents in (("best.pt",name+" best"),("last.pt",name+" last")):
                    data=contents.encode("utf-8")
                    hashes[filename]=hashlib.sha256(data).hexdigest()
                    if checkpoints:
                        (root/filename).write_bytes(data)
                cfg={"params":params,"seed":seed,"max_steps":steps,
                     "batch_size":args.batch_size,"eval_every":args.eval_every,
                 "microbatch_size":16,"sampling_mode":"random_batch",
                     "sim_config_sha256":sim_sha,"validation_mode":"FULL_PARENT_DISJOINT",
                     "validation_parent_count":23245,"training_parent_count":108478,
                     "validation_panel_index_sha256":panel_sha,
                     "experiment_contract_sha256":mod.canonical_digest(contract_obj)}
                (root/"contract.json").write_text(json.dumps(cfg),encoding="utf-8")
                row={"status":"completed","name":name,"seed":seed,"parameters":params,
                     "completed_steps":steps,"validation_unique_parents":23245,
                     "profiles":list(mod.VALIDATION_OOD_PROFILES),
                     "best_validation_ood_macro_f1":score,
                     "best_checkpoint_sha256":hashes["best.pt"],
                     "last_checkpoint_sha256":hashes["last.pt"]}
                (root/"result.json").write_text(json.dumps(row),encoding="utf-8")
                return row

            hpo_rows=[
                save_trial("hpo_000",123,args.hpo_steps,0.75),
                save_trial("hpo_001",123,args.hpo_steps,0.70,checkpoints=False),
            ]
            confirmations=[]
            for seed,score in ((201,0.72),(202,0.73)):
                row=save_trial(f"confirm_{seed}",seed,args.confirm_steps,score)
                confirmations.append({"seed":seed,"score":score,
                                     "checkpoint_sha256":row["best_checkpoint_sha256"]})
            rec={"status":"hpo_and_confirmation_completed","contract_sha256":contract_sha,
                 "hpo_trial_count":2,"validation_panel_index_sha256":panel_sha,
                 "best_hpo_trial":0,"recommended_hyperparameters":params,
                 "gradient_gate_sha256":gate_sha,
                 "lambda_window":gradient_gate["lambda_window"],
                 "best_hpo_validation_ood_f1":0.75,"confirmation":confirmations}
            (study/"final_recommendation.json").write_text(json.dumps(rec),encoding="utf-8")

            class TrialState:
                COMPLETE="COMPLETE"
            optuna=types.ModuleType("optuna")
            optuna_trial=types.ModuleType("optuna.trial")
            optuna_trial.TrialState=TrialState
            optuna.trial=optuna_trial
            trials=[
                SimpleNamespace(number=0,state=TrialState.COMPLETE,params=params,value=0.75),
                SimpleNamespace(number=1,state=TrialState.COMPLETE,params=params,value=0.70),
            ]
            optuna.load_study=lambda **kwargs:SimpleNamespace(
                trials=trials,user_attrs={"gradient_gate_sha256":gate_sha})
            with mock.patch.dict(sys.modules,{"optuna":optuna,"optuna.trial":optuna_trial}):
                recommendation,selected,verified_panel=mod.validate_final_recommendation(
                    study,args,contract_file,contract_obj)
                self.assertEqual(recommendation["status"],"hpo_and_confirmation_completed")
                self.assertEqual(selected,params)
                self.assertEqual(verified_panel,panel_sha)
                # Imported Windows handoff initially has only the frozen index.
                # Cloud final validates the regenerated index identity afterward.
                panel_index.unlink()
                _,_,cloud_panel=mod.validate_final_recommendation(
                    study,args,contract_file,contract_obj,prepared_panel_sha=panel_sha)
                self.assertEqual(cloud_panel,panel_sha)
                with self.assertRaisesRegex(RuntimeError,"Validation panel hash mismatch"):
                    mod.validate_final_recommendation(
                        study,args,contract_file,contract_obj,prepared_panel_sha="0"*64)
                trials[1].state="FAIL"
                with self.assertRaisesRegex(RuntimeError,"every requested Optuna trial"):
                    mod.validate_final_recommendation(
                        study,args,contract_file,contract_obj,prepared_panel_sha=panel_sha)

if __name__=="__main__":
    unittest.main()

def test_legacy_panel_newline_only_compatibility(monkeypatch,tmp_path):
    name="server_migration/verify_peak_cache.py"
    p=tmp_path/name
    p.parent.mkdir()
    p.write_bytes(b"example\n")
    old_hash=hashlib.sha256(b"example\r\n").hexdigest()
    new_hash=hashlib.sha256(p.read_bytes()).hexdigest()
    old={"payload_contract_version":"v11-parent-epoch-microbatch-20261109.7",
         "render_source_sha256":{name:old_hash},"parent_count":23245}
    new={**old,"payload_contract_version":"v11-laptop-gradient-portable-20261110.12",
         "render_source_sha256":{name:new_hash}}
    monkeypatch.setattr(mod,"ROOT",tmp_path)
    monkeypatch.setattr(mod,"implementation_fingerprints",lambda:{name:new_hash})
    assert mod.legacy_validation_panel_identity_compatible(old,new)
    assert not mod.legacy_validation_panel_identity_compatible({**old,"parent_count":1},new)
    assert not mod.legacy_validation_panel_identity_compatible({**old,"render_source_sha256":{name:"bad"}},new)
    p.write_bytes(b"different\n")
    assert not mod.legacy_validation_panel_identity_compatible(old,new)
