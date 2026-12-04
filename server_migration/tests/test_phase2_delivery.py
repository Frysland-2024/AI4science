import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

SPEC = importlib.util.spec_from_file_location('delivery', Path(__file__).parents[1] / 'phase2_delivery.py')
delivery = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(delivery)

def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

class DeliveryTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.study = Path(self.temp.name) / 'study'
        contract = {'final_seeds': [10, 20, 30]}
        save(self.study / 'contract.json', contract)
        save(self.study / 'final_recommendation.json', {
            'status': 'hpo_and_confirmation_completed',
            'contract_sha256': sha(self.study / 'contract.json'),
            'recommended_hyperparameters': {'lambda_js': 4, 'middle_stride': 2, 'kernel_size': 5},
        })
        runs=[]
        for seed in contract['final_seeds']:
            ck = self.study / 'trials' / f'final_{seed}' / 'best.pt'
            ck.parent.mkdir(parents=True)
            ck.write_bytes(f'checkpoint-{seed}'.encode())
            params = {'lambda_js': 4, 'middle_stride': 2, 'kernel_size': 5}
            save(ck.parent / 'result.json', {'status': 'completed', 'name': f'final_{seed}',
                 'seed': seed, 'parameters': params, 'best_step': 50,
                 'best_validation_ood_macro_f1': 0.3, 'best_checkpoint_sha256': sha(ck)})
            save(ck.parent / 'contract.json', {'seed': seed, 'params': params})
            runs.append({'seed': seed, 'best_step': 50, 'checkpoint_sha256': sha(ck), 'validation_ood_macro_f1': 0.3})
        save(self.study / 'final_training_summary.json', {
            'status': 'final_three_seed_training_completed', 'runs': runs,
            'selection_scope': 'simulated frozen Validation only, not Test/RRUFF',
            'selected_hpo_contract_sha256': sha(self.study / 'contract.json')})

    def test_freeze_all_seeds_in_prespecified_order_and_refuse_changes(self):
        receipt = delivery.freeze(self.study)
        self.assertEqual(receipt['primary_seed'], 10)
        self.assertEqual(len(receipt['checkpoints']), 3)
        self.assertEqual(delivery.freeze(self.study), receipt)
        (self.study / 'trials/final_20/best.pt').write_bytes(b'tampered')
        with self.assertRaisesRegex(RuntimeError, 'hash'):
            delivery.freeze(self.study)

    def test_final_trial_must_match_summary(self):
        result = self.study / 'trials/final_20/result.json'
        row = json.loads(result.read_text(encoding='utf-8'))
        row['parameters']['kernel_size'] = 9
        save(result, row)
        with self.assertRaisesRegex(RuntimeError, 'trial'):
            delivery.freeze(self.study)

    def test_freeze_cannot_follow_held_out_results(self):
        save(self.study / 'delivery/rruff/score.json', {'accuracy': 1})
        with self.assertRaisesRegex(RuntimeError, 'held-out'):
            delivery.freeze(self.study)

    def test_export_contains_all_evidence_and_verifiable_manifest(self):
        delivery.freeze(self.study)
        save(self.study / 'cloud_budget_ledger.json', {'amount': 12})
        receipt = Path(self.temp.name) / 'hpo-approval.json'
        save(receipt, {'stage': 'hpo'})
        output = Path(self.temp.name) / 'delivery.zip'
        delivery.export(self.study, output, attachments=[receipt])
        with zipfile.ZipFile(output) as archive:
            manifest=json.loads(archive.read('delivery_manifest.json'))
            self.assertIn('trials/final_10/best.pt', manifest['files'])
            self.assertIn('final_training_summary.json', manifest['files'])
            self.assertIn('cloud_budget_ledger.json', manifest['files'])
            self.assertIn('external_evidence/hpo-approval.json', manifest['files'])
            for name, expected in manifest['files'].items():
                self.assertEqual(hashlib.sha256(archive.read(name)).hexdigest(), expected)
        with self.assertRaises(FileExistsError):
            delivery.export(self.study, output)

if __name__ == '__main__':
    unittest.main()

class ScoringTest(unittest.TestCase):
    def test_supporting_metrics_and_contextual_comparison(self):
        import numpy as np
        labels = np.array([0, 1])
        probabilities = np.array([[0.8, 0.2, 0, 0, 0, 0, 0], [0.7, 0.3, 0, 0, 0, 0, 0]])
        score = delivery.calculate_scores(labels, probabilities)
        self.assertEqual(score['accuracy'], 0.5)
        self.assertAlmostEqual(score['macro_f1'], 2/21)
        self.assertEqual(score['confusion_matrix'][1][0], 1)
        self.assertAlmostEqual(score['ece'], 0.45)
        table = delivery.comparison_table(score)
        self.assertIn('not a matched-sample', table)
        self.assertIn('50.00%', table)
        self.assertIn('91.5', table)

    def test_scoring_gate_rejects_missing_or_wrong_bound_approval(self):
        with tempfile.TemporaryDirectory() as td:
            directory = Path(td)
            save(directory / 'approval.json', {'stage': 'rruff', 'approved': True, 'model_freeze_sha256': 'a' * 64})
            with self.assertRaisesRegex(RuntimeError, 'approval'):
                delivery.validate_rruff_approval(directory / 'approval.json', 'b' * 64, {}, {})


class SyntheticScoringFlowTest(DeliveryTest):
    def test_authorized_scoring_uses_frozen_model_once_and_retains_evidence(self):
        import numpy as np
        import torch
        from unittest.mock import patch
        import one_click_v11 as runner
        from xrd_robustness.evaluation import rruff_cu1011
        from xrd_robustness.models.ml4pxrd_resnet1d import ML4PXRDResNet1D, ML4PXRDResNet1DConfig
        params = {'lambda_js': 4, 'middle_stride': 2, 'kernel_size': 5}
        model = ML4PXRDResNet1D(runner.v11_model_config(params, ML4PXRDResNet1DConfig))
        ck = self.study / 'trials/final_10/best.pt'
        torch.save({'model': model.state_dict()}, ck)
        summary = json.loads((self.study / 'final_training_summary.json').read_text())
        summary['runs'][0]['checkpoint_sha256'] = sha(ck)
        save(self.study / 'final_training_summary.json', summary)
        result = json.loads((ck.parent / 'result.json').read_text())
        result['best_checkpoint_sha256'] = sha(ck)
        save(ck.parent / 'result.json', result)
        input_file, manifest = self.study / 'inputs', self.study / 'manifest'
        input_file.write_bytes(b'synthetic-only input')
        manifest.write_bytes(b'synthetic-only manifest')
        source = {'source_git_commit': 'a' * 40, 'snapshot_sha256': None, 'evaluation_code_sha256': {}}
        fake = (('synthetic-1',), np.ones((1, 3501), dtype=np.float32), np.array([0]))
        with patch.object(delivery, 'evaluation_source_identity', return_value=source), patch.object(rruff_cu1011, 'load_frozen_inputs', return_value=fake):
            delivery.prepare_rruff(self.study, manifest, input_file)
            prov, label, approval = self.study / 'prov.json', self.study / 'labels.json', self.study / 'approval.json'
            for gate, path in [('measurement_provenance', prov), ('label_exceptions', label)]:
                save(path, {'gate': gate, 'status': 'APPROVED', 'owner': 'synthetic',
                            'date': 'test', 'disposition': 'synthetic test only'})
            save(approval, {'stage': 'rruff', 'approved': True, 'owner': 'synthetic', 'date': 'test',
                'model_freeze_sha256': sha(self.study / 'delivery/model_freeze.json'),
                'evaluation_contract_sha256': sha(self.study / 'delivery/rruff_contract.json'),
                'evidence_sha256': {'measurement_provenance': sha(prov), 'label_exceptions': sha(label)}})
            result = delivery.score_rruff(self.study, manifest, input_file, approval, prov, label)
            self.assertEqual(result['n'], 1)
            self.assertTrue((self.study / 'delivery/rruff/comparison.md').is_file())
            self.assertEqual(sha(self.study / 'delivery/rruff/approval.json'), sha(approval))
            with self.assertRaises(FileExistsError):
                delivery.score_rruff(self.study, manifest, input_file, approval, prov, label)
