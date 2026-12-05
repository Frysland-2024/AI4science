#!/usr/bin/env python3
"""Freeze final Validation-selected models and export auditable Phase 2 evidence.

Prepare performs frozen-input preflight only. A freeze never grants scoring approval.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import zipfile
import subprocess
import sqlite3
import tempfile
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "xrd_robustness/src"))
sys.path.insert(0, str(ROOT / "server_migration"))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def freeze(study):
    study = Path(study)
    lock = study / 'delivery/model_freeze.json'
    if not lock.exists() and any((study / 'delivery' / name).exists() for name in ('test', 'rruff')):
        raise RuntimeError('Cannot freeze after held-out scoring has begun')
    contract_path = study / 'contract.json'
    recommendation_path = study / 'final_recommendation.json'
    summary_path = study / 'final_training_summary.json'
    contract, recommendation, summary = map(read, (contract_path, recommendation_path, summary_path))
    contract_hash = sha256(contract_path)
    if (recommendation.get('status') != 'hpo_and_confirmation_completed'
        or recommendation.get('contract_sha256') != contract_hash
        or summary.get('status') != 'final_three_seed_training_completed'
        or summary.get('selected_hpo_contract_sha256') != contract_hash
        or summary.get('selection_scope') != 'simulated frozen Validation only, not Test/RRUFF'):
        raise RuntimeError('Incomplete or mismatched Validation selection evidence')
    seeds = contract.get('final_seeds')
    runs = summary.get('runs')
    if not isinstance(seeds, list) or len(seeds) != 3 or len(set(seeds)) != 3 or not isinstance(runs, list) or [r.get('seed') for r in runs] != seeds:
        raise RuntimeError('Final seed evidence is incomplete or out of order')
    checkpoints = []
    for row in runs:
        seed = row['seed']
        checkpoint = study / 'trials' / f'final_{seed}' / 'best.pt'
        if not checkpoint.is_file() or sha256(checkpoint) != row.get('checkpoint_sha256'):
            raise RuntimeError(f'Final checkpoint hash mismatch: {seed}')
        trial = read(checkpoint.parent / 'result.json')
        trial_contract = read(checkpoint.parent / 'contract.json')
        params = recommendation['recommended_hyperparameters']
        if (trial.get('status') != 'completed' or trial.get('name') != f'final_{seed}'
            or trial.get('seed') != seed or trial.get('parameters') != params
            or trial_contract.get('seed') != seed or trial_contract.get('params') != params
            or trial.get('best_checkpoint_sha256') != row['checkpoint_sha256']
            or trial.get('best_step') != row['best_step']
            or trial.get('best_validation_ood_macro_f1') != row['validation_ood_macro_f1']):
            raise RuntimeError(f'Final trial evidence mismatch: {seed}')
        checkpoints.append({'seed': seed, 'path': checkpoint.relative_to(study).as_posix(),
                            'sha256': row['checkpoint_sha256'], 'validation_best_step': row['best_step']})
    result = {'schema': 'v11-model-freeze-v1', 'selection_source': 'frozen synthetic Validation only',
              'primary_seed': seeds[0], 'primary_rule': 'first seed in frozen final seed list',
              'parameters': recommendation['recommended_hyperparameters'],
              'contract_sha256': contract_hash, 'recommendation_sha256': sha256(recommendation_path),
              'final_summary_sha256': sha256(summary_path), 'checkpoints': checkpoints}
    if lock.exists():
        if read(lock) != result:
            raise RuntimeError('Frozen model evidence changed; refusing to replace lock')
        return result
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write('\n')
    return result


def export(study, output, attachments=()):
    """Export the complete study record and specified external approvals, with hashes.

    Reproducible Validation .npy panels are omitted; their frozen index remains.
    Export takes the training lock and uses SQLite backup for a consistent database.
    """
    from one_click_v11 import exclusive_file_lock
    study, output = Path(study).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    if study in output.parents:
        raise RuntimeError('Archive destination must be outside the study')
    output.parent.mkdir(parents=True, exist_ok=True)
    with exclusive_file_lock(study / '.study.lock'):
        freeze(study)
        with tempfile.TemporaryDirectory(prefix='v11-delivery-') as temporary:
            files = {}
            excluded = []
            for path in study.rglob('*'):
                if path.is_symlink():
                    raise RuntimeError('Symlink in evidence directory')
                if not path.is_file():
                    continue
                name = path.relative_to(study).as_posix()
                if name == '.study.lock' or name.endswith(('-wal', '-shm')):
                    continue
                if name.startswith('validation_panels_v11/') and name.endswith('.npy'):
                    excluded.append(name)
                    continue
                if name.endswith('.partial'):
                    raise RuntimeError(f'Incomplete evidence file: {name}')
                if name == 'optuna.sqlite3':
                    snapshot = Path(temporary) / 'optuna.sqlite3'
                    with sqlite3.connect(str(path)) as source:
                        with sqlite3.connect(str(snapshot)) as target:
                            source.backup(target)
                    path = snapshot
                files[name] = path
            for attachment in attachments:
                path = Path(attachment)
                if path.is_symlink() or not path.is_file():
                    raise RuntimeError(f'Missing or unsafe external evidence: {path}')
                name = 'external_evidence/' + path.name
                if name in files:
                    raise RuntimeError(f'Duplicate external evidence name: {name}')
                files[name] = path
            manifest = {'schema': 'v11-delivery-v1',
                        'files': {name: sha256(path) for name, path in sorted(files.items())},
                        'excluded_reproducible_validation_panels': sorted(excluded)}
            temp = output.with_name(output.name + '.partial')
            try:
                with zipfile.ZipFile(temp, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True) as archive:
                    for name, path in sorted(files.items()):
                        archive.write(path, name)
                    archive.writestr('delivery_manifest.json', json.dumps(manifest, sort_keys=True, indent=2))
                with zipfile.ZipFile(temp) as archive:
                    for name, expected in manifest['files'].items():
                        digest = hashlib.sha256()
                        with archive.open(name) as stream:
                            for block in iter(lambda: stream.read(1024 * 1024), b''):
                                digest.update(block)
                        if digest.hexdigest() != expected:
                            raise RuntimeError(f'Evidence changed while exporting: {name}')
                temp.replace(output)
            finally:
                temp.unlink(missing_ok=True)
    return {'archive': str(output), 'sha256': sha256(output), 'files': len(files),
            'excluded_validation_panel_count': len(excluded)}



def calculate_scores(labels, probabilities):
    import numpy as np
    from xrd_robustness.evaluation.metrics import classification_metrics
    probabilities = np.asarray(probabilities, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    if (probabilities.shape != (len(labels), 7) or len(labels) == 0
        or not np.isfinite(probabilities).all() or (probabilities < 0).any()
        or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-6)):
        raise ValueError('Invalid seven-class softmax probabilities')
    return classification_metrics(labels, probabilities.argmax(axis=1), probabilities=probabilities, num_classes=7)


def comparison_table(score):
    return ("# Real-domain comparison (contextual, not a matched-sample leaderboard)\n\n"
            "Cohorts, filtering, inputs and adaptation differ. All main references use zero labeled RRUFF training; AlphaDiffract uses RRUFF-informed design, and the 734 cohort includes 59 calculated profiles. SimXRD count is inferred and its structure count is an in-library corpus, not an exact independent training-only split. Source details and caveats: "
            "docs/RRUFF_ZERO_SHOT_MODEL_COMPARISON_LIBRARY_20261103.md. An asterisk marks "
            "curated structure records, not verified post-split training parents.\n\n"
            "| Method | Simulated training structures | Real RRUFF cohort | Accuracy |\n"
            "|---|---:|---|---:|\n"
            f"| V11 JS primary frozen seed | 108,478 unique training parents | Cu1011, 1011 | {score['accuracy'] * 100:.2f}% |\n"
            "| Vecsei 2019 Dense/MLP | 114,404 training | ~800 | 70.0% |\n"
            "| Salgado 2023 synthetic-only NPCNN | 171,006* | ~908 source; evaluated N unverified | ~74% |\n"
            "| Lee 2023 FCN | 197,131* | ~960 inferred | 74.24% |\n"
            "| AlphaDiffract 2026 10-model ensemble | 312,267* | 734, includes calculated profiles | 81.74 +/- 0.78% |\n"
            "| SimXRD CNN11 | 119,569 unique MP in-library parents* | ~1003 inferred; exact N unverified | 89.3% |\n"
            "| XQueryer-NoElem | 100,315* | 1003 | 91.5 +/- 1.5% |\n"
            "| DiffractGPT formula (AlphaDiffract reevaluation) | JARVIS-DFT; N unverified | 734; extra formula input | 28.75% |\n")


def validate_rruff_approval(path, freeze_sha, evaluation_contract, evidence):
    approval = read(path)
    if (approval.get('stage') != 'rruff' or approval.get('approved') is not True
        or approval.get('model_freeze_sha256') != freeze_sha
        or not approval.get('owner') or not approval.get('date')
        or approval.get('evaluation_contract_sha256') != evaluation_contract.get('sha256')
        or set(evidence) != {'measurement_provenance', 'label_exceptions'}
        or approval.get('evidence_sha256') != evidence):
        raise RuntimeError('RRUFF approval or gate evidence is missing or mismatched')
    return approval


def evaluation_source_identity(source_snapshot=None):
    """Verify the archive and every extracted file before trusting its commit."""
    if source_snapshot is not None:
        from verify_source_snapshot import read_and_validate_manifest, verify_extracted_tree
        source_snapshot = Path(source_snapshot)
        manifest = read_and_validate_manifest(source_snapshot)
        verify_extracted_tree(manifest, ROOT)
        commit = manifest.get('source_git_commit')
        if not isinstance(commit, str) or len(commit) != 40:
            raise RuntimeError('Source snapshot has no verifiable commit identity')
        names = ('server_migration/phase2_delivery.py', 'server_migration/one_click_v11.py',
                 'xrd_robustness/src/xrd_robustness/evaluation/rruff_cu1011.py',
                 'xrd_robustness/src/xrd_robustness/evaluation/metrics.py',
                 'xrd_robustness/src/xrd_robustness/models/ml4pxrd_resnet1d.py',
                 'xrd_robustness/src/xrd_robustness/structure_data.py',
                 'xrd_robustness/src/xrd_robustness/physics.py',
                 'xrd_robustness/src/xrd_robustness/simulator_v11.py',
                 'xrd_robustness/src/xrd_robustness/online_views.py',
                 'xrd_robustness/src/xrd_robustness/peak_cache.py',
                 'xrd_robustness/src/xrd_robustness/training/runner.py')
        if any('AI4science/' + name not in manifest['files'] for name in names):
            raise RuntimeError('Source snapshot omits a required evaluation file')
        return {'source_git_commit': commit, 'snapshot_sha256': sha256(source_snapshot),
                'evaluation_code_sha256': {name: sha256(ROOT / name) for name in names}}
    names = ('server_migration/phase2_delivery.py', 'server_migration/one_click_v11.py',
             'xrd_robustness/src/xrd_robustness/evaluation/rruff_cu1011.py',
             'xrd_robustness/src/xrd_robustness/evaluation/metrics.py',
             'xrd_robustness/src/xrd_robustness/models/ml4pxrd_resnet1d.py',
             'xrd_robustness/src/xrd_robustness/structure_data.py',
                 'xrd_robustness/src/xrd_robustness/physics.py',
                 'xrd_robustness/src/xrd_robustness/simulator_v11.py',
                 'xrd_robustness/src/xrd_robustness/online_views.py',
                 'xrd_robustness/src/xrd_robustness/peak_cache.py',
                 'xrd_robustness/src/xrd_robustness/training/runner.py')
    changed = subprocess.run(['git', 'status', '--porcelain', '--', *names], cwd=ROOT,
                             check=True, capture_output=True, text=True).stdout
    if changed:
        raise RuntimeError('Commit evaluation code before locking the scoring contract')
    commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, check=True,
                            capture_output=True, text=True).stdout.strip()
    return {'source_git_commit': commit, 'snapshot_sha256': None,
            'evaluation_code_sha256': {name: sha256(ROOT / name) for name in names}}


def prepare_rruff(study, manifest, inputs, source_snapshot=None):
    from xrd_robustness.evaluation.rruff_cu1011 import load_frozen_inputs
    study = Path(study)
    frozen = freeze(study)
    ids, spectra, _ = load_frozen_inputs(Path(manifest), Path(inputs))
    source = evaluation_source_identity(source_snapshot)
    contract = {'schema': 'v11-rruff-score-contract-v1', 'evaluation_commit': source['source_git_commit'],
                'source_identity': source,
                'model_freeze_sha256': sha256(study / 'delivery/model_freeze.json'),
                'checkpoint_sha256': frozen['checkpoints'][0]['sha256'],
                'manifest_sha256': sha256(manifest), 'inputs_sha256': sha256(inputs),
                'n': len(ids), 'input_shape': list(spectra.shape),
                'metrics': 'top-1 accuracy, macro-F1, confusion matrix, ECE 15 equal-width bins',
                'scope': 'one frozen primary seed; no RRUFF adaptation or model selection'}
    path = study / 'delivery/rruff_contract.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if read(path) != contract:
            raise RuntimeError('RRUFF scoring contract already locked with different evidence')
    else:
        with path.open('x', encoding='utf-8') as stream:
            json.dump(contract, stream, indent=2, sort_keys=True)
            stream.write('\n')
    return contract


def score_rruff(study, manifest, inputs, approval_path, provenance_path, labels_path, batch_size=64, source_snapshot=None, budget_check=None):
    import numpy as np
    import torch
    import one_click_v11 as runner
    from xrd_robustness.evaluation.rruff_cu1011 import load_frozen_inputs
    from xrd_robustness.models.ml4pxrd_resnet1d import ML4PXRDResNet1D, ML4PXRDResNet1DConfig
    study = Path(study)
    frozen = freeze(study)
    contract_path = study / 'delivery/rruff_contract.json'
    contract = read(contract_path)
    if (contract.get('model_freeze_sha256') != sha256(study / 'delivery/model_freeze.json')
        or contract.get('source_identity') != evaluation_source_identity(source_snapshot)
        or contract.get('manifest_sha256') != sha256(manifest)
        or contract.get('inputs_sha256') != sha256(inputs)):
        raise RuntimeError('RRUFF scoring contract differs from frozen inputs or code')
    commit = contract['source_identity']['source_git_commit']
    if commit != contract.get('evaluation_commit'):
        raise RuntimeError('Evaluation commit changed after contract freeze')
    test_score = study / 'delivery/test/score.json'
    if not test_score.is_file():
        raise RuntimeError('Independent synthetic Test must complete before RRUFF scoring')
    test_result = read(test_score)
    test_path = study / 'delivery/test_contract.json'
    test_approval = study / 'delivery/test/approval.json'
    if (test_result.get('status') != 'completed' or test_result.get('n') != 23245
            or test_result.get('contract_sha256') != sha256(test_path)
            or test_result.get('approval_sha256') != sha256(test_approval)
            or test_result.get('model_freeze_sha256') != contract['model_freeze_sha256']
            or test_result.get('checkpoint_sha256') != contract['checkpoint_sha256']):
        raise RuntimeError('Independent synthetic Test evidence is incomplete or mismatched')
    validate_test_approval(test_approval, test_path, study / 'delivery/model_freeze.json')
    if read(approval_path).get('synthetic_test_score_sha256') != sha256(test_score):
        raise RuntimeError('RRUFF approval must bind the completed synthetic Test score')
    evidence = {'measurement_provenance': sha256(provenance_path), 'label_exceptions': sha256(labels_path)}
    for key, path in (('measurement_provenance', provenance_path), ('label_exceptions', labels_path)):
        item = read(path)
        if (item.get('gate') != key or item.get('status') != 'APPROVED'
            or not item.get('owner') or not item.get('date') or not item.get('disposition')):
            raise RuntimeError(f'RRUFF gate {key} lacks owner disposition')
    validate_rruff_approval(approval_path, sha256(study / 'delivery/model_freeze.json'),
                            {'sha256': sha256(contract_path)}, evidence)
    if batch_size < 1:
        raise ValueError('batch_size must be positive')
    ids, spectra, labels = load_frozen_inputs(Path(manifest), Path(inputs))
    destination = study / 'delivery/rruff'
    destination.mkdir(parents=True, exist_ok=True)
    attempt = destination / 'inference_started.json'
    # An interrupted attempt is deliberately not silently retried or overwritten.
    with attempt.open('x', encoding='utf-8') as stream:
        json.dump({'model_freeze_sha256': contract['model_freeze_sha256'],
                   'evaluation_contract_sha256': sha256(contract_path),
                   'approval_sha256': sha256(approval_path)}, stream, indent=2)
    # Retain the actual signed/disposition records as well as their digests.
    for name, source in (('approval.json', approval_path), ('measurement_provenance.json', provenance_path),
                         ('label_exceptions.json', labels_path)):
        (destination / name).write_bytes(Path(source).read_bytes())
    checkpoint_path = study / frozen['checkpoints'][0]['path']
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    model = ML4PXRDResNet1D(runner.v11_model_config(frozen['parameters'], ML4PXRDResNet1DConfig))
    model.load_state_dict(checkpoint['model'], strict=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device).eval()
    batches = []
    with torch.inference_mode():
        for start in range(0, len(ids), batch_size):
            if budget_check is not None: budget_check()
            logits = model(torch.from_numpy(spectra[start:start+batch_size].copy()).to(device))['logits']
            batches.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
    probabilities = np.concatenate(batches)
    metrics = calculate_scores(labels, probabilities)
    np.savez_compressed(destination / 'predictions.npz', sample_ids=np.asarray(ids),
                        labels=labels, probabilities=probabilities)
    result = {'status': 'completed', 'cohort': 'RRUFF-Cu1011', 'n': len(ids),
              'primary_seed': frozen['primary_seed'], 'checkpoint_sha256': contract['checkpoint_sha256'],
              'evaluation_commit': commit, 'metrics': metrics,
              'predictions_sha256': sha256(destination / 'predictions.npz'),
              'evaluation_contract_sha256': sha256(contract_path),
              'approval_sha256': sha256(approval_path), 'evidence_sha256': evidence}
    for name, value in (('score.json', json.dumps(result, indent=2, sort_keys=True) + '\n'),
                        ('comparison.md', comparison_table(metrics))):
        temp = destination / (name + '.partial')
        temp.write_text(value, encoding='utf-8')
        temp.replace(destination / name)
    return result


# Existing held-out split and cache hashes, recorded before Phase 2 training.
TEST_SHARD_SHA = "e730a111f5b72032ca217eaf85dbc1004df37e960eecd74fe182954401dab8ef"
TEST_INDEX_SHA = "e5c681aaba0eeb89beb5cb6bd3af8ae1ce2e29b9b4aaa303d40880bab5af1dfa"
TRAINVAL_SHA = "7f169d555de18b4dd811e18a67196acee317733864a1232fa719a861104333dd"


def test_contract(study, source_snapshot=None):
    """Prepare the protocol without opening any Test rows or spectra."""
    import one_click_v11 as runner
    frozen = freeze(study)
    study = Path(study)
    contract = read(study / 'contract.json')
    return {'schema': 'v11-synthetic-test-v1', 'model_freeze_sha256': sha256(study / 'delivery/model_freeze.json'),
            'checkpoint_sha256': frozen['checkpoints'][0]['sha256'],
            'source_identity': evaluation_source_identity(source_snapshot),
            'test_shard_sha256': TEST_SHARD_SHA, 'test_index_sha256': TEST_INDEX_SHA,
            'trainval_sha256': TRAINVAL_SHA, 'simulator_config_sha256': contract['simulator_config_sha256'],
            'n': 23245, 'raw_rows': 23246, 'profiles': list(runner.VALIDATION_OOD_PROFILES),
            'render_seed': 20260721, 'precision': 'fp32',
            'aggregation': 'mean of two softmax vectors per parent/profile; unweighted mean across six OOD profiles',
            'selection': 'first frozen final seed only; no tuning on Test'}


def prepare_test(study, source_snapshot=None):
    study = Path(study)
    value = test_contract(study, source_snapshot)
    path = study / 'delivery/test_contract.json'
    if path.exists():
        if read(path) != value:
            raise RuntimeError('Synthetic Test scoring contract changed')
    else:
        with path.open('x', encoding='utf-8') as stream:
            json.dump(value, stream, sort_keys=True, indent=2)
            stream.write('\n')
    return value


def validate_test_approval(path, contract_path, freeze_path):
    approval = read(path)
    if (approval.get('stage') != 'synthetic_test' or approval.get('approved') is not True
            or not approval.get('owner') or not approval.get('date')
            or approval.get('evaluation_contract_sha256') != sha256(contract_path)
            or approval.get('model_freeze_sha256') != sha256(freeze_path)):
        raise RuntimeError('Independent synthetic Test approval is absent or mismatched')


def load_test_records(shard, cache_root, trainval):
    """Only called after authorization; check canonical isolation and cache bytes."""
    import csv
    import gzip
    from xrd_robustness.training.runner import PeakRecord
    from xrd_robustness.structure_data import CRYSTAL_SYSTEMS
    shard, cache_root, trainval = map(Path, (shard, cache_root, trainval))
    index = cache_root / 'test/manifests/peak_cache_manifest.v7.reflection.csv'
    for path, expected in ((shard, TEST_SHARD_SHA), (index, TEST_INDEX_SHA), (trainval, TRAINVAL_SHA)):
        if sha256(path) != expected:
            raise RuntimeError('Frozen Test input SHA mismatch: ' + str(path))
    parents, ids = set(), set()
    with trainval.open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            parents.add(row['parent_structure_id'])
            ids.add(row['material_id'])
    selected, all_ids, rows = {}, set(), 0
    with index.open(encoding='utf-8', newline='') as stream:
        indexed = {}
        for item in csv.DictReader(stream):
            mid = item['material_id']
            if mid in indexed:
                raise RuntimeError('Duplicate Test cache ID')
            indexed[mid] = item
    with gzip.open(shard, 'rt', encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            mid, parent = row['material_id'], row['parent_structure_id']
            if (not mid or not parent or Path(mid).name != mid or mid in ids or mid in all_ids
                    or parent in parents or row['split'] != 'test'):
                raise RuntimeError('Invalid or leaking Test parent/ID')
            all_ids.add(mid)
            rows += 1
            label = CRYSTAL_SYSTEMS.index(row['crystal_system'])
            item = indexed[mid]
            if item['structure_fingerprint'] != (row.get('structure_fingerprint') or row.get('source_structure_fingerprint')):
                raise RuntimeError('Test cache structure fingerprint mismatch')
            path = cache_root / 'test/mp_processed/peak_tables_v7_reflection' / (mid + '.npz')
            if path.stat().st_size != int(item['bytes']) or sha256(path) != item['sha256'].lower():
                raise RuntimeError('Test cache bytes/SHA mismatch')
            record = PeakRecord(mid, label, 'test', path)
            previous = selected.get(parent)
            if previous is not None and previous.label != label:
                raise RuntimeError('Conflicting Test parent labels')
            if previous is None or mid < previous.material_id:
                selected[parent] = record
    if rows != 23246 or len(selected) != 23245 or all_ids != set(indexed):
        raise RuntimeError('Frozen Test cohort count changed')
    records = sorted(selected.values(), key=lambda record: record.material_id)
    if {r.label for r in records} != set(range(7)):
        raise RuntimeError('Missing Test crystal systems')
    return records


def score_test(study, approval_path, source_snapshot=None, budget_check=None):
    import one_click_v11 as runner
    study = Path(study)
    path = study / 'delivery/test_contract.json'
    with runner.exclusive_file_lock(study / '.study.lock'):
        contract = read(path)
        if contract != test_contract(study, source_snapshot):
            raise RuntimeError('Synthetic Test contract changed')
        validate_test_approval(approval_path, path, study / 'delivery/model_freeze.json')
        dest = study / 'delivery/test'
        dest.mkdir(parents=True, exist_ok=True)
        with (dest / 'inference_started.json').open('x', encoding='utf-8') as stream:
            json.dump({'contract_sha256': sha256(path), 'approval_sha256': sha256(approval_path)}, stream)
        (dest / 'approval.json').write_bytes(Path(approval_path).read_bytes())
        # Test inputs are not accessed by prepare_test or the training runner.
        cache = ROOT / 'xrd_robustness/data/merged_154975_v11'
        shard = ROOT / 'structure_library/merged_154975_parent_split_20261103/test_structures.jsonl.gz'
        records = load_test_records(shard, cache, cache / 'training_records.v1.jsonl')
        sim_path = ROOT / 'xrd_robustness/configs/simulation.v11_tch_pseudo_voigt.json'
        if sha256(sim_path) != contract['simulator_config_sha256']:
            raise RuntimeError('Frozen simulator changed')
        libs = runner.ctx_libraries()
        np, torch, _, _, load_peaks, _, build_factory, Model, Config, Sampler, _ = libs
        frozen = read(study / 'delivery/model_freeze.json')
        model = Model(runner.v11_model_config(frozen['parameters'], Config))
        checkpoint = torch.load(study / frozen['checkpoints'][0]['path'], map_location='cpu', weights_only=True)
        model.load_state_dict(checkpoint['model'], strict=True)
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model.to(device)
        factory = runner.factory(read(sim_path), contract['render_seed'], Sampler, build_factory)
        profiles = runner.validate(model, records, load_peaks(records), factory, device, libs,
                                   64, contract['profiles'], use_bf16=False, budget_check=budget_check)
        result = {'status': 'completed', 'n': len(records), 'profiles': profiles,
                  'mean_ood_macro_f1': sum(v['macro_f1'] for v in profiles.values()) / len(profiles),
                  'contract_sha256': sha256(path), 'model_freeze_sha256': contract['model_freeze_sha256'],
                  'checkpoint_sha256': contract['checkpoint_sha256'], 'approval_sha256': sha256(approval_path)}
        runner.write_json(dest / 'score.json', result)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('freeze', 'export', 'prepare-rruff', 'score-rruff', 'prepare-test', 'score-test'))
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--inputs', type=Path)
    parser.add_argument('--approval', type=Path)
    parser.add_argument('--provenance', type=Path)
    parser.add_argument('--labels', type=Path)
    parser.add_argument('--source-snapshot', type=Path)
    parser.add_argument('--attachment', type=Path, action='append', default=[])
    args = parser.parse_args()
    from phase2_paired_plan import LEGACY_BLOCK
    parser.error(LEGACY_BLOCK)  # legacy three-seed freeze/delivery is not a paired receipt
    if args.action == 'export' and args.output is None:
        parser.error('export requires --output')
    if args.action in ('prepare-rruff', 'score-rruff') and (not args.manifest or not args.inputs):
        parser.error('RRUFF actions require --manifest and --inputs')
    if args.action == 'score-rruff' and (not args.approval or not args.provenance or not args.labels):
        parser.error('score-rruff requires --approval, --provenance and --labels')
    if args.action == 'export':
        result = export(args.study, args.output, args.attachment)
    elif args.action == 'score-test':
        if not args.approval:
            parser.error('score-test requires --approval')
        result = score_test(args.study, args.approval, args.source_snapshot)
    else:
        from one_click_v11 import exclusive_file_lock
        with exclusive_file_lock(args.study / '.study.lock'):
            if args.action == 'freeze': result = freeze(args.study)
            elif args.action == 'prepare-rruff': result = prepare_rruff(args.study, args.manifest, args.inputs, args.source_snapshot)
            elif args.action == 'score-rruff': result = score_rruff(args.study, args.manifest, args.inputs, args.approval, args.provenance, args.labels, source_snapshot=args.source_snapshot)
            elif args.action == 'prepare-test': result = prepare_test(args.study, args.source_snapshot)

    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
