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
            "Cohorts, filtering, inputs and adaptation differ. Source details and caveats: "
            "docs/RRUFF_ZERO_SHOT_MODEL_COMPARISON_LIBRARY_20261103.md. An asterisk marks "
            "curated structure records, not verified post-split training parents.\n\n"
            "| Method | Simulated training structures | Real RRUFF cohort | Accuracy |\n"
            "|---|---:|---|---:|\n"
            f"| V11 JS primary frozen seed | 108,478 unique training parents | Cu1011, 1011 | {score['accuracy'] * 100:.2f}% |\n"
            "| Vecsei Dense/MLP | 114,404 training | ~800 | 70.0% |\n"
            "| Salgado synthetic-only NPCNN | 171,006* | ~908 source; evaluated N unverified | ~74% |\n"
            "| Lee FCN | 197,131* | ~960 inferred | 74.24% |\n"
            "| AlphaDiffract ensemble | 312,267* | 734, includes calculated profiles | 81.74 +/- 0.78% |\n"
            "| SimXRD CNN11 | 119,569 unique MP parents | ~1003 inferred; exact N unverified | 89.3% |\n"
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
                 'xrd_robustness/src/xrd_robustness/structure_data.py')
        if any('AI4science/' + name not in manifest['files'] for name in names):
            raise RuntimeError('Source snapshot omits a required evaluation file')
        return {'source_git_commit': commit, 'snapshot_sha256': sha256(source_snapshot),
                'evaluation_code_sha256': {name: sha256(ROOT / name) for name in names}}
    names = ('server_migration/phase2_delivery.py', 'server_migration/one_click_v11.py',
             'xrd_robustness/src/xrd_robustness/evaluation/rruff_cu1011.py',
             'xrd_robustness/src/xrd_robustness/evaluation/metrics.py',
             'xrd_robustness/src/xrd_robustness/models/ml4pxrd_resnet1d.py',
             'xrd_robustness/src/xrd_robustness/structure_data.py')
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


def score_rruff(study, manifest, inputs, approval_path, provenance_path, labels_path, batch_size=64, source_snapshot=None):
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

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('freeze', 'export', 'prepare-rruff', 'score-rruff', 'score-test'))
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
    if args.action == 'export' and args.output is None:
        parser.error('export requires --output')
    if args.action in ('prepare-rruff', 'score-rruff') and (not args.manifest or not args.inputs):
        parser.error('RRUFF actions require --manifest and --inputs')
    if args.action == 'score-rruff' and (not args.approval or not args.provenance or not args.labels):
        parser.error('score-rruff requires --approval, --provenance and --labels')
    if args.action == 'freeze': result = freeze(args.study)
    elif args.action == 'export': result = export(args.study, args.output, args.attachment)
    elif args.action == 'prepare-rruff': result = prepare_rruff(args.study, args.manifest, args.inputs, args.source_snapshot)
    elif args.action == 'score-rruff': result = score_rruff(args.study, args.manifest, args.inputs, args.approval, args.provenance, args.labels, source_snapshot=args.source_snapshot)
    else: raise RuntimeError('Independent V11 Test scoring blocked: frozen evaluation protocol and authorization are not available')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
