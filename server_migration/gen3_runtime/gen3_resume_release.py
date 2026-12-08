"""Permit exactly one technical requalification of the same blocked Gen3 e15 run."""
from pathlib import Path
import json, math
from run_pilot1000 import sha
OWNER="Sentinel_f89a15fe84408191ae075c3e7ca3c443"
SHA_LAST="6a53b20e70b5ae025c956abfa537e2ac386d1c71b71b194fa9adf81879636c63"
REASON="cannot_fit_remaining_authorized_gpu_or_window_budget"
E15_STEP=101700
def read(p):
 return json.loads(Path(p).read_text(encoding='utf-8'))
def verify(run,auth_path,stage0_path,stage):
 f=run/'ENGINEERING_RESUME_AUTH.json'
 if not f.is_file():return None
 r=read(f)
 if (r['run_id']!=run.name or r['owner_message_id']!=OWNER or r['epoch']!=15
  or r['scope']!='throughput_only_same_epoch15_checkpoint' or r['training_auth_sha256']!=sha(auth_path)
  or r['stage0_sha256']!=sha(stage0_path) or not stage['gates']['budget_two_windows']
  or read(auth_path)['second_window_beijing']!=r['beijing_resume_date']
  or r['checkpoint_sha256']!=SHA_LAST
  or r['original_e15_sha256']!=sha(run/'EPOCH15_HEALTH_GATE.json')):
  raise ValueError('wrong engineering resume proof envelope')
 g=read(run/'EPOCH15_HEALTH_GATE.json')
 if (g['failed']!=[REASON] or g['completed_epoch']!=15 or g['status']!='HALT'
    or g['run_id']!=run.name or g['checkpoint_sha256']!=sha(run/'epoch_015_prevalidation.pt')):
  raise ValueError('a scientific or unfamiliar blocker cannot be cleared by a throughput receipt')
 bp=run/r['benchmark']
 if bp.parent!=run or sha(bp)!=r['benchmark_sha256']:raise ValueError('benchmark digest mismatch')
 b=read(bp)
 if (b['scope']!='train_and_synthetic_validation_only' or not b['passed'] or b['train_step_parity'] is not True
    or b['validation_predictions_equal'] is not True or b['source_checkpoint_sha256']!=SHA_LAST
    or not math.isfinite(b['throughput_gain']) or b['throughput_gain']<.05
    or not math.isfinite(b['projected_second_window_s']) or b['projected_second_window_s']>39480
    or b['projected_total_train_budget_s']>75600):
  raise ValueError('engineering proof insufficient for unchanged-model release')
 cache=run/r['fixed_validation_dir']
 if cache.parent!=run or sha(cache/'FIXED_VAL_RECEIPT.json')!=r['fixed_validation_sha256']:
  raise ValueError('fixed synthetic Validation cache unbound')
 return r
