"""Strict deployment clock and Stage 0 budget proof for a single Gen3 run.

Operating limits are separate from checkpoints and cannot be restarted by the
second process. This module does not launch a process, train, or score.
"""
from dataclasses import dataclass
from datetime import date,datetime,time,timedelta,timezone
import math

BEIJING=timezone(timedelta(hours=8),'Asia/Shanghai')
MAX_TRAIN=21*3600
MAX_SCORE=3600
ENGINEERING_GPU_CAP=3600
TARGET_TRAIN_EXPOSURES=108_478
TARGET_VAL_EXPOSURES=6*23_245
MAX_EPOCH=100
MIN_SAFETY=120

@dataclass(frozen=True)
class WindowDecision:
    window:int|None
    action:str
    cutoff:datetime|None

def _local(now):
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError('require timezone-aware wall clock')
    return now.astimezone(BEIJING)

def decide_clock(now,first_day:date, train_gpu_s,score_gpu_s,*,model_frozen,owner_stop=False):
    now=_local(now)
    d=(now.date()-first_day).days
    if (not all(math.isfinite(x) and x>=0 for x in (train_gpu_s,score_gpu_s))
        or type(first_day) is not date):
        raise ValueError('invalid signed timing ledger')
    if owner_stop:return WindowDecision(None,'owner_hard_stop',None)
    if d<0:return WindowDecision(None,'wait_for_first_window',None)
    if d>1:return WindowDecision(None,'no_third_window',None)
    begin=datetime.combine(now.date(),time(1),BEIJING)
    save=datetime.combine(now.date(),time(11,58),BEIJING)
    limit=datetime.combine(now.date(),time(12),BEIJING)
    if now<begin:
        return WindowDecision(d+1,'wait_for_window',limit)
    if now>=limit:
        return WindowDecision(d+1,'hard_stop',limit)
    if now>=save:
        return WindowDecision(d+1,'save_and_exit',limit)
    if model_frozen:
        return WindowDecision(d+1,'score' if score_gpu_s<MAX_SCORE else 'score_budget_exhausted',limit)
    if train_gpu_s>=MAX_TRAIN:
        return WindowDecision(d+1,'train_budget_exhausted',limit)
    return WindowDecision(d+1,'train',limit)

def budget_proof(train_rate,val_rate,*,max_epoch=MAX_EPOCH,last_completed=0,
                 last_val_completed=0,spent_gpu_s=0.,free_wall_s=None):
    if (not all(math.isfinite(x) and x>0 for x in (train_rate,val_rate))
      or not math.isfinite(spent_gpu_s) or spent_gpu_s<0
      or type(max_epoch) is not int or type(last_completed) is not int or type(last_val_completed) is not int
      or not 0<=last_val_completed<=last_completed<=max_epoch<=MAX_EPOCH
      or last_val_completed%5 or max_epoch%5):
        raise ValueError('invalid observed rate, epoch or timing ledger')
    remaining_raw=(max_epoch-last_completed)*TARGET_TRAIN_EXPOSURES/train_rate \
                         +((max_epoch-last_val_completed)//5)*TARGET_VAL_EXPOSURES/val_rate
    remaining_safe=remaining_raw*1.3
    # Two 11h windows, reserve one hour for scoring, plus each save interval.
    if free_wall_s is None:free_wall_s=2*(11*3600-MIN_SAFETY)
    if not math.isfinite(free_wall_s) or free_wall_s<0:raise ValueError('invalid remaining window time')
    return dict(raw_remaining_gpu_s=remaining_raw,headroom_factor=1.3,guarded_remaining_gpu_s=remaining_safe,
       gpu_total_at_cap_s=spent_gpu_s+remaining_safe,remaining_window_wall_s=free_wall_s,scoring_reserve_s=MAX_SCORE,
       pass_21h=spent_gpu_s+remaining_safe<=MAX_TRAIN,
       pass_two_windows=remaining_safe+MAX_SCORE<=free_wall_s,
       passed=spent_gpu_s+remaining_safe<=MAX_TRAIN and remaining_safe+MAX_SCORE<=free_wall_s)
