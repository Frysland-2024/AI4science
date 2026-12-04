"""Persistent cloud spending guard; no provider API calls are implemented.

The owning study lock must serialize all access to one ledger. Billing is
conservatively assumed to continue between processes and after a mock stop.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import time


def load_approved_budget_config(config_path, approval_path):
    """The owner approval pins the exact budget bytes, even for direct CLI runs."""
    if not config_path or not approval_path:
        raise RuntimeError('Cloud budget requires an independent owner approval')
    raw = Path(config_path).read_bytes()
    approval = json.loads(Path(approval_path).read_text(encoding='utf-8'))
    if (not isinstance(approval, dict) or
            approval.get('cloud_budget_config_sha256') != hashlib.sha256(raw).hexdigest()):
        raise RuntimeError('Cloud budget config is not bound to owner approval')
    config = json.loads(raw)
    if not isinstance(config, dict):
        raise ValueError('Cloud budget configuration must be a JSON object')
    return config


class CloudBudget:
    def __init__(self, path, config, *, now=None):
        self.path = Path(path)
        self.config = dict(config)
        self.stage_gpu_hours_limit = None
        interval = self.config.get('flush_interval_seconds', 30)
        if isinstance(interval, bool) or not isinstance(interval, (int, float)) or not math.isfinite(interval) or not 1 <= interval <= 300:
            raise ValueError('Invalid cloud budget flush_interval_seconds')
        self.flush_interval_seconds = interval
        fields = ('hourly_rate', 'max_gpu_hours', 'max_amount', 'billing_started_at',
                  'initial_gpu_hours', 'initial_amount', 'safety_margin_fraction')
        for key in fields:
            value = self.config.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f'Invalid cloud budget {key}')
        if (self.config['hourly_rate'] <= 0 or self.config['max_gpu_hours'] <= 0
                or self.config['max_amount'] <= 0 or self.config['billing_started_at'] < 0
                or self.config['initial_gpu_hours'] < 0 or self.config['initial_amount'] < 0
                or not 0 <= self.config['safety_margin_fraction'] < 1):
            raise ValueError('Invalid cloud budget limits')
        count = self.config.get('gpu_count')
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError('Invalid cloud budget gpu_count')
        if self.config.get('stop_instance') not in ('none', 'mock'):
            raise ValueError('Only none or mock stop_instance is supported')
        self.identity = {key: self.config[key] for key in
                         ('hourly_rate', 'gpu_count', 'billing_started_at', 'initial_gpu_hours', 'initial_amount')}
        if self.path.exists():
            self.snapshot = json.loads(self.path.read_text(encoding='utf-8'))
            if self.snapshot.get('schema') != 'cloud-budget-v1' or self.snapshot.get('billing_identity') != self.identity:
                raise ValueError('Cloud budget billing identity mismatch')
        else:
            self.snapshot = {'schema': 'cloud-budget-v1', 'billing_identity': self.identity,
                             'last_checked_at': self.identity['billing_started_at'],
                             'billing_status': 'ASSUMED_RUNNING', 'stop_request': None}
        self._last_persisted_at = self.snapshot['last_checked_at']
        self.check('startup', now=now)

    def _persist(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.path.with_name(self.path.name + '.partial')
        with temp.open('w', encoding='utf-8') as stream:
            json.dump(self.snapshot, stream, indent=2, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, self.path)

    def check(self, stage, *, now=None):
        now = time.time() if now is None else now
        if not math.isfinite(now) or now < self.snapshot['last_checked_at']:
            raise ValueError('Cloud budget clock moved backwards')
        hours = (now - self.identity['billing_started_at']) / 3600
        gpu_hours = self.identity['initial_gpu_hours'] + hours * self.identity['gpu_count']
        amount = self.identity['initial_amount'] + hours * self.identity['hourly_rate']
        fraction = 1 - self.config['safety_margin_fraction']
        active_hours = self.config['max_gpu_hours']
        if self.stage_gpu_hours_limit is not None:
            active_hours = min(active_hours, self.stage_gpu_hours_limit)
        reached = gpu_hours >= active_hours * fraction or amount >= self.config['max_amount'] * fraction
        should_persist = (reached or stage != self.snapshot.get('stage')
                          or now - self._last_persisted_at >= self.flush_interval_seconds)
        self.snapshot.update(last_checked_at=now, stage=stage, gpu_hours=gpu_hours,
                             amount=amount, limit_reached=reached,
                             max_gpu_hours=self.config['max_gpu_hours'], active_gpu_hours_limit=active_hours, max_amount=self.config['max_amount'],
                             safety_margin_fraction=self.config['safety_margin_fraction'])
        if should_persist:
            self._persist()
            self._last_persisted_at = now
        return reached

    def request_stop(self, stage):
        kind = self.config['stop_instance']
        self.snapshot['stop_request'] = {'stage': stage, 'provider': kind,
                                         'status': 'SIMULATED_ONLY' if kind == 'mock' else 'NOT_REQUESTED'}
        # A mock or absent adapter cannot confirm that billing stopped.
        self.snapshot['billing_status'] = 'ASSUMED_RUNNING'
        self._persist()


def load_local_time_approval(approval_path):
    """Local single-GPU execution: explicit owner time cap, no rental accounting."""
    if not approval_path:
        raise RuntimeError("Local execution requires independent owner approval")
    approval = json.loads(Path(approval_path).read_text(encoding="utf-8"))
    hours = approval.get("approved_gpu_hours") if isinstance(approval, dict) else None
    if (not isinstance(approval, dict) or approval.get("execution_target") != "local"
            or isinstance(hours, bool) or not isinstance(hours, (int, float))
            or not math.isfinite(hours) or hours <= 0
            or "cloud_budget_config_sha256" in approval):
        raise RuntimeError("Local owner approval must explicitly specify execution_target=local and positive approved_gpu_hours, without cloud budget")
    return float(hours)


class LocalTimeBudget:
    """Conservative elapsed-hour cap across restarts; idle time counts, no fees."""
    def __init__(self, path, hours, *, now=None):
        self.path = Path(path)
        if isinstance(hours, bool) or not isinstance(hours, (int, float)) or not math.isfinite(hours) or hours <= 0:
            raise ValueError("Invalid local time limit")
        self.hours = float(hours)
        self.stage_gpu_hours_limit = None
        now = time.time() if now is None else now
        if not math.isfinite(now) or now < 0:
            raise ValueError("Invalid local clock")
        if self.path.exists():
            self.snapshot = json.loads(self.path.read_text(encoding="utf-8"))
            if self.snapshot.get("schema") != "local-time-budget-v1":
                raise ValueError("Wrong local ledger schema")
            if self.hours < self.snapshot["approved_gpu_hours"]:
                raise ValueError("Local cap cannot be reduced on resume")
        else:
            self.snapshot = {"schema":"local-time-budget-v1", "started_at":now,
                "last_checked_at":now, "approved_gpu_hours":self.hours,
                "billing_status":"NOT_APPLICABLE_LOCAL", "stop_request":None}
        self.check("startup", now=now)

    def _persist(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.path.with_name(self.path.name + ".partial")
        with temp.open("w", encoding="utf-8") as stream:
            json.dump(self.snapshot, stream, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, self.path)

    def check(self, stage, *, now=None):
        now = time.time() if now is None else now
        if not math.isfinite(now) or now < self.snapshot["last_checked_at"]:
            raise ValueError("Local budget clock moved backwards")
        elapsed = (now-self.snapshot["started_at"])/3600
        cap = self.hours
        if self.stage_gpu_hours_limit is not None:
            cap = min(cap,self.stage_gpu_hours_limit)
        reached = elapsed >= cap
        persist = (reached or stage != self.snapshot.get("stage")
                   or now-self.snapshot.get("last_persisted_at",0) >= 30
                   or self.snapshot["approved_gpu_hours"] != self.hours)
        self.snapshot.update(last_checked_at=now, stage=stage, elapsed_wall_hours=elapsed,
            approved_gpu_hours=self.hours, active_gpu_hours_limit=cap, limit_reached=reached)
        if persist:
            self.snapshot["last_persisted_at"]=now
            self._persist()
        return reached

    def request_stop(self, stage):
        self.snapshot["stop_request"]={"stage":stage,"status":"LOCAL_TRAINING_PAUSE_ONLY"}
        self._persist()
