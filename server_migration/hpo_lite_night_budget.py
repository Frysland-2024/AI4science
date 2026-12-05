"""Windows-local off-peak wall-runtime ledger; no training or scheduling API."""
from datetime import datetime, time, timedelta
import json
import math
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
import time as ticks

OPEN,CLOSE=time(1),time(11)
DRAIN=timedelta(minutes=2)
POLICY="hpo-lite-local-01-11-with-drain-v2-heartbeat"
HEARTBEAT_SECONDS=5.0

class NoNightWindow(Exception):
    """Clean no-start: outside window, on battery, or no remaining budget."""

def local_now():
    return datetime.now().astimezone()

def bounds(wall):
    if not isinstance(wall,datetime) or wall.utcoffset() is None:
        raise ValueError("an aware Windows-local clock is required")
    return wall.replace(hour=1,minute=0,second=0,microsecond=0),wall.replace(hour=11,minute=0,second=0,microsecond=0)

def permitted(wall):
    start,end=bounds(wall)
    return start <= wall < end-DRAIN

def windows_ac():
    import ctypes
    class Power(ctypes.Structure):
        _fields_=[("ac",ctypes.c_byte),("flags",ctypes.c_byte),("pct",ctypes.c_byte),
                  ("status",ctypes.c_byte),("seconds",ctypes.c_uint32),("full",ctypes.c_uint32)]
    state=Power()
    return bool(ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(state))) and state.ac==1

class OffPeakBudget:
    """Construct only while holding the one-writer campaign lock.

    Reserve at most the remaining active portion of the current night before
    work begins. Durable heartbeats record actual active time; after a hard
    loss, add only the last measured interval plus a bounded heartbeat tail.
    Offline time is never charged.
    """
    def __init__(self,path,hours,approval_sha,*,wall=local_now,mono=ticks.monotonic,ac=windows_ac):
        now=wall()
        if not permitted(now):
            raise NoNightWindow("outside the allowed local training interval")
        if not ac():
            raise NoNightWindow("AC power required")
        if type(hours) not in (int,float) or not math.isfinite(hours) or not 0<hours<=168:
            raise ValueError("invalid runtime cap")
        if not isinstance(approval_sha,str) or re.fullmatch(r"[a-f0-9]{64}",approval_sha) is None:
            raise ValueError("invalid approval digest")
        self.path=Path(path)
        self.wall,self.mono,self.ac=wall,mono,ac
        self.start_wall,self.start_mono=now,mono()
        self._last_heartbeat=0.0
        self.reason=None
        cap=hours*3600
        if self.path.exists():
            self.data=json.loads(self.path.read_bytes())
            if (self.data.get("schema")!=POLICY or self.data.get("approval_sha256")!=approval_sha
                    or self.data.get("cap_seconds")!=cap):
                raise ValueError("night budget or authorized campaign identity changed")
        else:
            self.data=dict(schema=POLICY,cap_seconds=cap,approval_sha256=approval_sha,
                           used_seconds=0.,active=None,history=[])
        used=self.data["used_seconds"]
        if (type(used) not in (int,float) or not math.isfinite(used) or not 0<=used<=cap
                or not isinstance(self.data["history"],list)):
            raise ValueError("invalid durable budget state")
        active=self.data["active"]
        if active is not None:
            observed=active.get("elapsed_seconds")
            tail=active.get("uncertain_tail_upper_bound_seconds")
            reserved=active.get("reserved_seconds")
            if (type(reserved) not in (int,float) or not math.isfinite(reserved) or not 0<reserved<=cap-used
                    or type(observed) not in (int,float) or not math.isfinite(observed) or not 0<=observed<=reserved
                    or type(tail) not in (int,float) or not math.isfinite(tail) or not 0<=tail<=HEARTBEAT_SECONDS
                    or observed+tail>reserved+1e-6 or used+observed+tail>cap+1e-6):
                raise ValueError("invalid surviving heartbeat reservation")
            charged=observed+tail
            self.data["used_seconds"]+=charged
            self.data["history"].append(dict(active,observed_active_seconds=observed,
                unverified_tail_upper_bound_seconds=tail,charged_seconds=charged,
                reason="prior_exit_unverified"))
            self.data["active"]=None
            self._persist()
        remaining=cap-self.data["used_seconds"]
        if remaining<=0:
            raise NoNightWindow("approved active-time cap exhausted")
        self.cutoff=bounds(now)[1]-DRAIN
        self.reserved=min(remaining,(self.cutoff-now).total_seconds())
        self.data["active"]=dict(start=now.isoformat(),window_cutoff=self.cutoff.isoformat(),
                                 reserved_seconds=self.reserved,elapsed_seconds=0.0,
                                 uncertain_tail_upper_bound_seconds=min(HEARTBEAT_SECONDS,self.reserved),
                                 heartbeat_wall=now.isoformat())
        self._persist()
        self._closed=False

    def _persist(self):
        tmp=None
        try:
            with NamedTemporaryFile(dir=self.path.parent,suffix=".partial",mode="w",encoding="utf8",delete=False) as f:
                tmp=Path(f.name)
                json.dump(self.data,f,ensure_ascii=True,sort_keys=True,allow_nan=False)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp,self.path)
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)

    def check(self,stage,**_):
        if self._closed or self.reason is not None:
            return True
        now=self.wall()
        elapsed=self.mono()-self.start_mono
        if (not isinstance(now,datetime) or now.utcoffset()!=self.start_wall.utcoffset()
                or not math.isfinite(elapsed) or elapsed<0
                or abs((now-self.start_wall).total_seconds()-elapsed)>120):
            self.reason="clock_changed"
        elif not self.ac():
            self.reason="ac_lost"
        elif not permitted(now) or now>=self.cutoff:
            self.reason="window_closed"
        elif elapsed>=self.reserved:
            self.reason="budget_exhausted"
        if elapsed-self._last_heartbeat>=HEARTBEAT_SECONDS:
            observed=min(elapsed,self.reserved)
            tail=min(HEARTBEAT_SECONDS,max(0.0,self.reserved-observed))
            active=self.data["active"]
            active.update(elapsed_seconds=observed,uncertain_tail_upper_bound_seconds=tail,
                          heartbeat_wall=now.isoformat())
            self._persist()
            self._last_heartbeat=elapsed
        return self.reason is not None

    def request_stop(self,stage):
        self.close(self.reason or stage)

    def close(self,reason="normal_exit"):
        if self._closed:
            return
        elapsed=max(0.,self.mono()-self.start_mono)
        if not math.isfinite(elapsed):
            elapsed=self.reserved
        charged=min(self.reserved,elapsed)
        self.data["used_seconds"]+=charged
        self.data["history"].append(dict(self.data["active"],reason=reason,
            observed_active_seconds=charged,unverified_tail_upper_bound_seconds=0.0,
            charged_seconds=charged))
        self.data["active"]=None
        self._persist()
        self._closed=True
