"""Crash-releasing cross-process advisory file locks; lock files may persist safely."""
from contextlib import contextmanager
import os
from pathlib import Path
import time

class LockTimeout(TimeoutError):
    pass

@contextmanager
def process_lock(path, *, timeout=30.0):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    stream=path.open("a+b")
    acquired=False
    started=time.monotonic()
    try:
        if os.name=="nt":
            import msvcrt
            stream.seek(0,os.SEEK_END)
            if stream.tell()==0:
                stream.write(bytes((0,)))
                stream.flush()
            while True:
                try:
                    stream.seek(0)
                    msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
                    acquired=True
                    break
                except OSError:
                    if time.monotonic()-started>=timeout:
                        raise LockTimeout(f"timed out waiting for {path.name}")
                    time.sleep(0.05)
        else:
            import fcntl
            while True:
                try:
                    fcntl.flock(stream.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
                    acquired=True
                    break
                except BlockingIOError:
                    if time.monotonic()-started>=timeout:
                        raise LockTimeout(f"timed out waiting for {path.name}")
                    time.sleep(0.05)
        yield
    finally:
        if acquired:
            if os.name=="nt":
                import msvcrt
                stream.seek(0)
                msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(),fcntl.LOCK_UN)
        stream.close()
