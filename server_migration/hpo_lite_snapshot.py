"""Immutable rung snapshots; never point the receipt at mutable last.pt."""
import hashlib
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

CANDIDATE=re.compile(r"A[0-3]-(anchor|lambda12)")
DIGEST=re.compile(r"[0-9a-f]{64}")

def _hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()

def freeze_checkpoint(root,candidate,target,last_path,expected_sha256):
    root=Path(root).resolve(strict=True)
    last=Path(last_path).resolve(strict=True)
    if (CANDIDATE.fullmatch(candidate) is None or type(target) is not int or target not in (10,20,50)
            or DIGEST.fullmatch(expected_sha256) is None or not last.is_relative_to(root)
            or not last.is_file()):
        raise ValueError("invalid snapshot request")
    folder=root/"rungs"/candidate
    if not folder.resolve().is_relative_to(root):
        raise ValueError("snapshot path escapes study")
    folder.mkdir(parents=True,exist_ok=True)
    dest=folder/f"epoch{target}.pt"
    if dest.is_symlink():
        raise ValueError("snapshot must not be a symlink")
    rel=dest.relative_to(root).as_posix()
    if dest.exists():
        if _hash(dest)!=expected_sha256:
            raise ValueError("refuse replacement of immutable checkpoint")
        return rel
    temp=None
    try:
        with NamedTemporaryFile(dir=folder,suffix=".partial",delete=False) as copy:
            temp=Path(copy.name)
            digest=hashlib.sha256()
            with last.open("rb") as stream:
                while block:=stream.read(1 << 20):
                    copy.write(block)
                    digest.update(block)
            if digest.hexdigest()!=expected_sha256:
                raise ValueError("checkpoint bytes differ from rung result")
            copy.flush()
            os.fsync(copy.fileno())
        try:
            os.link(temp,dest)  # atomically publish without replacing another file
        except FileExistsError:
            if dest.is_symlink() or _hash(dest)!=expected_sha256:
                raise ValueError("another writer published a different checkpoint")
        return rel
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
