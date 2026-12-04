"""Windows transfer verification and extraction; no experiment execution."""
import argparse
import hashlib
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile
import zipfile
from verify_source_snapshot import read_and_validate_manifest, verify_extracted_tree

ARCHIVES = ("source_snapshot.zip", "structure_shards.zip", "peak_cache_bundle.zip",
            "a0_reference_checkpoint.zip", "validation_panel_bundle.zip")
REQUIRED = set(ARCHIVES) | {"payload_contract.py", "verify_source_snapshot.py",
    "start_server.sh", "start_windows.ps1", "START.bat", "prepare_windows.py", "README_WINDOWS.txt"}
def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() if hasattr(hashlib,"file_digest") else old_digest(stream)
def old_digest(stream):
    h=hashlib.sha256()
    for block in iter(lambda:stream.read(1024*1024),b""): h.update(block)
    return h.hexdigest()
def verify(kit):
    checks={}
    for line in (kit/"SHA256SUMS.txt").read_text(encoding="utf-8-sig").splitlines():
        sha,sep,name=line.partition("  ")
        if not sep or not re.fullmatch("[0-9a-fA-F]{64}",sha) or name in checks or name not in REQUIRED:
            raise ValueError("Unexpected checksum entry: "+line)
        checks[name]=sha.lower()
    if set(checks)!=REQUIRED: raise ValueError("Missing required checksum entries")
    for name,expected in checks.items():
        f=kit/name
        if not f.is_file() or digest(f)!=expected: raise ValueError("SHA mismatch: "+name)
        print("PASS SHA256",name,flush=True)
    return read_and_validate_manifest(kit/"source_snapshot.zip")
def members(z):
    seen=set()
    for item in z.infolist():
        n=item.filename.rstrip("/")
        p=PurePosixPath(n)
        key=n.casefold()
        if (not p.parts or p.parts[0]!="AI4science" or ".." in p.parts or "\\" in n or ":" in n
            or p.is_absolute() or key in seen or (item.external_attr>>16)&0o170000==0o120000
            or any(x.endswith((".", " ")) or x.split(".")[0].upper() in
                   {"CON","PRN","AUX","NUL",*(f"COM{i}" for i in range(1,10)),*(f"LPT{i}" for i in range(1,10))}
                   for x in p.parts)):
            raise ValueError("Unsafe/colliding ZIP member: "+n)
        seen.add(key)
        yield item
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--dest", type=Path, required=True)
    p.add_argument("--verify-only",action="store_true")
    a=p.parse_args()
    kit=Path(__file__).resolve().parent
    manifest=verify(kit)
    print("SOURCE VERIFIED",manifest.get("source_git_commit"),flush=True)
    if a.verify_only: return
    dest=a.dest.resolve()
    dest.mkdir(parents=True,exist_ok=True)
    root=dest/"AI4science"
    marker=dest/".v11_payload_sha256"
    checksum=digest(kit/"SHA256SUMS.txt")
    if root.exists():
        if not marker.is_file() or marker.read_text().strip()!=checksum:
            raise ValueError("Existing extraction has no matching receipt; choose a fresh destination")
        verify_extracted_tree(manifest,root)
        print("Existing verified source reused; runtime payload checks follow.",flush=True)
        return
    total=0
    for archive in ARCHIVES:
        with zipfile.ZipFile(kit/archive) as z: total+=sum(i.file_size for i in members(z))
    if shutil.disk_usage(dest).free < total+2*1024**3: raise ValueError("Insufficient extraction space")
    with tempfile.TemporaryDirectory(prefix=".v11_extract_",dir=dest) as td:
        stage=Path(td)
        for archive in ARCHIVES:
            print("Extract",archive,flush=True)
            with zipfile.ZipFile(kit/archive) as z:
                for item in members(z):
                    target=stage.joinpath(*PurePosixPath(item.filename).parts)
                    if target.exists() and not item.is_dir(): raise ValueError("Overlapping archive member: "+item.filename)
                    z.extract(item,stage)
        verify_extracted_tree(manifest,stage/"AI4science")
        os.replace(stage/"AI4science",root)
    marker.write_text(checksum+"\n",encoding="ascii")
    print("EXTRACTION PASS",root,flush=True)
if __name__=="__main__": main()
