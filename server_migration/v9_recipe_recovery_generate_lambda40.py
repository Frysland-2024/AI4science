"""Create the 40-only recovery launcher from the exact frozen 25.73 source."""
import argparse, hashlib
from pathlib import Path

BASE_SHA="f44ae4638e42ce733510a8f1d36eb38a75a03e26aba63087310e776a7e099f63"
OLD="v11_v9_recipe_recovery_20261207"
NEW="v11_v9_recipe_recovery_lambda40_20261207"

def generate(home):
    first=home/"_local"/OLD/"run_recovery.py"
    raw=first.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=BASE_SHA:
        raise RuntimeError("First-arm launcher differs from the audited exact source")
    text=raw.decode("utf-8")
    replacements=[
        ("v11_v9_recipe_recovery_20261207","v11_v9_recipe_recovery_lambda40_20261207",1),
        ("lambda25p73","lambda40",2),
        ("25.73","40.0",6),
        ("现在就开始吧，然后你负责在后台整理一下本地工作树并上传","先看25和40吧",1),
    ]
    for old,new,n in replacements:
        if text.count(old)!=n:
            raise RuntimeError(f"Unexpected first-arm occurrence count: {old}: {text.count(old)}")
        text=text.replace(old,new)
    result=text.encode("utf-8")
    folder=home/"_local"/NEW
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/"run_recovery.py"
    if path.exists() and path.read_bytes()!=result:
        raise RuntimeError("Refusing to replace existing variant launcher")
    if not path.exists():
        path.write_bytes(result)
    print("LAMBDA40_LAUNCHER_SHA",hashlib.sha256(result).hexdigest(),flush=True)
    return path

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--home",type=Path,required=True)
    generate(p.parse_args().home.resolve())
