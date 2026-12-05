"""Reproduce local source extraction from pinned, authorized archives."""
import argparse,hashlib,json,shutil,zipfile
from pathlib import Path,PurePosixPath
from cnrs_expansion_references import sha
from audit_opxrd_cnrs_expansion import SOURCE_SHA

STRUCTURE_SHA="e1f1b2486cee1eb371b7bce10ba5d94feb2441664125a81ea317ffafd5f77a23"
KEEP={"train_structures.jsonl.gz","validation_structures.jsonl.gz","test_structures.jsonl.gz","parent_split_manifest.csv","same_parent_aliases.csv"}
def unpack_cnrs(archive,out):
    if sha(archive)!=SOURCE_SHA:raise ValueError("unexpected opXRD release")
    with zipfile.ZipFile(archive) as z:
        names={i.filename:i for i in z.infolist() if PurePosixPath(i.filename).parent.as_posix()=="CNRS" and i.filename.endswith(".json")}
        expected={f"CNRS/pattern_{i}.json" for i in range(1052)}
        if names.keys()!=expected or sum(i.filename in expected for i in z.infolist())!=1052:
            raise ValueError("unexpected CNRS membership")
        out.mkdir(exist_ok=False,parents=True)
        for n in sorted(names):
            with z.open(names[n]) as f,(out/PurePosixPath(n).name).open("xb") as g:
                shutil.copyfileobj(f,g)
def unpack_structures(archive,out):
    out.mkdir(exist_ok=False,parents=True)
    stage=out/"structure_shards.zip"
    with zipfile.ZipFile(archive) as z,z.open("structure_shards.zip") as f,stage.open("xb") as g:
        shutil.copyfileobj(f,g,4*1024**2)
    if sha(stage)!=STRUCTURE_SHA:raise ValueError("unexpected V11 structure shard archive")
    with zipfile.ZipFile(stage) as z:
        paths=[i for i in z.infolist() if PurePosixPath(i.filename).name in KEEP]
        if len(paths)!=len(KEEP) or {PurePosixPath(i.filename).name for i in paths}!=KEEP:
            raise ValueError("unexpected V11 structure shard paths")
        for i in paths:
            with z.open(i) as f,(out/PurePosixPath(i.filename).name).open("xb") as g:
                shutil.copyfileobj(f,g,4*1024**2)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("kind",choices=("opxrd-cnrs","v11-reference-structures"))
    p.add_argument("archive",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args()
    (unpack_cnrs if a.kind=="opxrd-cnrs" else unpack_structures)(a.archive,a.out)
