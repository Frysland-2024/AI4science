"""Inventory the exact frozen Train/Val parent pool. Never read Test."""
import collections, gzip, hashlib,json,math
from pathlib import Path
local=Path(__file__).resolve().parent
directory=local.parent/'cnrs_expansion_20261205/v11_reference_structures'
saved=local/'receipts'
def digest(a): return hashlib.sha256(a).hexdigest()
def fs(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def lines(p):
    with gzip.open(p,'rb') as f:
        for i,raw in enumerate(f,1):
            x=json.loads(raw)
            yield dict(source_line=i,record_sha256=digest(raw.rstrip(b'\r\n')),
                       material_id=x['material_id'],parent_id=x['parent_structure_id'],
                       split=x['split'],system=x['crystal_system'],parent_source_hash=x['source_structure_fingerprint'],
                       n_sites=len(x['structure']['sites']))
seen={}; summaries={}; strata=collections.defaultdict(list)
pins={'train':'e6b8b841d7973f83ef73068ed5755ff810a35737e0a54a931207a4e6c6f2ebb6','validation':'0ccd53e1cc00ac18df816e70ca2e91385ad1017d207775893370b8e9762f5008'}
names=('triclinic','monoclinic','orthorhombic','tetragonal','trigonal','hexagonal','cubic')
for split,expected,expected_raw in [('train',108478,108483),('validation',23245,23246)]:
    p=directory/f'{split}_structures.jsonl.gz'
    pinned=fs(p); assert pinned==pins[split],(split,pinned)
    counts=collections.Counter(); selected={}; raw_n=0
    for row in lines(p):
        raw_n+=1
        pid=row['parent_id']
        assert row['split']==split and row['n_sites']>0
        assert seen.setdefault(pid,(split,row['system']))==(split,row['system'])
        prev=selected.get(pid)
        if prev is None or row['material_id']<prev['material_id']: selected[pid]=row
    assert raw_n==expected_raw and len(selected)==expected
    temp=saved/f'{split}.parents.inventory.partial'
    with temp.open('w',encoding='utf-8',newline='\n') as f:
        for row in sorted(selected.values(),key=lambda r:r['material_id']):
            counts[row['system']]+=1
            if split=='train':
                n=row['n_sites']; level=0 if n<=8 else 1 if n<=24 else 2 if n<=64 else 3
                strata[row['system'],level].append(row)
            f.write(json.dumps(row,separators=(',',':'),ensure_ascii=True)+'\n')
    assert sum(counts.values())==expected and set(counts)==set(names)
    target=saved/f'{split}.parents.inventory.jsonl'; temp.replace(target)
    canonical=digest("\n".join(f"{pid}|{row['material_id']}|{names.index(row['system'])}" for pid,row in sorted(selected.items())).encode())
    summaries[split]=dict(count=sum(counts.values()),raw_rows=raw_n,aliases=raw_n-expected,class_counts=dict(counts),shard_name=p.name,shard_sha256=pinned,inventory_sha256=fs(target),canonical_parent_mapping_sha256=canonical)
# Minimum three per nonempty stratum (covers rare and dense cases), remainder proportional by Hamilton apportionment.
strata={k:v for k,v in sorted(strata.items())}
m={k:min(3,len(v)) for k,v in strata.items()}; rest=1000-sum(m.values())
total=sum(len(v)-m[k] for k,v in strata.items())
q={k:rest*(len(v)-m[k])/total for k,v in strata.items()}
n={k:m[k]+math.floor(q[k]) for k in strata}
for k in sorted(strata,key=lambda k:(-(q[k]-math.floor(q[k])),k))[:1000-sum(n.values())]: n[k]+=1
pilot=[]
for k,v in strata.items():
    ordered=sorted(v,key=lambda r:digest(('GEN3_1000_PILOT_V1|'+r['parent_id']).encode()))
    pilot.extend(ordered[:n[k]])
assert len(pilot)==len({r['parent_id'] for r in pilot})==1000
p=saved/'train.pilot1000.inventory.jsonl'
p.write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in sorted(pilot,key=lambda r:r['source_line'])),encoding='utf-8')
r=dict(stages='S3 inventory only; no reflection precompute',sources=summaries,train_validation_parent_disjoint=True,
       pilot_n=len(pilot),pilot_sha256=fs(p),strata=[dict(system=k[0],size_bin=k[1],available=len(strata[k]),picked=n[k]) for k in strata],
       no_test_read=True)
(saved/'PARENT_INVENTORY.json').write_text(json.dumps(r,indent=2)+'\n',encoding='utf-8')
print(json.dumps(r,indent=2),flush=True)
