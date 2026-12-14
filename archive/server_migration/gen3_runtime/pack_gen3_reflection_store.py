"""Pack audited Gen3 native reflection rows into exact mmap shards (never Test)."""
from __future__ import annotations
import argparse,json,os
from pathlib import Path
from collections import Counter
import numpy as np
from run_pilot1000 import P, sha, put, ensure
from verify_reflection_only import OWNER14_SHA

REFLECTION=np.dtype([('hkl','<i4',(3,)),('mult','<i4'),('d','<f8'),('fsq','<f8')])
CLASS=('triclinic','monoclinic','orthorhombic','tetragonal','trigonal','hexagonal','cubic')
MAX_SHARD_REFLECTIONS=2_000_000
EXPECTED={'train':108478,'validation':23245}

def receipt_entry(cache,row):
    p=cache/'outputs'/row['material_id']/'checked.json'
    q=json.loads(p.read_text())
    for k,l in [('material_id','material_id'),('record_sha256','record_sha256'),('parent_id','parent_id'),('system','system')]:
        if row[k]!=q[l]:
            raise ValueError(f'manifest conflict on {k}: {p}')
    f=p.with_name('reflections.npz')
    if sha(f)!=q['npz_sha256']:raise ValueError(f'cache checksum mismatch: {f}')
    return f,q

def pack(cache, dest, rows, parent_contract):
    if dest.exists():
        raise FileExistsError('Use a new destination; do not overwrite previous receipts.')
    dest.mkdir(parents=True)
    files=[];group=[];current=0;seen=set();n_by=Counter()
    index=dest/'index.jsonl'
    with index.open('w',encoding='utf-8',newline='\n') as ind:
        def flush():
            if not group:return
            ensure()
            s=len(files)
            prefix=f'{s:04d}'
            payload=dest/f'{prefix}.reflections.npy'
            metric=dest/f'{prefix}.metrics.npy'
            ar=np.lib.format.open_memmap(payload,mode='w+',dtype=REFLECTION,shape=(sum(r['n'] for r in group),))
            geom=np.lib.format.open_memmap(metric,mode='w+',dtype='<f8',shape=(len(group),3,3))
            offset=0
            for i,r in enumerate(group):
                if (i%32)==0:ensure()
                f,q=receipt_entry(cache,r)
                with np.load(f,allow_pickle=False) as z:
                    n=r['n'];dst=ar[offset:offset+n]
                    assert z['hkl'].shape==(n,3) and z['multiplicity'].shape==(n,)
                    assert np.isfinite(z['d']).all() and np.isfinite(z['fsq']).all()
                    for key,inp in [('hkl','hkl'),('mult','multiplicity'),('d','d'),('fsq','fsq')]:
                        src=z[inp]
                        assert src.dtype==dst[key].dtype
                        dst[key]=src
                    del dst
                    G=z['reciprocal_metric']
                    assert G.dtype==geom.dtype and G.shape==(3,3) and np.linalg.eigvalsh(G).min()>0
                    geom[i]=G
                ind.write(json.dumps(dict(material_id=r['material_id'],parent_id=r['parent_id'],split=r['split'],
                    label=CLASS.index(r['system']),class_name=r['system'],record_sha256=r['record_sha256'],
                    native_npz_sha256=q['npz_sha256'],shard=s,begin=offset,stop=offset+n,metric_row=i),separators=(',',':'))+'\n')
                offset+=n
            ar.flush();geom.flush();del ar,geom
            files.append(dict(shard=s,n=len(group),reflection_count=offset,arrays={
                p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in [payload,metric]}))
            print('packed shard',s,offset,flush=True)
        for row in rows:
            ensure() if len(seen)%64==0 else None
            assert row['split'] in EXPECTED and row['parent_id'] not in seen
            seen.add(row['parent_id']);n_by[row['split']]+=1
            n=int(row['n'])
            if n<1 or n>MAX_SHARD_REFLECTIONS:raise ValueError(f'invalid per-parent shard request {n}')
            if current+n>MAX_SHARD_REFLECTIONS:
                flush();group=[];current=0
            group.append(row);current+=n
        flush()
    summary=dict(format='gen3-native-reflection-mmap-v1',scope=list(EXPECTED),origin=parent_contract,counts=n_by,
                 index_hash=sha(index),shards=files,intensity='raw F squared; not a rendered spectrum')
    put(dest/'PACKED_RECEIPT.json',summary)
    return summary

def open_shard(dest,s):
    base=dest/f'{s:04d}'
    return (np.load(base.with_suffix('.reflections.npy'),mmap_mode='r',allow_pickle=False),
            np.load(base.with_suffix('.metrics.npy'),mmap_mode='r',allow_pickle=False))

def smoke(dest):
    candidate=P/'receipts/HEALTH_GATE_14_TRAIN_PARENT_MANIFEST.json'
    assert sha(candidate)==OWNER14_SHA
    rows=json.loads(candidate.read_text())['parents']
    cache=P/'pilot_130_train1000'
    for row in rows:
        f,q=receipt_entry(cache,row)
        row['n']=q['reflections']
    r=pack(cache,dest,rows,{'scope':'train-only engineering smoke','parent_manifest_sha256':OWNER14_SHA})
    assert r['counts']=={'train':14}
    for line in (dest/'index.jsonl').read_text().splitlines():
        row=json.loads(line)
        a,b=open_shard(dest,row['shard'])
        p=a[row['begin']:row['stop']]
        f=cache/'outputs'/row['material_id']/'reflections.npz'
        with np.load(f,allow_pickle=False) as z:
            assert all(np.array_equal(p[k],z[j]) for k,j in [('hkl','hkl'),('mult','multiplicity'),('d','d'),('fsq','fsq')])
            assert np.array_equal(b[row['metric_row']],z['reciprocal_metric'])
    print('RAW_FIELDS_AND_METRIC_BIT_EXACT',len(rows),flush=True)

def production(dest):
    cache=P/'cache_130_trainval_v1'
    r=cache/'CACHE_STATUS.json'; rr=json.loads(r.read_text())
    idx=cache/'CACHE_MANIFEST.jsonl'
    assert rr['complete'] and rr['verified']==EXPECTED and sha(idx)==rr['manifest_sha256']
    rows=[]
    with idx.open(encoding='utf-8') as f:
        for line in f:
            q=json.loads(line)
            rows.append({**q,'n':q['reflections']})
    assert Counter(x['split'] for x in rows)==EXPECTED
    # Canonical group order is the legacy sampler dataset key, not worker completion.
    rows.sort(key=lambda x:(x['split'],x['material_id']))
    r=pack(cache,dest,rows,{'verified_scope':'train+validation','source_receipt_sha256':sha(r),'source_index_sha256':sha(idx)})
    assert r['counts']==EXPECTED
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dest',type=Path);p.add_argument('--smoke',action='store_true');q=p.parse_args()
    (smoke if q.smoke else production)(q.dest)
