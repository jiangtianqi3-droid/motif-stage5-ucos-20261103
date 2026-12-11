import csv, hashlib, json, os
from pathlib import Path
from datetime import datetime, timezone, timedelta
import numpy as np

ROOT=Path(__file__).resolve().parent
S6=ROOT.parent/'motif-stage6-entity-degree-p0p1-v2'
HISTORY=ROOT.parent/'topology-semantic-stage4-20261102'
SEEDS=[1024,2026,3407]

def now(): return datetime.now(timezone(timedelta(hours=8))).isoformat()
def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def identity(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def arrsha(*xs):
    h=hashlib.sha256()
    for x in xs:h.update(np.ascontiguousarray(x).tobytes())
    return h.hexdigest()
def dump(p,v,exclusive=False):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    data=json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)
    if exclusive:
        with p.open('x',encoding='utf-8') as f:f.write(data)
    else:
        t=p.with_name(p.name+'.tmp');t.write_text(data,encoding='utf-8');os.replace(t,p)
def npz(p,**xs):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp')
    with t.open('wb') as f:np.savez_compressed(f,**xs)
    os.replace(t,p)
def load(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def csvout(p,rows):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)
def emit(event,**kw):
    v=dict(at=now(),event=event,**kw);print(json.dumps(v,ensure_ascii=False),flush=True)
    dump(ROOT/'status.json',v)
def metric(r):
    r=np.asarray(r,dtype=float)
    return dict(mrr=float((1/r).mean()),hits_at_1=float((r<=1).mean()),hits_at_3=float((r<=3).mean()),hits_at_10=float((r<=10).mean()))
def tag(cfg):return cfg['kind']+'_'+identity(cfg)[:12]
def artifact(key,method):return ROOT/'evaluation'/key/(method+'.npz')
def codehash():
    return {str(p.relative_to(ROOT)):sha(p) for p in sorted(list(ROOT.glob('*.py'))+list(ROOT.glob('*.sh'))+list((ROOT/'runtime').rglob('*.py'))+[ROOT/'protocol.json'])}
