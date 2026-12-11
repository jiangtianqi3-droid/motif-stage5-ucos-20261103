import itertools,time
import numpy as np
import torch
from motif import tasks
from common import make_data
from s7util import *

POOLS=[['B0'],['B1_s'+str(s) for s in SEEDS],['B2_s'+str(s) for s in SEEDS],['B0+Dstar'],['B2_s'+str(s)+'+Dstar' for s in SEEDS]]

def weight_grid():
    return np.array([v for v in itertools.product(range(5),repeat=5) if sum(v)==4],np.float32)/4

def pooled(maps,at,stop):
    # Equal seed pool, before learning the five family weights. No best-seed pick.
    return np.stack([np.mean(np.stack([np.asarray(z[at:stop]) for z in ms]),axis=0) for ms in maps])

@torch.no_grad()
def evaluate(rec,weights):
    weights=np.asarray(weights,np.float32).reshape(-1,5);n=rec['queries']
    maps=[[np.load(artifact(rec['key'],m).with_suffix('.rrf.npy'),mmap_mode='r') for m in pool] for pool in POOLS]
    shape=(n,2,rec['nodes']);assert all(z.shape==shape for pool in maps for z in pool)
    z=load(S6/rec['file']);d,truth=make_data(z,device='cuda')
    triples=torch.cat([d.target_edge_index,d.target_edge_type[None]]).T
    ranks=np.empty((len(weights),n,2),np.int64);w=torch.from_numpy(weights).cuda()
    for at in range(0,n,4):
        stop=min(n,at+4);batch=triples[at:stop];masks=tasks.strict_negative_mask(truth,batch)
        values=torch.from_numpy(pooled(maps,at,stop)).cuda()
        for dr in range(2):
            feature=values[:,:,dr,:].reshape(5,-1)
            score=(w@feature).reshape(len(weights),stop-at,d.num_nodes)
            answer=batch[:,1 if dr==0 else 0]
            positive=score.gather(2,answer[None,:,None].expand(len(weights),-1,1))
            ranks[:,at:stop,dr]=(((score>=positive)&masks[dr][None]).sum(2)+1).cpu().numpy()
        if at%128==0:emit('RRF',key=rec['key'],done=at,total=n,weight_vectors=len(weights))
    del maps,d,truth,z
    torch.cuda.empty_cache()
    return ranks

def source_rrf(records):
    weights=weight_grid();assert len(weights)==70
    rows=[];allr=[]
    for rec in records:
        ranks=evaluate(rec,weights);allr.append(ranks)
        for i,w in enumerate(weights):rows.append(dict(source=rec['key'],weight_index=i,weights=w.tolist(),**metric(ranks[i])))
        npz(ROOT/'results'/('source_rrf_'+rec['key']+'.npz'),weights=weights,ranks=ranks)
    scores=np.mean([[metric(a[i])['mrr'] for a in allr] for i in range(len(weights))],axis=1)
    maximum=float(scores.max())
    best=min(np.flatnonzero(scores>=maximum-1e-12),key=lambda i:(int((weights[i]>0).sum()),tuple(weights[i])))
    csvout(ROOT/'results/source_rrf_grid.csv',[dict(r,weights=__import__('json').dumps(r['weights'])) for r in rows])
    result=dict(weights=weights[best].tolist(),weight_index=int(best),source_macro_mrr=float(scores[best]),
                pools=read(ROOT/'protocol.json')['RRF']['pools'],candidates=70,selected_at=now())
    dump(ROOT/'results/rrf_selection.json',result)
    return result

def target_rrf(records):
    w=read(ROOT/'frozen.json')['rrf']['weights']
    for rec in records:
        p=artifact(rec['key'],'Dual-Ensemble')
        if p.exists():continue
        ranks=evaluate(rec,[w])[0]
        base=load(artifact(rec['key'],'B0'))
        npz(p,ranks=ranks,triples=base['triples'],degree=base['degree'])
        dump(p.with_suffix('.json'),dict(weights=w,npz_sha256=sha(p),completed_at=now(),**metric(ranks)))
