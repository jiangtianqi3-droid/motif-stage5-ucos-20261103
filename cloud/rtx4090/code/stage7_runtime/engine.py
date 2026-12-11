import gc, time, types
import numpy as np
import torch
from motif import tasks
from common import base_model,make_data
from calibration import install,ZERO,query_alpha
from s7util import ROOT,S6,HISTORY,read,dump,load,npz,sha,identity,arrsha,artifact,metric,emit

def state_hash(m):return arrsha(*[v.detach().cpu().numpy() for v in m.state_dict().values()])

class RelationCache:
    def __init__(self,m):
        self.original=m.relation_model.forward;self.memory={}
        cache=self
        def forward(self,hyper,query):
            missing=sorted(set(query.cpu().tolist())-set(cache.memory))
            for at in range(0,len(missing),2):
                ix=missing[at:at+2]
                rep=cache.original(hyper,torch.tensor(ix,device=query.device))
                for j,k in enumerate(ix):cache.memory[k]=rep[j].clone()
            return torch.stack([cache.memory[k] for k in query.cpu().tolist()])
        m.relation_model.forward=types.MethodType(forward,m.relation_model)

def model(family,seed):
    m=base_model(seed).cuda().eval()
    if family!='B0':
        from gated_model import install as relation_install
        r=read(ROOT/'model_manifest.json')[family+'_s'+str(seed)]
        path=HISTORY/r['checkpoint'];assert sha(path)==r['checkpoint_sha256']
        relation_install(m,method='C0' if family=='B1' else 'T3',freedom='joint',normalization='type')
        m.load_state_dict(torch.load(path,map_location='cpu')['model'],strict=True)
    for p in m.parameters():p.requires_grad_(False)
    return m

class Session:
    def __init__(self,rec,family='B0',seed=1024):
        self.rec,self.family,self.seed=rec,family,seed
        p=S6/rec['file'];assert sha(p)==rec['sha256']
        z=load(p);self.d,self.truth=make_data(z,device='cuda')
        self.triples=torch.cat([self.d.target_edge_index,self.d.target_edge_type[None]]).T
        assert arrsha(self.triples.cpu().numpy())==rec['query_sha256']
        assert arrsha(z['edge_index'],z['edge_type'])==rec['observed_sha256']
        self.degree=np.bincount(z['edge_index'][1],minlength=int(z['n']))
        self.m=model(family,seed);self.before=state_hash(self.m);self.cache=RelationCache(self.m)
        self.batch=4 if rec['source'] else 16
        self.runid=read(ROOT/'run_identity.json')['identity']
        del z

    @torch.no_grad()
    def evaluate(self,method,cfg,features=False):
        path=artifact(self.rec['key'],method);path.parent.mkdir(parents=True,exist_ok=True)
        jp=path.with_suffix('.json');fp=path.with_suffix('.rrf.npy')
        fingerprint=identity(dict(run=self.runid,key=self.rec['key'],family=self.family,seed=self.seed,method=method,cfg=cfg,batch=self.batch))
        if jp.exists():
            old=read(jp);assert old['fingerprint']==fingerprint
            assert sha(path)==old['npz_sha256']
            if not features or ('feature_sha256' in old and fp.exists() and sha(fp)==old['feature_sha256']):return old
        stats=install(self.m,self.d,cfg)
        n=len(self.triples);ranks=np.zeros((n,2),dtype=np.int64)
        feat=np.lib.format.open_memmap(fp,mode='w+',dtype='float32',shape=(n,2,self.d.num_nodes)) if features else None
        started=time.perf_counter();torch.cuda.reset_peak_memory_stats()
        alpha=np.zeros((n,2),np.float32)
        for at in range(0,n,self.batch):
            batch=self.triples[at:at+self.batch];masks=tasks.strict_negative_mask(self.truth,batch)
            for dr,candidate in enumerate(tasks.all_negative(self.d,batch)):
                score=self.m(self.d,candidate)
                if not torch.isfinite(score).all():raise FloatingPointError('Nonfinite scores')
                answer=batch[:,1 if dr==0 else 0]
                ranks[at:at+len(batch),dr]=tasks.compute_ranking(score,answer,masks[dr]).cpu().numpy()
                source=batch[:,0 if dr==0 else 1]
                alpha[at:at+len(batch),dr]=query_alpha(self.m.entity_model.s7_z[source],cfg).cpu().numpy()
                if feat is not None:
                    # Unfiltered candidate rank, pessimistic exact ties (# scores >= own).
                    # Truth masks are applied ONLY after fusion, never to component ranks.
                    ordered=score.sort(dim=1).values.contiguous()
                    candidate_rank=self.d.num_nodes-torch.searchsorted(ordered,score.contiguous(),right=False)
                    feat[at:at+len(batch),dr]=(1./(60+candidate_rank.float())).cpu().numpy()
            if at%128==0:emit('inference',key=self.rec['key'],method=method,done=at,total=n)
        torch.cuda.synchronize();seconds=time.perf_counter()-started
        after=state_hash(self.m);assert self.before==after
        if jp.exists():assert np.array_equal(load(path)['ranks'],ranks),'Feature rerun changed fixed-batch ranks'
        npz(path,ranks=ranks,triples=self.triples.cpu().numpy(),degree=self.degree,alpha=alpha)
        info=dict(fingerprint=fingerprint,key=self.rec['key'],family=self.family,seed=self.seed,method=method,config=cfg,
                  queries=n,batch=self.batch,seconds=seconds,peak_allocated=torch.cuda.max_memory_allocated(),
                  parameter_sha256_before=self.before,parameter_sha256_after=after,stats=stats,
                  npz_sha256=sha(path),query_sha256=self.rec['query_sha256'],completed_at=__import__('s7util').now(),**metric(ranks))
        if feat is not None:
            feat.flush();del feat
            info['feature_sha256']=sha(fp)
        dump(jp,info);emit('evaluation_complete',key=self.rec['key'],method=method,mrr=info['mrr'],seconds=seconds)
        return info

    def close(self):
        del self.cache,self.m,self.d,self.truth,self.triples
        gc.collect();torch.cuda.empty_cache()
