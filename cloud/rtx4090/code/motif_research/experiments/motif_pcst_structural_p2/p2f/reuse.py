"""Read-only, provenance-checked reuse of identical numerical inference results."""
import numpy as np
from p2f.common import ROOT,read,sha,verify

CORE=('p2f/common.py','p2f/retrieval.py','p2f/grounding.py','p2f/evaluate.py')


class ResultCache:
    def __init__(self,cfg,graph,selection,matrix,summaries,dependencies):
        self.cfg,self.graph,self.matrix,self.summaries=cfg,graph,matrix,summaries
        self.sources=[]
        for run_id in cfg.get('study',{}).get('reuse_run_ids',[]):
            for mode in ('full','smoke','pilot'):
                base=ROOT/'results'/run_id/mode
                if not (base/'provenance.json').exists(): continue
                provenance=read(base/'provenance.json')
                # Any numerical code/config/dependency difference invalidates reuse.
                if any(provenance['code'].get(name)!=sha(ROOT/name) for name in CORE): continue
                if provenance.get('dependencies')!=dependencies: continue
                if any(cfg.get(k)!=v for k,v in provenance['config'].items() if k!='study'): continue
                folder=base/graph
                scores=folder/'full_scores.npz'
                proof=folder/'full_scores_proof.json'
                if not scores.exists() or not proof.exists(): continue
                verify(sha(scores)==read(proof)['sha256'],'reuse full-score checksum mismatch')
                with np.load(scores,allow_pickle=False) as z:
                    rows={(int(i),int(d)):row.copy() for (i,d),row in zip(z['indices'],z['scores'])}
                self.sources.append((run_id,mode,folder,rows))

    def get(self,query,ordinal,run_id,eval_cfg,stress):
        i,d=query
        needed=3 if ordinal<eval_cfg['random_variance_queries_per_graph'] else 1
        for source_id,mode,folder,rows in self.sources:
            path=folder/'queries'/f'{i}-{d}.json'
            if not path.exists() or query not in rows: continue
            if not np.array_equal(rows[query],self.matrix[query]): continue
            rec=read(path)
            verify(rec['run_id']==source_id and rec['query_id']==f'{self.graph}:{i}:{d}','reuse query identity mismatch')
            verify(rec['full']==self.summaries[query],'reuse baseline metrics mismatch')
            verify(rec['degree_mode']=='fixed_full_degree' and rec['entity_batch_context']=='historical_batch','reuse inference protocol mismatch')
            if stress and not rec['pressure']: continue
            if any(len(m['random'])<needed for m in rec['methods'].values()): continue
            local=set(rec['diagnostics']['local_facts'])
            for m in rec['methods'].values():
                verify(set(m['facts'])<=local and (m['name']=='G_q' or len(m['facts'])<=m['budget']),'reuse observation/budget mismatch')
                for control in m['random']:
                    verify(set(control['facts'])<=local and len(control['facts'])==len(m['facts']),'reuse random-control mismatch')
                m['random']=m['random'][:needed]
            if not stress: rec['pressure']={}
            rec['reused_from']=dict(run_id=source_id,mode=mode,path=str(path),sha256=sha(path),
                full_logits_bitwise_equal=True,numerical_code_equal=True,
                note='Auxiliary repetitions trimmed to predefined pilot quotas; original JSON remains untouched')
            rec['run_id']=run_id
            return rec
        return None
