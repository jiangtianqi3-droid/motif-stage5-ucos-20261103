"""Compare the original six-layer gates with the mean/tile adapter, on CPU."""
from pathlib import Path
import argparse
import numpy as np
from p2f.common import ROOT,config,dump,read,emit
from p2.assets import Target,p1_root
from p1.assets import load
from p1.retrieval import Retriever

parser=argparse.ArgumentParser()
parser.add_argument('--all',action='store_true')
args=parser.parse_args()
cfg=config()
p1=p1_root()
folder=ROOT/'results/replay_diagnosis'
folder.mkdir(parents=True,exist_ok=True)
table=read(p1/'source_calibration.json')['table']
diagnosis=[]
for graph in (cfg['datasets'] if args.all else ['FBIngram_25']):
    view=Target(graph,p1,folder)
    queries=[(int(i),d) for i in view.indices for d in (0,1)] if args.all else [(618,0)]
    relations=set(int(view.asset.queries[i,d,1]) for i,d in queries)
    original={q:load(view.gate_dir/f'{q}.npz') for q in relations}
    reconstructed={q:dict(layers=np.tile(view.gate(q),(6,1))) for q in relations}
    real=Retriever(view.graph,original,table,cfg)
    tiled=Retriever(view.graph,reconstructed,table,cfg) if not args.all else None
    mismatches=[]
    for ordinal,(i,d) in enumerate(queries):
        job,_=view.job(i,d)
        h,r,c=job['head'],job['relation'],job['candidates']
        out=real.query(h,r,c,32,('R0','R1','R2','R3','R4'))
        for arm,value in out.items():
            expected=set(job['arms'][arm]['ids'])
            actual=set(value['ids'])
            if actual!=expected:
                mismatches.append(dict(query_id=job['query_id'],arm=arm,added=sorted(actual-expected),removed=sorted(expected-actual)))
        if tiled:
            bad=tiled.query(h,r,c,32,('R0','R1','R2','R3','R4'))
            row=dict(query_id=job['query_id'],relation=r,gate_dtype=str(original[r]['layers'].dtype),
                max_gate_rounding=float(np.max(np.abs(original[r]['layers'].mean(0)-reconstructed[r]['layers'].mean(0)))),
                arms={a:dict(original_match=set(out[a]['ids'])==set(job['arms'][a]['ids']),
                    reconstructed_match=set(bad[a]['ids'])==set(job['arms'][a]['ids']),
                    original_ids=out[a]['ids'],reconstructed_ids=bad[a]['ids'],archived_ids=job['arms'][a]['ids']) for a in out})
            diagnosis.append(row)
            dump(folder/'failing_query.json',row)
        if (ordinal+1)%100==0:
            emit('replay_audit_progress',dataset=graph,queries=ordinal+1,total=len(queries),mismatches=len(mismatches))
    row=dict(dataset=graph,queries=len(queries),mismatches=mismatches,all_exact=not mismatches)
    diagnosis.append(row)
    dump(folder/f'{graph}.json',row)
    emit('replay_audit_complete',**row)
dump(folder/('all_graphs.json' if args.all else 'diagnosis.json'),diagnosis)
