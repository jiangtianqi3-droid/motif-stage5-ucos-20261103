"""Read-only full-vs-singleton diagnosis; outputs are separate from main metrics."""
from pathlib import Path
import numpy as np
from p2f.common import ROOT,config,dump,read
from p2.assets import Target,p1_root
from v21.backbone import FrozenBackbone
from p1.assets import Evaluator

cfg=config()
latest=read(ROOT/'results/latest.json')
source=Path(latest['directory'])/'NELLInductive_v1'
first=read(source/'query_ids.json')[0]
i,d=first['fact_index'],first['direction']
folder=ROOT/'results/batch_diagnosis'
folder.mkdir(parents=True,exist_ok=True)
view=Target('NELLInductive_v1',p1_root(),folder)
batch=view.asset.meta['batch']
begin=i//batch*batch
context=view.asset.queries[begin:begin+batch,d].tolist()
needed=set(q[1] for q in context)
net=FrozenBackbone(view.asset,needed,folder,cfg)
offline=Evaluator(view.asset)
h,r=context[i-begin]
target,excluded,expected=offline.query(i,d,h,r,view.raw[i][d])
full=net.score(context,net.full_ids)[i-begin]
single=net.score([[h,r]],net.full_ids)[0]
rank=lambda scores:offline.rank(scores,target,excluded)
order=lambda scores:np.lexsort((np.arange(len(scores)),-scores))[:30].tolist()
report=dict(query_id=first['query_id'],historical_batch=batch,expected_rank=expected,
    batch_rank=rank(full),singleton_rank=rank(single),max_abs_error=float(np.max(np.abs(full-single))),
    changed_logits=int(np.count_nonzero(full!=single)),batch_top30=order(full),singleton_top30=order(single),
    batch_target_score=float(full[target]),singleton_target_score=float(single[target]),
    batch_top30_scores=full[order(full)].tolist(),singleton_top30_scores=single[order(single)].tolist(),
    same_batch_repeat_exact=bool(np.array_equal(full,net.score(context,net.full_ids)[i-begin])))
dump(folder/'diagnosis.json',report)
net.close()
print(report,flush=True)
