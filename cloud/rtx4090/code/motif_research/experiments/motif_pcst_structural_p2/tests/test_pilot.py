import unittest
from types import SimpleNamespace
import numpy as np
from p2f.common import ROOT,config,read,sha
from p2f.run import sample
from p2f.reuse import ResultCache
from p2f.forecast import pilot_forecast


class PilotTests(unittest.TestCase):
    def test_balanced_fixed_prefix_keeps_both_directions(self):
        cfg=dict(config(),study=read(ROOT/'configs/pilot.json'))
        view=SimpleNamespace(indices=list(range(120)))
        pilot=sample(view,cfg,False,True)
        full=sample(view,cfg,False,False)
        self.assertEqual(len(pilot),50)
        self.assertEqual(pilot,full[:50])
        self.assertEqual({d for i,d in pilot},{0,1})
        self.assertEqual(len({i for i,d in pilot}),25)

    def test_cache_reuse_keeps_source_bytes_and_rejects_other_logits(self):
        cfg=dict(config(),study=read(ROOT/'configs/pilot.json'))
        base=ROOT/'results'/cfg['study']['reuse_run_ids'][0]/'full'
        folder=base/'FBIngram_25'
        first=read(folder/'query_ids.json')[0]
        q=(first['fact_index'],first['direction'])
        source=folder/'queries'/f'{q[0]}-{q[1]}.json'
        before=sha(source)
        original=read(source)
        with np.load(folder/'full_scores.npz') as z:
            matrix={(int(i),int(d)):row.copy() for (i,d),row in zip(z['indices'],z['scores']) if (int(i),int(d))==q}
        summary={q:original['full']}
        deps=read(base/'provenance.json')['dependencies']
        cache=ResultCache(cfg,'FBIngram_25',[q],matrix,summary,deps)
        copied=cache.get(q,0,'test-pilot',cfg,True)
        self.assertIsNotNone(copied)
        self.assertEqual(copied['run_id'],'test-pilot')
        self.assertEqual(copied['reused_from']['sha256'],before)
        self.assertEqual(sha(source),before)
        cache.matrix={q:matrix[q]+1.}
        self.assertIsNone(cache.get(q,0,'test-pilot',cfg,True))

    def test_pilot_uncertainty_does_not_claim_equivalence(self):
        cfg=dict(config(),study=read(ROOT/'configs/pilot.json'))
        labels=['Direct-Path@32','Grounded-PCST@32','R3-Old-PCST@32']
        point={g:{m:dict(mrr=.1,net_comp=0.) for m in labels} for g in cfg['datasets']}
        reps={(g,m):dict(mrr=np.full(2000,.1),net_comp=np.zeros(2000)) for g in point for m in labels}
        records={g:[{} for _ in range(50)] for g in point}
        out=ROOT/'results/runtime/pilot_forecast_unit'
        decision=pilot_forecast(out,point,reps,records,cfg,True)
        self.assertEqual(decision['status'],'pilot_complete')
        self.assertFalse(decision['auto_full'])
        self.assertIn('暂不能可靠预测',decision['decision'])
        self.assertEqual(decision['measured_queries'],200)


if __name__=='__main__': unittest.main()
