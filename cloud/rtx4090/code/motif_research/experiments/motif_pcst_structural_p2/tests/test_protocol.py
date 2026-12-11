import unittest
import numpy as np
from p2f.common import matched
from p2f.grounding import components,PathItem,enumerate_paths
from p2f.retrieval import direct_path,utility
from v21.graph import FactIndex
from src.graph_loader import ObservedGraph


class ProtocolTests(unittest.TestCase):
    def test_historical_r4_float64_tie_regression(self):
        from p2.assets import Target,p1_root
        from p2f.common import ROOT,config,read
        from p1.assets import load
        from p1.retrieval import Retriever
        from p2f.retrieval import load_legacy_gates
        root=p1_root()
        view=Target('FBIngram_25',root,ROOT/'results/runtime/unit_replay')
        job,_=view.job(618,0)
        q=job['relation']
        gate=load_legacy_gates(view)[q]
        self.assertTrue(np.array_equal(gate['layers'],load(view.gate_dir/f'{q}.npz')['layers']))
        table=read(root/'source_calibration.json')['table']
        replay=Retriever(view.graph,{q:gate},table,config())
        selected=replay.query(job['head'],q,job['candidates'],32,('R4',))['R4']['ids']
        self.assertEqual(set(selected),set(job['arms']['R4']['ids']))

    def test_entrypoints_import(self):
        import p2f.run
        import p2f.report

    def test_native_roles_and_three_hops(self):
        self.assertEqual(components([1],7),[[(0,7,1,-1),(1,7,1,-1)]])
        self.assertEqual(components([1,2],7)[0][0],(5,1,7,2))
        parts = components([1,2,3],7)
        self.assertEqual([p[0][0] for p in parts],[3,6,4])

    def test_local_random_exact_strata_and_no_target_argument(self):
        s = (0,2,4)
        buckets = {i:i//2+1 for i in range(6)}
        draw,details = matched(s,range(6),buckets,42)
        self.assertEqual(len(draw),3)
        self.assertEqual(sorted(buckets[f] for f in draw),[1,2,3])
        self.assertEqual(details['relaxations'],[])
        self.assertEqual(matched([],[],{},1)[0],())

    def test_zero_cost_and_incidental_complete_paths(self):
        items = [PathItem(1,(0,),frozenset({0}),.4,.4),
                 PathItem(1,(0,),frozenset({0}),.2,.2),
                 PathItem(2,(0,1),frozenset({0,1}),.3,.3)]
        facts,details = direct_path(items,{0:0.,1:0.},2,0.)
        self.assertEqual(facts,(0,1))
        self.assertEqual(details['complete_paths'],3)
        self.assertAlmostEqual(utility(set(facts),items,{0:0.,1:0.},0.),np.log1p(.6)+np.log1p(.3))
        self.assertTrue(all(x['new_edges']>=1 for x in details['iterations']))
        self.assertEqual(direct_path(items,{0:0.,1:0.},0,0.)[0],())
        self.assertEqual(direct_path([],{0:0.},32,0.)[0],())

    def test_inverse_pair_closure_and_deletion(self):
        g = ObservedGraph(np.array([[0,1,1,2],[1,2,0,1]]),np.array([0,0,1,1]),3,2)
        index = FactIndex(g)
        chosen = index.canonical([0])
        self.assertEqual(len(chosen),1)
        self.assertEqual(len(index.closure(chosen)),2)
        index.assert_paired(index.closure(chosen))
        index.assert_paired(index.complement(chosen))
        self.assertEqual(len(index.canonical(index.complement(chosen))),1)

    def test_directed_simple_paths_no_synthetic_query_edge(self):
        # Full chain 0->1->2->3, reverse traversals exist, no 0->3 fact.
        g = ObservedGraph(np.array([[0,1,2,1,2,3],[1,2,3,0,1,2]]),np.array([0,0,0,1,1,1]),4,2)
        paths = enumerate_paths(g,0,[3],range(6),lambda i:0.)
        self.assertEqual(paths[3],[(0,1,2)])
        self.assertTrue(all(len(set(g.edge_index[:,list(p)].ravel()))==len(p)+1 for p in paths[3]))
        self.assertEqual(enumerate_paths(g,3,[0],[0,1,2],lambda i:0.),{})


if __name__=='__main__':
    unittest.main()
