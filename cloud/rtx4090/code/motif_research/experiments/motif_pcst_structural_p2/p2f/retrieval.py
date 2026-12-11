from collections import defaultdict
from time import perf_counter
import math

import numpy as np
from p2f.common import verify, identity
from p2f.grounding import components, enumerate_paths, focus_pool, path_items
from p1.retrieval import Retriever
from p1.assets import load
from src.pcst_adapter import Fact, solve
from p2.audit import local
from query_community_v1.src.edge_weighter import CommunityEdgeWeighter


def load_legacy_gates(view):
    required=set(map(int,view.asset.queries[view.indices,:,1].ravel()))
    return {q:load(view.gate_dir/f'{q}.npz') for q in required}


def utility(selected, items, hub, lam):
    totals = defaultdict(float)
    for p in items:
        if p.facts <= selected:
            totals[p.candidate] += p.utility
    return sum(math.log1p(value) for value in totals.values()) - lam*sum(hub[e] for e in selected)


def direct_path(items, hub, budget, lam, fill=True):
    selected, iterations = set(), []
    pending = list(range(len(items)))
    while pending:
        # Automatic incidental coverage precedes division, every iteration.
        pending = [j for j in pending if not items[j].facts <= selected]
        before = utility(selected,items,hub,lam)
        choices = []
        for j in pending:
            added = items[j].facts-selected
            verify(len(added)>=1, 'zero-cost path reached marginal-gain division')
            if len(selected)+len(added) > budget:
                continue
            gain = utility(selected|added,items,hub,lam)-before
            choices.append((gain/len(added), gain, -j, j, added))
        if not choices:
            break
        ratio, gain, _, j, added = max(choices)
        if gain<=1e-14:
            break
        selected |= added
        iterations.append(dict(path=j,new_edges=len(added),gain=gain,ratio=ratio))
    # Complete only with positive path-grounded edges; never force unrelated waste.
    bonuses = defaultdict(float)
    for p in items:
        for f in p.facts:
            bonuses[f] += p.utility/len(p.facts)
    if fill:
        for f in sorted(bonuses,key=lambda f:(-bonuses[f]+lam*hub[f], f)):
            if len(selected)>=budget:
                break
            if f not in selected and bonuses[f] > lam*hub[f]:
                selected.add(f)
    verify(len(selected)<=budget, 'Direct-Path budget exceeded')
    return tuple(sorted(selected)), dict(iterations=iterations,complete_paths=sum(p.facts<=selected for p in items),
                                       objective=utility(selected,items,hub,lam),fill_policy='positive_grounded_only')


def grounded_pcst(index, local_facts, head, candidates, weights, items, hub, budget, cfg):
    bonuses = defaultdict(float)
    for p in items:
        for f in p.facts:
            bonuses[f] += p.utility/len(p.facts)
    # No source of edge prizes outside complete candidate paths.
    verify(all(f in {e for p in items for e in p.facts} for f,v in bonuses.items() if v>0), 'peripheral prize')
    facts = [Fact(f,index.facts[f][0],index.facts[f][1],index.facts[f][2]) for f in local_facts
             if index.facts[f][0] != index.facts[f][2]]
    nodes = sorted({head,*[v for fact in facts for v in (fact.src,fact.dst)]})
    prizes = [weights.get(v,0.) if v in candidates else 0. for v in nodes]
    costs = [cfg['pcst_edge_cost']+cfg['hub_lambda']*hub[f.id] for f in facts]
    _, selected = solve(nodes,facts,prizes,[bonuses[f.id] for f in facts],costs,root=head)
    # Root-connected truncation on original fact IDs; direction is preserved on output.
    active, remaining, output = {head}, {f.id for f in selected}, []
    while remaining and len(output)<budget:
        touching = [f for f in remaining if active.intersection((index.facts[f][0],index.facts[f][2]))]
        if not touching:
            break
        f = min(touching,key=lambda f:(-bonuses[f]+cfg['hub_lambda']*hub[f],f))
        remaining.remove(f)
        output.append(f)
        active.update((index.facts[f][0],index.facts[f][2]))
    return tuple(sorted(output)),dict(solver='pcst_fast',solver_facts=len(selected),
                                     peripheral_reward_nonzero=0,forced_backbone=0)


class Retrieval:
    def __init__(self,view,index,lookup,table,cfg):
        self.view,self.g,self.index,self.lookup,self.table,self.cfg = view,view.graph,index,lookup,table,cfg
        self.weights = CommunityEdgeWeighter(self.g).compute()
        # PCST is sensitive even to float64 tie perturbations. Preserve the
        # original six-layer array: mean -> tile -> mean is NOT bitwise exact.
        self.gates = load_legacy_gates(view)
        self.legacy = Retriever(self.g,self.gates,table,dict(max_hops=3,max_local_nodes=300,max_local_edges=800))

    def query(self,i,d,logits,budgets):
        start = perf_counter()
        job, raw = self.view.job(i,d)
        h,r,c12 = job['head'],job['relation'],job['candidates']
        nodes,ids,fwd,back,priority = local(self.g,self.weights,h,c12)
        local_facts = self.index.canonical(ids)
        verify(len(nodes)<=300 and len(ids)<=800,'local observation budget')
        # Exclude Gobs facts only. This function receives no labels/alltrue table.
        known = {int(self.g.edge_index[1,e]) for e in self.g.edges_at(h) if int(self.g.edge_type[e])==r}
        ordered = [int(c) for c in np.lexsort((np.arange(len(logits)),-logits)) if int(c) not in known][:30]
        paths = enumerate_paths(self.g,h,ordered,ids,priority,self.cfg['max_paths_per_candidate'])
        keys = {key for pp in paths.values() for p in pp for part in components(self.g.edge_type[list(p)],r) for key in part}
        self.lookup.prepare(r,keys)
        grounds = {p:self.lookup.score(self.g.edge_type[list(p)],r,self.cfg['alpha_grounding'],self.cfg['gamma_hop'])
                   for pp in paths.values() for p in pp}
        focus = focus_pool(ordered,logits,paths,grounds,self.cfg)
        items, competition = path_items(self.g,self.index,focus,logits,paths,grounds,self.view.gate(r),self.cfg)
        protected = {h,*focus}
        hub = {f:0. if self.index.facts[f][0] in protected else float(np.log1p(self.g.out_degree[self.index.facts[f][0]]))
               for f in local_facts}
        verify(all(hub[f]==0 for f in local_facts if self.index.facts[f][0] in protected),'candidate/source hub exemption')
        shared_ms = 1000*(perf_counter()-start)
        methods = {}
        def add(name,budget,fun):
            began = perf_counter()
            facts, detail = fun()
            facts = tuple(sorted(set(map(int,facts))))
            verify(set(facts)<=set(local_facts) and (name=='G_q' or len(facts)<=budget), 'retrieval escaped graph/budget')
            methods[f'{name}@{budget}'] = dict(name=name,budget=budget,facts=facts,detail=detail,
                retrieval_ms=shared_ms+1000*(perf_counter()-began),edge_hash=identity(facts))
        for budget in budgets:
            # Replay legacy P1 on the identical Gq. Canonical de-duplication makes
            # budget count observation facts, with inverse messages paired later.
            began = perf_counter()
            old = self.legacy.query(h,r,c12,budget,('R0','R1','R2','R3','R4'))
            legacy_ms = 1000*(perf_counter()-began)
            for tag,out in old.items():
                if budget != self.cfg['budget'] and tag != 'R3':
                    continue
                name = {'R0':'R0-PPR','R1':'R1-Vanilla-PCST','R2':'R2','R3':'R3-Old-PCST','R4':'R4'}[tag]
                facts = self.index.canonical(out['ids'])
                add(name,budget,lambda facts=facts,out=out:(facts,dict(legacy_ids=out['ids'],legacy_ms=legacy_ms)))
                methods[f'{name}@{budget}']['retrieval_ms'] = out['metrics']['retrieval_latency_ms']
            add('Grounded-PCST',budget,lambda:grounded_pcst(self.index,local_facts,h,focus,competition,items,hub,budget,self.cfg))
            add('Direct-Path',budget,lambda:direct_path(items,hub,budget,self.cfg['hub_lambda']))
        budget = self.cfg['budget']
        add('G_q',budget,lambda:(local_facts,{}))
        for mode,label in [('no-ground','w-o-Grounding'),('no-contrast','w-o-Contrastive'),('no-margin','w-o-Margin-Focus'),('b2-only','B2-only')]:
            cc = ordered[:12] if mode=='no-margin' else focus
            gg = grounds if mode!='b2-only' else {p:self.lookup.score(self.g.edge_type[list(p)],r,1.,self.cfg['gamma_hop']) for pp in paths.values() for p in pp}
            alt,_ = path_items(self.g,self.index,cc,logits,paths,gg,self.view.gate(r),self.cfg,mode)
            alt_protected = {h,*cc}
            alt_hub = {f:0. if self.index.facts[f][0] in alt_protected else float(np.log1p(self.g.out_degree[self.index.facts[f][0]])) for f in local_facts}
            add('Direct-Path-'+label,budget,lambda alt=alt,hh=alt_hub:direct_path(alt,hh,budget,self.cfg['hub_lambda']))
        main = methods[f'Direct-Path@{budget}']['facts']
        # Local-Rand is constructed in evaluator with the same hop profile as Direct-Path.
        diagnostics = dict(head=h,relation=r,c12=c12,top30_observed_filtered=ordered,known_observed_count=len(known),
            focus=focus,competition=competition,local_ids=ids,local_facts=local_facts,
            local_nodes=len(nodes),local_directed_edges=len(ids),path_counts={c:len(pp) for c,pp in paths.items()},
            paths=[dict(candidate=p.candidate,directed=p.directed,facts=sorted(p.facts),utility=p.utility,grounded=p.grounded) for p in items],
            hypothesis_insertions=0,candidate_receiver_penalty=0,grounding_missing=self.lookup.missing,
            grounding_requested=self.lookup.requested,shared_retrieval_ms=shared_ms)
        return methods,diagnostics,job
