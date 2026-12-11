"""Grounded-PCST v2 on the historical local graph, with no other retrieval arms."""
from collections import defaultdict
from time import perf_counter

import numpy as np
from scipy.stats import rankdata

from p2f.common import verify
from p2f.grounding import MotifLookup, PathItem, components, enumerate_paths, focus_pool
from p2f.retrieval import grounded_pcst
from query_community_v1.src.edge_weighter import CommunityEdgeWeighter
from query_community_v1.src.local_ppr import local_ppr


class GroundedV2:
    def __init__(self, view, index, backbone, cfg):
        self.graph, self.index, self.cfg = view.graph, index, cfg
        self.lookup = MotifLookup(view.asset, backbone)
        self.weights = CommunityEdgeWeighter(self.graph).compute()
        self.degree_quantile = rankdata(self.graph.out_degree, method='average') / self.graph.n
        self.log_degree = np.log1p(self.graph.out_degree)

    def edge_record(self, edge):
        u, v = map(int, self.graph.edge_index[:, edge])
        r = int(self.graph.edge_type[edge])
        return [u, r, v, r >= self.graph.R // 2]

    def priority(self, head, c12):
        # Recreate only the v1 path ordering, within the cached edge universe.
        forward = local_ppr(self.weights.transition, head)
        reverse = defaultdict(float)
        for candidate in c12:
            for node, mass in local_ppr(self.weights.reverse_transition, candidate).items():
                reverse[node] = max(mass, reverse[node])

        def score(edge):
            u, v = self.graph.edge_index[:, edge]
            return forward.get(u, 0.) * self.weights.edge_probability[edge] + .35 * max(reverse[u], reverse[v])

        return score

    def retrieve(self, head, relation, logits, cached):
        start = perf_counter()
        index, graph, cfg = self.index, self.graph, self.cfg
        ids = cached['local_ids']
        local_facts = index.canonical(ids)
        verify(list(local_facts) == cached['local_facts'], 'historical Gq fact identity')
        known = {int(graph.edge_index[1, e]) for e in graph.edges_at(head) if graph.edge_type[e] == relation}
        order = [int(c) for c in np.lexsort((np.arange(len(logits)), -logits)) if int(c) not in known][:30]
        verify(order == cached['top30_observed_filtered'], 'historical observed-only candidate order changed')
        priority = self.priority(head, cached['c12'])
        paths = enumerate_paths(graph, head, order, ids, priority, cfg['max_paths_per_candidate'])
        relations = {p: graph.edge_type[list(p)] for pp in paths.values() for p in pp}
        parts = {p: components(rr, relation) for p, rr in relations.items()}
        self.lookup.prepare(relation, {key for pp in parts.values() for part in pp for key in part})

        def pure_b2(path):
            # Use only the frozen gate channel. The exclusion channel does not enter the score.
            cache = self.lookup.cache[relation]
            values = [np.mean([cache[key][0] for key in part]) for part in components(graph.edge_type[list(path)], relation)]
            return float(cfg['gamma_hop'] ** (len(path)-1) * np.mean(values))

        grounded = {p: pure_b2(p) for p in relations}
        focus = focus_pool(order, logits, paths, grounded, cfg)
        verify(len(focus) <= cfg['focus_max'] and focus[:cfg['focus_core']] == order[:cfg['focus_core']], 'invalid v2 focus pool')
        weights = {}
        if focus:
            exp = np.exp((logits[focus] - logits[focus[0]]) / cfg['margin_temperature'])
            weights = {c: float(w) for c, w in zip(focus, exp / exp.sum())}
        items = [PathItem(c, p, frozenset(index.canonical(p)), weights[c] * grounded[p], grounded[p])
                 for c in focus for p in paths.get(c, [])]
        protected = {head, *focus}
        hub = {f: 0. if index.facts[f][0] in protected else float(self.log_degree[index.facts[f][0]])
               for f in local_facts}
        verify(all(hub[f] == 0. for f in local_facts if index.facts[f][0] in protected), 'candidate or query head sender penalty')
        selected, detail = grounded_pcst(index, local_facts, head, focus, weights, items, hub, cfg['budget'], cfg)
        elapsed_ms = 1000 * (perf_counter() - start)
        verify(len(selected) <= cfg['budget'] and set(selected) <= set(local_facts), 'v2 evidence outside Gq or over budget')
        # Export each purchased fact in its original direction. Reverse traversal
        # records are included only in paths and in paired model propagation.
        facts = [[*index.facts[f], False] for f in selected]
        hypotheses = {(head, relation, c) for c in focus}
        kept = index.closure(selected)
        verify(not hypotheses.intersection(tuple(self.edge_record(e)[:3]) for e in kept), 'hypothesis entered evidence or propagation')
        verify(not hypotheses.intersection(tuple(f[:3]) for f in facts), 'hypothesis entered KRLM export')
        kept_local = sorted(set(kept).intersection(ids))
        final_paths = enumerate_paths(graph, head, focus, kept_local, priority, limit=None)
        extra_keys = {key for pp in final_paths.values() for p in pp
                      for part in components(graph.edge_type[list(p)], relation) for key in part}
        self.lookup.prepare(relation, extra_keys)
        exported = {}
        for c in focus:
            exported[c] = []
            for p in final_paths.get(c, []):
                intermediates = [int(graph.edge_index[1, e]) for e in p[:-1]]
                exported[c].append(dict(hops=len(p), directed_edge_ids=list(p),
                    facts=[self.edge_record(e) for e in p], canonical_fact_ids=list(index.canonical(p)),
                    b2_grounding=pure_b2(p), intermediate_nodes=intermediates,
                    deg_quantile=[float(self.degree_quantile[u]) for u in intermediates]))
        margin = float(logits[order[0]] - logits[order[1]]) if len(order) >= 2 else None
        return dict(head_id=head, rel_id=relation, margin_12=margin, focus_candidates=focus,
                    focus_weights=weights, facts=facts, paths=exported, selected_fact_ids=list(selected),
                    top30_observed_filtered=order, retrieval_ms=elapsed_ms, solver=detail,
                    candidate_receiver_hub_cost=0.0, hypothesis_insertions=0)
