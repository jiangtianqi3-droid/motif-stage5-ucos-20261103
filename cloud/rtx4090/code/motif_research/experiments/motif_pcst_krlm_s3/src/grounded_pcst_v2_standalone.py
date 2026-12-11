"""Grounded-PCST-v2 standalone, decoupled from the Windows P1/P2/view assets.

Consumes the locally rebuilt graph + MOTIF B2(+D*) + hypergraph + pure-torch B2
gates (via src/triton_compat.py) and reproduces the frozen v2 retrieval exactly:
  alpha_grounding=1.0, gamma_hop=0.85, contrast_eta=0.0, focus_max=16,
  margin_temperature=1.0, margin_floor=2.0, margin_scale=2.5, focus_core=12,
  hub_lambda=0.01, pcst_edge_cost=0.02, budget=32.

No official source is edited; all historical p1/p2/v21 helpers are imported
read-only and fed with local data.
"""
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata

WS = Path(__file__).resolve().parents[5]
os.environ.setdefault('MOTIF_LEGACY_REPO', str(WS))
E = WS / 'code/motif_research/experiments'
for p in map(str, [E / 'motif_pcst_api_poc_v1', E / 'motif_pcst_structural_p1',
                   E / 'motif_pcst_diagnostic_p2', E / 'motif_pcst_structural_p2',
                   E / 'p2a_evidence_audit_v21', E, WS / 'code/stage7_runtime',
                   WS / 'code/motif_upstream', WS / 'code/motif_research',
                   E / 'motif_pcst_krlm_s3/src']):
    if p not in sys.path:
        sys.path.insert(0, p)

from query_community_v1.src.graph_adapter import ObservedGraph  # noqa: E402
from query_community_v1.src.edge_weighter import CommunityEdgeWeighter  # noqa: E402
from query_community_v1.src.local_ppr import local_ppr  # noqa: E402
from src.local_retrieval import coarse  # noqa: E402
from v21.graph import FactIndex  # noqa: E402
from p2f.grounding import MotifLookup, PathItem, components, enumerate_paths, focus_pool  # noqa: E402
from p2f.retrieval import grounded_pcst  # noqa: E402

CFG = dict(
    seed=20261123, budget=32, alpha_grounding=1.0, gamma_hop=0.85, contrast_eta=0.0,
    focus_core=12, focus_max=16, margin_temperature=1.0, margin_floor=2.0, margin_scale=2.5,
    strong_path_threshold=0.5, max_paths_per_candidate=16, hub_lambda=0.01,
    pcst_edge_cost=0.02, degree_mode='fixed_full_degree',
)


class GroundedPCSTStandalone:
    def __init__(self, graph, index, weights, lookup):
        self.graph = graph
        self.index = index
        self.weights = weights
        self.lookup = lookup
        self.cfg = CFG
        self.degree_quantile = rankdata(self.graph.out_degree, method='average') / self.graph.n
        self.log_degree = np.log1p(self.graph.out_degree)

    def priority_fn(self, head, c12):
        forward = local_ppr(self.weights.transition, head)
        reverse = defaultdict(float)
        for candidate in c12:
            for node, mass in local_ppr(self.weights.reverse_transition, candidate).items():
                reverse[node] = max(mass, reverse[node])

        def score(edge):
            u, v = self.graph.edge_index[:, edge]
            return forward.get(u, 0.) * self.weights.edge_probability[edge] + .35 * max(reverse[u], reverse[v])
        return score

    def pure_b2(self, path, relation):
        cache = self.lookup.cache[relation]
        values = [np.mean([cache[key][0] for key in part])
                  for part in components(self.graph.edge_type[list(path)], relation)]
        return float(self.cfg['gamma_hop'] ** (len(path) - 1) * np.mean(values))

    def retrieve(self, head, relation, logits, ordered_override=None, banned_facts=None):
        cfg = self.cfg
        index, graph = self.index, self.graph
        if ordered_override is not None:
            order = list(ordered_override)
        else:
            known = {int(graph.edge_index[1, e]) for e in graph.edges_at(head) if graph.edge_type[e] == relation}
            order = [int(c) for c in np.lexsort((np.arange(len(logits)), -logits)) if int(c) not in known][:30]
        c12 = order[:cfg['focus_core']]

        nodes, ids, fwd, back, _ = coarse(graph, self.weights, head, c12)
        ids = list({}.fromkeys(ids))
        seen = {}
        for i in ids:
            u, v = map(int, graph.edge_index[:, i])
            seen.setdefault((u, int(graph.edge_type[i]), v), i)
        ids = list(seen.values())
        if banned_facts:
            banned = set(banned_facts)
            ids = [i for i in ids if int(index.directed_to_id[i]) not in banned]
        local_facts = index.canonical(ids)

        priority = self.priority_fn(head, c12)
        paths = enumerate_paths(graph, head, order, ids, priority, cfg['max_paths_per_candidate'])
        relations = {p: graph.edge_type[list(p)] for pp in paths.values() for p in pp}
        self.lookup.prepare(relation, {key for pp in relations.values()
                                       for part in components(pp, relation) for key in part})
        grounded = {p: self.pure_b2(p, relation) for p in relations}
        focus = focus_pool(order, logits, paths, grounded, cfg)

        weights = {}
        if focus:
            exp = np.exp((logits[focus] - logits[focus[0]]) / cfg['margin_temperature'])
            weights = {c: float(w) for c, w in zip(focus, exp / exp.sum())}
        items = [PathItem(c, p, frozenset(index.canonical(p)), weights[c] * grounded[p], grounded[p])
                 for c in focus for p in paths.get(c, [])]
        protected = {head, *focus}
        hub = {f: 0. if index.facts[f][0] in protected else float(self.log_degree[index.facts[f][0]])
               for f in local_facts}
        selected, detail = grounded_pcst(index, local_facts, head, focus, weights, items, hub,
                                         cfg['budget'], cfg)
        return dict(selected_fact_ids=list(selected), focus_candidates=focus, detail=detail,
                    local_facts=list(local_facts), order=order, items=items, hub=hub,
                    paths=paths, grounded=grounded)
