"""Role-exact MOTIF lookup. Hypotheses are tuples here, never graph records."""
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import torch
from scipy.special import expit

from p2f.common import verify

TYPES = ('HH', 'TT', 'HT', 'TFH', 'TFT', 'HFT', 'HFH')


def components(relations, query):
    """Native slots: outer-left, forward-central, outer-right.

    For two hops, central=hypothesis h->c, left=r1 at its head,
    right=r2 at its tail: exactly HFT(r1,q,r2). The observed
    adjacent pair HT(r2,r1) and query endpoint pairs are binary.
    Three hops use TFH internal and HFH/TFT endpoint overlaps.
    """
    rr = tuple(map(int, relations))
    q = int(query)
    if len(rr) == 1:
        a, = rr
        return [[(0, q, a, -1), (1, q, a, -1)]]
    if len(rr) == 2:
        a, b = rr
        return [[(5, a, q, b), (0, q, a, -1), (1, q, b, -1), (2, b, a, -1)]]
    if len(rr) == 3:
        a, b, c = rr
        return [[(3, a, b, c)], [(6, q, a, b), (0, q, a, -1)],
                [(4, b, c, q), (1, q, c, -1)]]
    raise ValueError('only 1/2/3-hop paths are allowed')


def encode_keys(he, ht, R):
    base = R+1
    return (((np.asarray(ht, np.int64)*base + he[0]+1)*base + he[1]+1)*base + he[2]+1)


class MotifLookup:
    def __init__(self, asset, backbone):
        self.asset, self.backbone = asset, backbone
        a = asset.arr
        self.keys = encode_keys(a['hyper_edge'], a['hyper_type'], asset.graph.R)
        self.order = np.argsort(self.keys)
        self.sorted_keys = self.keys[self.order]
        self.cache = {}
        self.missing = 0
        self.requested = 0

    def indices(self, keys):
        base = self.asset.graph.R+1
        nums = np.array([((k*base+a+1)*base+b+1)*base+c+1 for k,a,b,c in keys], np.int64)
        at = np.searchsorted(self.sorted_keys, nums)
        ok = at < len(self.sorted_keys)
        ok[ok] &= self.sorted_keys[at[ok]] == nums[ok]
        out = np.full(len(keys), -1, np.int64)
        out[ok] = self.order[at[ok]]
        return out

    def prepare(self, query, keys):
        """Extract actual six-layer B2 gates only on the full observation graph.

        Replays the same historical companion relations as the frozen encoder.
        Hooks gather only requested hyperedges, avoiding Q x E gate storage.
        """
        from gated_model import forward as native_forward
        from v21.backbone import historical_relation_groups
        q = int(query)
        wanted = sorted(set(keys)-self.cache.get(q, {}).keys())
        if not wanted:
            return
        ids = self.indices(wanted)
        valid = ids >= 0
        self.missing += int((~valid).sum())
        self.requested += len(ids)
        values = np.zeros(len(ids), np.float64)
        if valid.any():
            group = next(g for g in historical_relation_groups(self.asset.queries, self.asset.meta['batch'], [q]) if q in g)
            row = group.index(q)
            ix = torch.as_tensor(ids[valid], device='cuda')
            captured = []
            def hook(module, inputs, output):
                captured.append(output[row, ix].detach().cpu().numpy())
            handles = [layer.topology_gate.register_forward_hook(hook) for layer in self.backbone.net.relation_model.layers]
            try:
                with torch.no_grad():
                    native_forward(self.backbone.net.relation_model, self.backbone.data.relation_hypergraph,
                                   torch.tensor(group, device='cuda'))
            finally:
                for handle in handles:
                    handle.remove()
            verify(len(captured) == 6, 'missing native B2 gate layers')
            gates = expit(np.log(np.stack(captured))).mean(0)
            excl = expit(self.asset.arr['z'][ids[valid], 3])
            values[valid] = gates
            extras = np.zeros(len(ids), np.float64)
            extras[valid] = excl
        else:
            extras = np.zeros(len(ids), np.float64)
        self.cache.setdefault(q, {}).update({key: (float(g), float(e), int(i)) for key,g,e,i in zip(wanted,values,extras,ids)})

    def score(self, path_relations, query, alpha, gamma):
        parts = components(path_relations, query)
        cache = self.cache[int(query)]
        # Unseen relation tuples have zero prior; no invented hyperedge enters f_R.
        per_component = [np.mean([alpha*cache[k][0]+(1-alpha)*cache[k][1] for k in part]) for part in parts]
        return float(gamma**(len(path_relations)-1) * np.mean(per_component))


def enumerate_paths(graph, head, candidates, ids, priority, limit=16):
    """Exact <=3-hop simple enumeration, bounded storage of the best 16 instances.

    The 800-edge Gq bounds traversal. No beam silently removes three-hop paths.
    Gold diagnostics use the same routine with limit=None.
    """
    adj = defaultdict(list)
    for i in sorted(set(map(int, ids))):
        adj[int(graph.edge_index[0,i])].append(i)
    goals = set(map(int, candidates))-{int(head)}
    paths = defaultdict(list)
    def metric(path):
        return (len(path), -sum(priority(i) for i in path), path)
    def visit(u, seen, path):
        if len(path) == 3:
            return
        for i in adj[u]:
            v = int(graph.edge_index[1,i])
            if v in seen:
                continue
            p = path+(i,)
            if v in goals:
                paths[v].append(p)
                if limit is not None and len(paths[v]) > 2*limit:
                    paths[v] = sorted(paths[v], key=metric)[:limit]
            visit(v, seen|{v}, p)
    visit(int(head), {int(head)}, ())
    return {c: sorted(pp,key=metric)[:limit] if limit else sorted(pp,key=metric) for c,pp in paths.items()}


@dataclass(frozen=True)
class PathItem:
    candidate: int
    directed: tuple
    facts: frozenset
    utility: float
    grounded: float


def focus_pool(ordered, logits, all_paths, ground, cfg):
    core = list(ordered[:cfg['focus_core']])
    if len(ordered) < 2:
        return core
    gap = float(logits[ordered[0]]-logits[ordered[1]])
    threshold = max(cfg['margin_floor'],cfg['margin_scale']*gap)
    for c in ordered[cfg['focus_core']:30]:
        near = logits[ordered[0]]-logits[c] <= threshold
        strong = any(len(p)<=2 and ground[p]>=cfg['strong_path_threshold'] for p in all_paths.get(c, []))
        if near or strong:
            core.append(c)
        if len(core) >= cfg['focus_max']:
            break
    return core


def path_items(graph, index, candidates, logits, paths, grounds, global_prior, cfg, mode='main'):
    candidates = list(candidates)
    weights = np.ones(len(candidates)) if mode=='no-margin' else np.exp(
        (logits[candidates]-max(logits[candidates]))/cfg['margin_temperature'])
    weights /= max(float(weights.sum()),1e-12)
    roster = defaultdict(set)
    for c in candidates:
        for p in paths.get(c, []):
            for e in p:
                roster[e].add(c)
    items = []
    for c,weight in zip(candidates, weights):
        for p in paths.get(c, []):
            if mode=='no-ground':
                grounding = float(np.mean(global_prior[graph.edge_type[list(p)]])) * cfg['gamma_hop']**(len(p)-1)
            else:
                grounding = grounds[p]
            contrast = 1. if mode=='no-contrast' else float(np.mean([len(roster[e])**(-cfg['contrast_eta']) for e in p]))
            utility = float(weight*grounding*contrast)
            verify(np.isfinite(utility) and utility>=0, 'invalid grounded utility')
            items.append(PathItem(int(c),tuple(p),frozenset(index.canonical(p)),utility,grounding))
    return items, {int(c):float(w) for c,w in zip(candidates,weights)}
