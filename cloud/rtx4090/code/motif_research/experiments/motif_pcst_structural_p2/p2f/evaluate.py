from collections import deque, defaultdict
from copy import copy
from time import perf_counter

import numpy as np
import torch
from scipy.stats import rankdata, spearmanr

from p2f.common import verify, dump, read, identity, matched, resources
from p2f.grounding import enumerate_paths
from v21.evaluate import baseline


def hop_buckets(graph,index,facts,head):
    adj = defaultdict(set)
    for i in index.closure(facts):
        u,v = map(int,graph.edge_index[:,i])
        adj[u].add(v)
    distance, queue = {head:0}, deque([head])
    while queue:
        u = queue.popleft()
        for v in adj[u]:
            if v not in distance:
                distance[v] = distance[u]+1
                queue.append(v)
    return {f:min(3,1+min(distance.get(index.facts[f][0],3),distance.get(index.facts[f][2],3))) for f in facts}


def score_metrics(scores,target,excluded,offline,full_scores):
    rank = offline.rank(scores,target,excluded)
    # Both metrics use the same filtered entity space, keeping the answer.
    valid = np.ones(len(scores),bool)
    valid[list(excluded-{target})] = False
    entities = np.flatnonzero(valid)
    full_order = entities[np.lexsort((entities,-full_scores[entities]))][:10]
    order = entities[np.lexsort((entities,-scores[entities]))][:10]
    # Spearman on a common support (union of both Top-10 sets), pessimistic ties.
    support = np.array(sorted(set(full_order)|set(order)),np.int64)
    a,b = full_scores[support],scores[support]
    if len(set(a))<2 or len(set(b))<2:
        rho = 1. if np.array_equal(rankdata(a),rankdata(b)) else 0.
    else:
        rho = float(spearmanr(a,b).statistic)
    return dict(rank=rank,rr=1/rank,top10=order.tolist(),
                overlap10=len(set(order)&set(full_order))/max(1,len(full_order)),spearman10=rho)


def sensitivity(backbone,queries,ids,mode):
    """Explicitly segregated OOD forwards, restoring every production buffer."""
    from calibration import factors
    from common import make_data
    from topology import extract
    from gated_model import forward as native_relation
    net = backbone.net
    entity = net.entity_model
    original_data, original_check = backbone.data, backbone.check
    original_rel = net.relation_model.forward
    buffers = [(l.s7_a,l.s7_b) for l in entity.layers]
    old_z = entity.s7_z
    try:
        backbone.check = lambda: None
        if mode=='recomputed_subgraph_degree':
            edge = original_data.edge_index[:,torch.as_tensor(ids,device='cuda')]
            a,b,z,_ = factors(edge,backbone.graph.n,backbone.asset.meta['config'])
            for layer in entity.layers:
                layer.s7_a,layer.s7_b = a,b
            entity.s7_z = z
        elif mode=='reencoded_hypergraph':
            graph = backbone.graph
            sig = extract(graph.edge_index[:,ids],graph.edge_type[ids],graph.n,graph.R,block=4)
            arrays = dict(backbone.asset.arr,hyper_edge=sig['edge_index'],hyper_type=sig['edge_type'],
                          z=sig['z'],raw=sig['raw'],alltrue=np.empty((0,3),np.int64))
            data,_ = make_data(arrays,q=np.empty((0,3),np.int64))
            backbone.data = copy(original_data)
            backbone.data.relation_hypergraph = data.relation_hypergraph
            net.relation_model.forward = lambda hyper,query:native_relation(net.relation_model,hyper,query)
        else:
            raise ValueError(mode)
        return backbone.score(queries,ids)
    finally:
        backbone.data,backbone.check = original_data,original_check
        net.relation_model.forward = original_rel
        for layer,(a,b) in zip(entity.layers,buffers):
            layer.s7_a,layer.s7_b = a,b
        entity.s7_z = old_z
        backbone.check()


def evaluate_one(view,index,backbone,offline,full_scores,full,query,methods,diagnostics,folder,cfg,ordinal,stress=False):
    i,d = query
    h,r = map(int,view.asset.queries[i,d])
    target,excluded,_ = offline.query(i,d,h,r,view.raw[i][d])
    batch_size = view.asset.meta['batch']
    first = i//batch_size*batch_size
    context = view.asset.queries[first:first+batch_size,d].tolist()
    offset = i-first
    batch_check = None
    if ordinal < cfg['smoke_queries']:
        restored = backbone.score(context,backbone.full_ids)[offset]
        repeated = backbone.score(context,backbone.full_ids)[offset]
        verify(np.array_equal(restored,repeated),'nondeterministic historical-batch forward')
        verify(np.array_equal(restored,full_scores),'counterfactual batch context changed full-graph logits')
        batch_check = dict(logits_exact=True,repeat_exact=True,batch_size=len(context),offset=offset)
    local = diagnostics['local_facts']
    buckets = hop_buckets(view.graph,index,local,h)
    main = methods['Direct-Path@32']['facts']
    qid = f'{view.key}:{i}:{d}'
    seed = int(identity([cfg['seed'],qid,'matched'])[:16],16)
    random_started = perf_counter()
    drawn,detail = matched(main,local,buckets,seed)
    random_ms = 1000*(perf_counter()-random_started)
    methods['Local-Rand@32'] = dict(name='Local-Rand',budget=32,facts=drawn,detail=detail,retrieval_ms=random_ms)
    cache = {}
    def compute(facts,mode):
        facts = tuple(sorted(facts))
        key = (mode,facts)
        if key not in cache:
            ids = index.closure(facts) if mode=='keep' else index.complement(facts)
            index.assert_paired(ids)
            # Retain original batch composition, order and row position. Native
            # float32 grouping can change near-tied scores with singleton calls.
            # Each query still has its own evidence mask; other batch rows are discarded.
            logits = backbone.score(context,ids)[offset]
            cache[key] = score_metrics(logits,target,excluded,offline,full_scores)
        return cache[key]
    # Ground truth is opened only after every retrieval result is fully materialized.
    gold = enumerate_paths(view.graph,h,[target],diagnostics['local_ids'],lambda e:0.,limit=None).get(target,[])
    gold_facts = {frozenset(index.canonical(p)) for p in gold}
    results = {}
    for label,method in methods.items():
        facts = tuple(method['facts'])
        sufficient = compute(facts,'keep')
        complement = compute(facts,'remove')
        control_seed = int(identity([cfg['seed'],qid,label])[:16],16)
        random_facts,random_detail = matched(facts,local,buckets,control_seed)
        random_complement = compute(random_facts,'remove')
        random_sufficient = compute(random_facts,'keep')
        randoms = [dict(seed=control_seed,facts=random_facts,match=random_detail,keep=random_sufficient,remove=random_complement)]
        if ordinal < cfg['random_variance_queries_per_graph']:
            for extra in cfg['random_seeds'][1:]:
                rr,dd = matched(facts,local,buckets,int(identity([extra,qid,label])[:16],16))
                randoms.append(dict(seed=extra,facts=rr,match=dd,keep=compute(rr,'keep'),remove=compute(rr,'remove')))
        sf = set(facts)
        retained = sum(p<=sf for p in gold_facts)
        results[label] = dict(**method,sufficiency=sufficient,complement=complement,random=randoms,
            delta_suff=full['rr']-sufficient['rr'],delta_comp=full['rr']-complement['rr'],
            net_comp=random_complement['rr']-complement['rr'],
            gold_path_recall=retained/len(gold_facts) if gold_facts else None,
            gold_path_any=bool(retained) if gold_facts else None,
            gold_path_count=len(gold_facts),compression=len(facts)/max(1,len(local)),
            message_records=len(index.closure(facts)),actual_facts=len(facts))
    pressure = {}
    if stress:
        for name in ('R3-Old-PCST@32','Grounded-PCST@32','Direct-Path@32'):
            ids = index.closure(methods[name]['facts'])
            pressure[name] = {}
            for mode in ('recomputed_subgraph_degree','reencoded_hypergraph'):
                values = sensitivity(backbone,context,ids,mode)[offset]
                pressure[name][mode] = score_metrics(values,target,excluded,offline,full_scores)
    return dict(query_id=qid,fact_index=i,direction=d,full=full,methods=results,diagnostics=diagnostics,
                pressure=pressure,resources=resources(cfg),new_unique_forwards=len(cache),
                full_entity_count=view.graph.n,degree_mode='fixed_full_degree',batch_check=batch_check,
                entity_batch_context='historical_batch')
