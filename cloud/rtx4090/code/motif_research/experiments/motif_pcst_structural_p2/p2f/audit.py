"""Historical P1 replay and T0--T4 classification with fixed tau=1."""
from collections import Counter
from statistics import mean
from p2f.common import dump,read,identity,write_csv,emit


def run_audit(view,selection,index,table,folder,cfg):
    import v21.audit as audit
    # Original V2.1 categorized score changes without rank changes as T4.
    # Required five-state definition depends on ranking at its final boundary.
    def category(edges,paths,features,scores,order):
        if not edges: return 'T0'
        if not paths: return 'T1'
        if not features: return 'T2'
        return 'T4' if order else 'T3'
    original = audit.category
    audit.category = category
    try:
        _,trace,metrics = audit.collect(view,selection,index,
            dict(audit=dict(aggregation_temperature=cfg['aggregation_tau']),retrieval_groups=['R0','R1','R2','R3','R4']),folder,table)
    finally:
        audit.category = original
    # Historical payload hashes include the method label. They cannot establish
    # equality of the actual scoring graphs. Export independent, order-invariant
    # graph hashes and classify propagation from directed fact sets instead.
    from p2.features import all_paths
    from v21.audit import path_identity
    signatures = read(folder/'propagation/scoring_inputs.json')
    lookup = {}
    graph = view.graph
    for rec in signatures:
        edges = rec['scoring_input']['selected_ids']
        triples = tuple(sorted({(int(graph.edge_index[0,e]),int(graph.edge_type[e]),int(graph.edge_index[1,e])) for e in edges}))
        _,i,d = rec['query_id'].split(':')
        h = int(view.asset.queries[int(i),int(d),0])
        job,_ = view.job(int(i),int(d))
        pp = all_paths(graph,h,job['candidates'],edges)
        path_set = sorted({path_identity(index,graph,p) for paths in pp.values() for p in paths})
        rec['legacy_payload_hash'] = rec['input_hash']
        rec['edge_set_hash'] = identity(triples)
        rec['full_candidate_path_hash'] = identity(path_set)
        rec['input_hash'] = identity(dict(head=h,relation=job['relation'],candidates=job['candidates'],edges=triples))
        rec['unique_directed_facts'] = len(triples)
        lookup[rec['query_id'],rec['method']] = rec
        if rec['method'] in ('R2','R3','R4'):
            emit('scoring_graph_hash',query_id=rec['query_id'],method=rec['method'],
                 edge_set_hash=rec['edge_set_hash'],edges=len(triples),scoring_hash=rec['input_hash'])
    for row in trace:
        a = lookup[row['query_id'],row['method_a']]
        b = lookup[row['query_id'],row['method_b']]
        row['edge_hash_before'],row['edge_hash_after'] = a['edge_set_hash'],b['edge_set_hash']
        row['input_hash_before'],row['input_hash_after'] = a['input_hash'],b['input_hash']
        row['directed_edges_changed'] = a['edge_set_hash'] != b['edge_set_hash']
        row['canonical_facts_changed'] = bool(row['added_facts'] or row['removed_facts'])
        row['full_paths_changed'] = a['full_candidate_path_hash'] != b['full_candidate_path_hash']
        row['category'] = category(row['directed_edges_changed'],row['full_paths_changed'],
                                   row['feature_delta']>1e-12,row['score_delta']>1e-12,row['order_changed'])
    summary = {}
    for a,b in (('R2','R3'),('R3','R4')):
        items = [r for r in trace if r['method_a']==a]
        rho = [r['path_participation'] for r in items if r['path_participation'] is not None]
        summary[f'{a}_{b}'] = dict(queries=len(items),types={f'T{k}':sum(r['category']==f'T{k}' for r in items) for k in range(5)},
            type_rates={f'T{k}':mean(r['category']==f'T{k}' for r in items) for k in range(5)},
            added_on_paths=sum(r['candidate_path_added_facts'] for r in items),added_total=sum(r['added_facts'] for r in items),
            mean_path_participation=mean(rho) if rho else None,
            mean_added_facts=mean(r['added_facts'] for r in items),
            no_added_facts=sum(r['added_facts']==0 for r in items),
            mean_feature_delta=mean(r['feature_delta'] for r in items),mean_score_delta=mean(r['score_delta'] for r in items))
    dump(folder/'propagation/scoring_inputs.json',signatures)
    write_csv(folder/'propagation/input_consistency.csv',signatures)
    write_csv(folder/'propagation/t0_t4_audit.csv',trace)
    dump(folder/'propagation/summary.json',summary)
    dump(folder/'audit_summary.json',dict(trace_rows=len(trace),aggregation=metrics,
         definition='T0 uses actual directed triple sets; T4 iff candidate ordering changes; tau=1.0',
         raw_inputs=str(folder/'propagation/scoring_inputs.json')))
    return trace,metrics
