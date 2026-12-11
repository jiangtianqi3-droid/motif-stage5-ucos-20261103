"""Isolated smoke and paired v2 evaluation; all comparator results are read-only."""
import argparse
from collections import defaultdict
import fcntl
import gc
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from p1.assets import Evaluator
from p2.assets import Target, p1_root, CHECKPOINT
from p2f.common import ROOT, dump, emit, identity, read, resources, sha, verify
from p2f.evaluate import score_metrics
from p2f.grounded_v2 import GroundedV2
from p2f.grounded_v2_report import write_report
from p2f.grounding import enumerate_paths
from src.io_utils import HISTORY, STAGE7
from src.recovery import verify_runtime
from v21.backbone import FrozenBackbone
from v21.graph import FactIndex

V1 = 'Grounded-PCST@32'
RANDOM = 'Local-Rand@32'


def load_config():
    cfg = read(ROOT/'configs/grounded_pcst_v2.json')
    expected = dict(seed=20261123, alpha_grounding=1.0, contrast_eta=0.0, focus_max=16, focus_core=12,
        gamma_hop=.85, margin_temperature=1., hub_lambda=.01, pcst_edge_cost=.02, budget=32,
        entity_batch_context='historical_batch', degree_mode='fixed_full_degree', bootstrap=2000,
        fill_policy='positive_grounded_edges_only_then_report_actual', max_gpu_gb=5.5, max_rss_gb=4.0,
        llm_api_requests=0, train_backbone=False, pilot_queries_per_graph=50)
    verify(all(cfg.get(k)==v for k,v in expected.items()) and cfg['train_backbone'] is False, 'v2 protocol configuration changed')
    verify(5 <= cfg['smoke_queries_per_graph'] <= 10 and cfg['smoke_queries_per_graph'] % 2 == 0, 'smoke requires paired directions')
    return cfg


def query_plan(source, cfg, graphs, mode):
    provenance = read(source/'provenance.json')
    if mode == 'pilot':
        verify(provenance['run_id'] == cfg['source_run_id'] and source.name == 'pilot', 'use the pinned v1 pilot run')
    cfg_v1 = provenance['config']
    verify(cfg_v1['seed'] == cfg['seed'] and cfg_v1['budget'] == 32 and cfg_v1['alpha_grounding'] == .5
           and cfg_v1['contrast_eta'] == 1. and cfg_v1['focus_max'] == 8, 'wrong v1 cache configuration')
    verify(all(cfg_v1[k] == cfg[k] for k in ('gamma_hop','max_paths_per_candidate','margin_temperature','margin_floor',
           'margin_scale','strong_path_threshold','hub_lambda','pcst_edge_cost','degree_mode','entity_batch_context')),
           'frozen retrieval/evaluation settings differ from v1')
    for key in ('p2f/grounding.py','p2f/retrieval.py','p2f/evaluate.py'):
        verify(sha(ROOT/key) == provenance['code'][key], f'v1 numerical dependency mismatch: {key}')
    verify(provenance['checkpoint_sha'] == CHECKPOINT and provenance['llm_api_requests'] == 0, 'wrong v1 checkpoint or API use')
    plan = {}
    for graph, population in graphs.items():
        folder = source/graph
        expected = cfg['pilot_queries_per_graph'] if mode == 'pilot' else population
        verify((folder/'completed.json').is_file(), f'{graph}: complete v1 {mode} cache required')
        manifest = read(folder/'query_ids.json')
        verify(len(manifest) == expected and read(folder/'completed.json')['queries'] == expected,
               f'{graph}: wrong v1 query count, expected {expected}')
        pairs = [(int(row['fact_index']),int(row['direction'])) for row in manifest]
        verify(len(set(pairs))==expected and all(pairs[j][0]==pairs[j+1][0] and (pairs[j][1],pairs[j+1][1])==(0,1)
               for j in range(0,expected,2)), f'{graph}: invalid fact-cluster manifest')
        plan[graph] = manifest
    return provenance, plan


def cache_for_graph(source, graph, manifest, view, index, provenance, cfg):
    folder = source/graph
    score_file = folder/'full_scores.npz'
    score_proof = read(folder/'full_scores_proof.json')
    base_proof = read(folder/'baseline_verification.json')
    freeze = read(folder/'freeze_proof.json')
    verified = {r['query_id']: r for r in base_proof['checks']}
    verify(base_proof['all_exact'] and base_proof['static']==score_proof['static'] and
           base_proof['full_scores_sha256']==score_proof['sha256']==sha(score_file), f'{graph}: score checksum mismatch')
    verify(freeze['full_statistics_fixed'] and freeze['entity_space']==view.graph.n and
           freeze['counterfactual_relation_encoder_calls']==0 and not freeze['batch_adjustments'] and
           freeze['parameter_sha_before']==freeze['parameter_sha_after']==view.asset.meta['parameter_sha256_before'], f'{graph}: baseline freeze proof changed')
    for name, key in [('full_relation_embeddings.npz','relation_embeddings_sha256'),('full_dstar.npz','dstar_cache_sha256'),
                      ('relation_cache_schedule.json','relation_schedule_sha256')]:
        verify(sha(folder/name)==freeze[key], f'{graph}: frozen asset {name} checksum mismatch')
    verify(score_proof['historical_batch']==view.asset.meta['batch'], f'{graph}: historical batch mismatch')
    with np.load(score_file, allow_pickle=False) as cached:
        pairs, scores = cached['indices'], cached['scores']
        verify(pairs.shape==(len(manifest),2) and scores.shape==(len(manifest),view.graph.n)
               and scores.dtype==np.float32 and np.isfinite(scores).all(), f'{graph}: invalid cached logits')
        matrix = {tuple(map(int,pair)): row for pair,row in zip(pairs,scores)}
    manifest_pairs = [(m['fact_index'],m['direction']) for m in manifest]
    order = np.random.default_rng(cfg['seed']).permutation(sorted(view.indices))[:len(manifest)//2]
    verify(manifest_pairs==[(int(i),d) for i in order for d in (0,1)], f'{graph}: frozen seed/query order mismatch')
    verify(set(matrix)==set(manifest_pairs), f'{graph}: score rows and query IDs differ')
    records = {}
    digests = {name:sha(folder/name) for name in ('query_ids.json','full_scores.npz','full_scores_proof.json',
               'baseline_verification.json','freeze_proof.json','completed.json','full_relation_embeddings.npz',
               'full_dstar.npz','relation_cache_schedule.json')}
    for row in manifest:
        i,d = row['fact_index'],row['direction']
        qid = f'{graph}:{i}:{d}'
        u,r = map(int,view.asset.queries[i,d])
        path = folder/'queries'/f'{i}-{d}.json'
        record = read(path)
        diag = record['diagnostics']
        verify(record['run_id']==provenance['run_id'] and row['query_id']==record['query_id']==qid and
               (record['fact_index'],record['direction'])==(i,d) and (row['head'],row['relation'])==(u,r)==(diag['head'],diag['relation']) and
               record['full_entity_count']==view.graph.n and record['degree_mode']=='fixed_full_degree' and
               record['entity_batch_context']=='historical_batch' and diag['hypothesis_insertions']==0 and
               diag['candidate_receiver_penalty']==0, f'{qid}: stale cache or protocol mismatch')
        ids = diag['local_ids']
        verify(diag['local_directed_edges']==len(ids)==len(set(ids))<=800 and diag['local_nodes']<=300 and
               all(0<=e<len(view.graph.edge_type) for e in ids), f'{qid}: invalid cached Gq')
        local = index.canonical(ids)
        verify(list(local)==diag['local_facts']==record['methods']['G_q@32']['facts'], f'{qid}: cached Gq facts mismatch')
        for label in (RANDOM,V1):
            method = record['methods'][label]
            verify(method['budget']==32 and set(method['facts'])<=set(local) and
                   len(set(method['facts']))==len(method['facts'])==method['actual_facts']<=32 and
                   method['complement']['rr']==1/method['complement']['rank'], f'{qid}: invalid cached {label}')
        verify(verified[qid]['proxy_exact'] and verified[qid]['filtered_rank']==record['full']['rank'], f'{qid}: cached baseline rank mismatch')
        digests[f'queries/{path.name}'] = sha(path)
        records[i,d] = record
    return matrix, records, digests, score_proof, freeze


def rank_diagnostic(graph, index, head, candidates, focus, ids, local_ids):
    active = {int(v) for f in ids for v in (index.facts[f][0],index.facts[f][2])}
    paths = enumerate_paths(graph, head, candidates, set(index.closure(ids)).intersection(local_ids), lambda _:0., limit=1)
    return dict(eligible=len(candidates), focus=sum(c in focus for c in candidates),
                selected=sum(c in active for c in candidates), selected_with_path=sum(c in paths for c in candidates))


def score_query(view, index, backbone, retriever, offline, cached, logits, assets):
    i,d = cached['fact_index'],cached['direction']
    diag = cached['diagnostics']
    head, relation = diag['head'],diag['relation']
    evidence = retriever.retrieve(head,relation,logits,diag)
    target, excluded, expected = offline.query(i,d,head,relation,view.raw[i][d])
    verify(offline.rank(logits,target,excluded)==expected==cached['full']['rank'], 'v2 cached full scores disagree with baseline rank')
    size = view.asset.meta['batch']
    first = i//size*size
    context = view.asset.queries[first:first+size,d].tolist()
    selected = evidence['selected_fact_ids']
    keep, remove = index.closure(selected), index.complement(selected)
    index.assert_paired(keep)
    index.assert_paired(remove)
    kept = score_metrics(backbone.score(context, keep, allow_split=False)[i-first],target,excluded,offline,logits)
    removed = score_metrics(backbone.score(context, remove, allow_split=False)[i-first],target,excluded,offline,logits)
    gold = enumerate_paths(view.graph,head,[target],diag['local_ids'],lambda _:0.,limit=None).get(target,[])
    gold_sets = {frozenset(index.canonical(p)) for p in gold}
    control = cached['methods'][RANDOM]
    v1 = cached['methods'][V1]
    v2 = dict(sufficiency=kept,complement=removed,delta_suff=cached['full']['rr']-kept['rr'],
        delta_comp=cached['full']['rr']-removed['rr'],net_comp=control['complement']['rr']-removed['rr'],
        gold_path_recall=sum(p.issubset(selected) for p in gold_sets)/len(gold_sets) if gold_sets else None,
        actual_facts=len(selected),budget=32,retrieval_ms=evidence['retrieval_ms'])
    comparator = {k:v1[k] for k in ('sufficiency','complement','delta_suff','delta_comp','net_comp',
                  'gold_path_recall','actual_facts','budget','retrieval_ms')}
    comparator['historical_net_comp'] = comparator['net_comp']
    comparator['net_comp'] = control['complement']['rr'] - v1['complement']['rr']
    ranks9_16 = evidence['top30_observed_filtered'][8:16]
    return dict(query_id=cached['query_id'],fact_index=i,direction=d,**evidence,full=cached['full'],
        metrics_v1=comparator,metrics_v2=v2,
        cached_local_rand=dict(facts=control['facts'],detail=control['detail'],remove=control['complement']),
        rank_9_16=dict(v1=rank_diagnostic(view.graph,index,head,ranks9_16,diag['focus'],v1['facts'],diag['local_ids']),
                      v2=rank_diagnostic(view.graph,index,head,ranks9_16,evidence['focus_candidates'],selected,diag['local_ids'])),
        frozen_assets_sha256=assets, degree_mode='fixed_full_degree', entity_batch_context='historical_batch')


def run(args):
    cfg = load_config()
    verify(args.mode != 'full' or args.source_dir is not None, '--mode full requires --source-dir with a complete v1 full cache')
    source = (args.source_dir or ROOT/'results'/cfg['source_run_id']/'pilot').resolve()
    out = ROOT/'results'/f'grounded_pcst_v2_{args.mode}'
    graphs = read(ROOT/'configs/fixed.json')['datasets']
    provenance, plan = query_plan(source,cfg,graphs,args.mode)
    out.mkdir(parents=True,exist_ok=True)
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        execute(args,cfg,source,out,provenance,plan)


def execute(args,cfg,source,out,provenance,plan):
    start = perf_counter()
    runtime = verify_runtime()
    checkpoint = HISTORY/'topology-semantic-stage4-20261102/checkpoints/B2_s1024_step1000.pth'
    verify(sha(checkpoint)==CHECKPOINT and runtime==provenance['runtime'], 'frozen checkpoint/runtime provenance changed')
    code = {p.name:sha(p) for p in sorted(Path(__file__).parent.glob('grounded_v2*.py'))}
    source_hash = sha(source/'provenance.json')
    fingerprint = identity(dict(code=code,cfg=cfg,source=source_hash,mode=args.mode,
                               manifests={g:sha(source/g/'query_ids.json') for g in plan}))
    dest = out/'smoke' if args.smoke else out
    dest.mkdir(exist_ok=True)
    if not args.smoke:
        gate = read(out/'smoke'/'verified.json')
        verify(gate['fingerprint']==fingerprint and gate['counts']=={g:cfg['smoke_queries_per_graph'] for g in plan},
               'matching v2 smoke gate required before evaluation')
        smoke_sources = read(out/'smoke'/'source_cache_sha256.json')['graphs']
    data = {}
    before = {}
    hardware = dict(gpu=torch.cuda.get_device_name(),llm_api_requests=0,train_backbone=False)
    dump(dest/'provenance.json',dict(fingerprint=fingerprint,config=cfg,source=str(source),source_sha256=source_hash,
         source_run_id=provenance['run_id'],code=code,runtime=runtime,checkpoint=CHECKPOINT,**hardware))
    root = p1_root()
    verify(root.name==provenance['p1_run'], 'source used different frozen P1 assets')
    for graph, manifest in plan.items():
        work = dest/graph
        view = Target(graph,root,work)
        index = FactIndex(view.graph)
        matrix, cache, digests, score_proof, freeze = cache_for_graph(source,graph,manifest,view,index,provenance,cfg)
        if not args.smoke:
            verify(digests==smoke_sources[graph], f'{graph}: historical cache differs from verified smoke inputs')
        before[graph] = digests
        # Preserve the whole v1 demand set in smoke too, so the fingerprint is identical.
        batch = view.asset.meta['batch']
        demand = {int(view.asset.queries[j,d,1]) for i,_ in cache
                  for j in range(i//batch*batch,min((i//batch+1)*batch,len(view.asset.queries))) for d in (0,1)}
        backbone = FrozenBackbone(view.asset,demand,work,cfg)
        verify(backbone.static_fingerprint==score_proof['static'] and backbone.buffer_before==freeze['buffer_hash'] and
               max(backbone.precompute_peak_allocated,backbone.precompute_peak_reserved)<cfg['max_gpu_gb']*1e9,
               f'{graph}: frozen relation/D* fingerprint or resource mismatch')
        resources(cfg)
        assets = dict(checkpoint=CHECKPOINT, model_parameters=backbone.parameter_before,
             full_observation=view.asset.entry['observed_sha256'], baseline_logits=digests['full_scores.npz'],
             relation_embeddings=freeze['relation_embeddings_sha256'],dstar=freeze['dstar_cache_sha256'],
             source_query_manifest=digests['query_ids.json'],source_provenance=source_hash)
        selection = manifest[:cfg['smoke_queries_per_graph']] if args.smoke else manifest
        dump(work/'query_ids.json',selection)
        retriever = GroundedV2(view,index,backbone,cfg)
        offline = Evaluator(view.asset)
        results = []
        exact = {}
        emit('v2_graph_start',graph=graph,queries=len(selection),smoke=args.smoke)
        for row in selection:
            i,d = row['fact_index'], row['direction']
            path = work/'queries'/f'{i}-{d}.json'
            if args.smoke:
                first = i//batch*batch
                context_key = first,d
                if context_key not in exact:
                    context = view.asset.queries[first:first+batch,d].tolist()
                    exact[context_key] = backbone.score(context, backbone.full_ids, allow_split=False)
                verify(exact[context_key][i-first].tobytes()==matrix[i,d].tobytes(), f'{row["query_id"]}: uncut logits differ bitwise')
            source_path = f'queries/{i}-{d}.json'
            key = identity(dict(fingerprint=fingerprint,source_assets=assets,source_query=digests[source_path]))
            if path.is_file():
                record = read(path)
                verify(record['input_fingerprint']==key and record['query_id']==row['query_id'], 'v2 checkpoint input mismatch')
            else:
                record = score_query(view,index,backbone,retriever,offline,cache[i,d],matrix[i,d],assets)
                record.update(input_fingerprint=key,source_query_sha256=digests[source_path],resources=resources(cfg))
                dump(path,record)
            results.append(record)
            if len(results)%10==0 or len(results)==len(selection):
                emit('v2_graph_progress',graph=graph,done=len(results),total=len(selection),smoke=args.smoke)
        proof = backbone.close()
        resources(cfg)
        verify(proof['counterfactual_relation_encoder_calls']==0 and not proof['batch_adjustments'], 'frozen entity or relation context changed')
        dump(work/'completed.json',dict(count=len(results),full_logits_bitwise_checks=len(selection) if args.smoke else 0,
             unique_uncut_batches=len(exact),freeze_proof=proof))
        data[graph] = results
        del backbone, retriever, view, index, offline, matrix, cache
        gc.collect()
        torch.cuda.empty_cache()
    verify(sha(source/'provenance.json')==source_hash and all(sha(source/g/name)==value for g,files in before.items()
           for name,value in files.items()), 'historical source cache changed during v2')
    dump(dest/'source_cache_sha256.json',dict(provenance=source_hash,graphs=before,verified_unchanged=True))
    finish = dict(fingerprint=fingerprint,counts={g:len(v) for g,v in data.items()},elapsed_seconds=perf_counter()-start,
                  alpha_grounding=1.0,contrast_eta=0.0,focus_max=16,**hardware)
    if args.smoke:
        dump(dest/'verified.json',dict(finish,full_logits_bitwise=True,budget_valid=True,observation_only=True,receiver_hub_cost=0.))
    else:
        write_report(dest,data,cfg,args.mode,finish)
        dump(dest/'completed.json',finish)
    emit('v2_finished',smoke=args.smoke,**finish)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--mode',choices=('pilot','full'),default='pilot')
    parser.add_argument('--source-dir',type=Path,help='Required for manual full mode. Must already contain the paired v1 cache.')
    run(parser.parse_args())
