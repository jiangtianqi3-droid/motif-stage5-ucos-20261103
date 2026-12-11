"""Frozen 4-graph small sample, no fitting, no 25-graph model evaluation.

Run through run_frozen_export.sh to reuse exact existing WSL runtime and batches.
"""
import argparse
import gc
import json
import resource
import subprocess
import time
from pathlib import Path
import numpy as np
import torch
from scipy.stats import rankdata
from experiments.motif_pcst_krlm_s3.src.cache_exporter import select_topk, write_cache, write_json
from experiments.motif_pcst_krlm_s3.src.cache_validator import sha256, digest, require, validate_cache, observation_digest
from experiments.motif_pcst_krlm_s3.src.text_vocab import restore_vocabulary, build_text_vocab
from p2.assets import Target, p1_root, CHECKPOINT
from v21.backbone import FrozenBackbone
from v21.graph import FactIndex

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
P2 = REPO/'experiments/motif_pcst_structural_p2'
HISTORY = Path('/mnt/d/motif-phase4-work')
OFFICIAL = HISTORY/'motif-pcst-api-poc-20261117-codex/third_party_sources/KRLM'
GRAPHS = ('WN18RRInductive_v1','FBIngram_25','FB15k237Inductive_v1','NELLInductive_v1')
START = time.monotonic()


def progress(args, graph, done, stage='真实冻结特征导出'):
    elapsed = time.monotonic()-START
    total = len(GRAPHS)*args.queries_per_graph
    completed = GRAPHS.index(graph)*args.queries_per_graph+done
    remaining = elapsed/max(1,completed)*(total-completed)+45
    import datetime
    tz = datetime.timezone(datetime.timedelta(hours=8))
    finish = datetime.datetime.now(tz)+datetime.timedelta(seconds=remaining)
    write_json(ROOT/'results/progress.json',dict(status='running',percent=70*completed/total,
               detail=f'{stage}：{completed}/{total} 条 · {graph}（{done}/{args.queries_per_graph}）',
               eta=f'预计结束 {finish:%H:%M:%S}（北京时间；按已完成量估算，含测试约 45 秒）',
               run_id=args.run_id,elapsed_seconds=elapsed,completed=completed,total=total))


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def raw_path(name):
    if name.startswith('FBIngram'):
        return REPO/'data/downstream/ingram/fb/25/raw'
    family = {'WN18RRInductive_v1':'IndWN18RR','FB15k237Inductive_v1':'IndFB15k237','NELLInductive_v1':'IndNELL'}[name]
    return REPO/'data/downstream/grail'/family/'v1/raw'


def export_graph(name, args, run, cfg, p1):
    source = P2/'results'/cfg['source_run_id']/'pilot'/name
    v2 = P2/'results/grounded_pcst_v2_pilot'/name
    directory = run/name
    directory.mkdir()
    progress(args,name,0,'正在加载模型和校验冻结资产')
    view = Target(name,p1,directory)
    graph,asset = view.graph,view.asset
    index = FactIndex(graph)
    observed = set(zip(map(int,graph.edge_index[0]),map(int,graph.edge_type),map(int,graph.edge_index[1])))
    plan = read(source/'query_ids.json')
    # Precompute ALL historical requested relation groups, including companions;
    # only export a tiny prefix of these already fixed query IDs.
    size = asset.meta['batch']
    demand = {int(asset.queries[j,d,1]) for row in plan for j in range(row['fact_index']//size*size,min((row['fact_index']//size+1)*size,len(asset.queries))) for d in (0,1)}
    backbone = FrozenBackbone(asset,demand,directory,cfg)
    historical_freeze = read(source/'freeze_proof.json')
    score_proof = read(source/'full_scores_proof.json')
    require(backbone.static_fingerprint == score_proof['static'], 'frozen baseline static fingerprint changed')
    for file,key in [('full_relation_embeddings.npz','relation_embeddings_sha256'),('full_dstar.npz','dstar_cache_sha256'),('relation_cache_schedule.json','relation_schedule_sha256')]:
        require(sha256(source/file)==historical_freeze[key]==sha256(directory/file), 'frozen asset mismatch '+file)
    require(sha256(source/'full_scores.npz') == score_proof['sha256'], 'historical logit checksum')
    with np.load(source/'full_scores.npz',allow_pickle=False) as archive:
        baseline = {tuple(map(int,pair)):score.copy() for pair,score in zip(archive['indices'],archive['scores'])}
    ents,rels,raw_files = restore_vocabulary(name,raw_path(name),graph.n,graph.R,graph.edge_index,graph.edge_type)
    text = build_text_vocab(name,ents,rels,OFFICIAL,raw_files)
    degree = rankdata(graph.out_degree,method='average')/graph.n
    arrays = {key:[] for key in ('topk_ids','topk_scores','topk_embs','head_embs','rel_embs','margin_12','head_ids','relation_ids','directions','query_ids','subg_node_ids','subg_node_embs','subg_rel_ids','subg_rel_embs')}
    n_ptr, r_ptr, records, proofs, batch_cache = [0],[0],[],[],{}
    captured = []
    dim = backbone.net.entity_model.dims[-1]
    require(dim==backbone.net.entity_model.dims[0], 'explicit representation extraction must be reviewed for unequal dimensions')
    # The MLP consumes [last_hidden,query] from native bellmanford, gathered for
    # ALL entities. Capture first d coordinates without changing forward numerics.
    def capture(module, inputs):
        captured.append(inputs[0][...,:dim].detach().cpu().numpy().copy())
    handle = backbone.net.entity_model.mlp.register_forward_pre_hook(capture)
    chosen = plan[:args.queries_per_graph]
    try:
        for row in chosen:
            i,d = row['fact_index'],row['direction']
            head,rel = map(int,asset.queries[i,d])
            first = i//size*size
            if (first,d) not in batch_cache:
                captured.clear()
                context = asset.queries[first:first+size,d].tolist()
                score = backbone.score(context,backbone.full_ids,allow_split=False)
                require(len(captured)==1, 'expected single unsplit native MLP call')
                batch_cache[first,d] = score,captured[0]
            score,features = batch_cache[first,d]
            score,features = score[i-first],features[i-first]
            require(np.array_equal(score,baseline[i,d]), 'raw full logits must match historic baseline bitwise')
            ids = select_topk(score,head,rel,observed)
            evidence_file = v2/'queries'/f'{i}-{d}.json'
            evidence = read(evidence_file)
            require(evidence['query_id']==row['query_id'] and evidence['head_id']==head and evidence['rel_id']==rel, 'v2 query identity')
            # Source v2 purchases paths for at most 16 focus candidates. The
            # optional four are chosen from ranks 13-30, so rank >16 can have
            # evidence. Derive every mask from actual paths, never rank alone.
            paths = {str(c):pp for c,pp in evidence['paths'].items() if int(c) in ids}
            for pp in paths.values():
                for path in pp:
                    node_ids = [head]+[int(e[2]) for e in path['facts']]
                    path['deg_quantile'] = [float(degree[n]) for n in node_ids]
                    # Legacy canonical(p) is a SORTED SET, not hop-aligned IDs.
                    # Keep it as provenance, and derive the aligned map from the
                    # real directed observation indices for the new contract.
                    path['source_canonical_fact_ids_set'] = path['canonical_fact_ids']
                    aligned = [int(index.directed_to_id[e]) for e in path['directed_edge_ids']]
                    require(sorted(set(aligned))==path['source_canonical_fact_ids_set'],'legacy canonical fact set differs')
                    path['canonical_fact_ids'] = aligned
            facts = [dict(triple=list(map(int,index.facts[fid])),canonical_fact_id=int(fid),is_inverse=False) for fid in evidence['selected_fact_ids']]
            nodes = sorted({node for fact in facts for node in (fact['triple'][0],fact['triple'][2])})
            relations = sorted({relid for fact in facts for relid in (fact['triple'][1],fact['triple'][1]+graph.R//2)})
            rep = backbone.reps[rel].detach().cpu().numpy()
            mask = [int(bool(paths.get(str(int(c)),[]))) for c in ids]
            messages = index.closure(evidence['selected_fact_ids'])
            rec = dict(query_id=row['query_id'],graph_id=name,head_id=head,relation_id=rel,prediction_direction=d,
                       grounded_pcst_version='v2',num_relations=graph.R,facts=facts,paths=paths,evidence_mask=mask,
                       candidate_policy='observed_only_filter_no_test_siblings',
                       counts=dict(canonical_facts=len(facts),original_directed_facts=len(facts),message_edges=len(messages),paths=sum(map(len,paths.values()))),
                       source_query_sha256=sha256(evidence_file),source_input_fingerprint=evidence['input_fingerprint'])
            records.append(rec)
            for key,val in dict(topk_ids=ids,topk_scores=score[ids],topk_embs=features[ids],head_embs=features[head],rel_embs=rep[rel],
                                margin_12=score[ids[0]]-score[ids[1]],head_ids=head,relation_ids=rel,directions=d,query_ids=row['query_id']).items():
                arrays[key].append(val)
            arrays['subg_node_ids'].extend(nodes); arrays['subg_node_embs'].extend(features[nodes])
            arrays['subg_rel_ids'].extend(relations); arrays['subg_rel_embs'].extend(rep[relations])
            n_ptr.append(n_ptr[-1]+len(nodes)); r_ptr.append(r_ptr[-1]+len(relations))
            proofs.append(dict(query_id=row['query_id'],logits_bitwise_equal=True,intermediate_not_top50=len(set(nodes)-set(map(int,ids))),
                               nonquery_relations=len(set(relations)-{rel}),topk_head_first=int(ids[0]),evidence_slots=sum(mask)))
            progress(args,name,len(records))
    finally:
        handle.remove()
    proof = backbone.close()
    require(proof['parameter_sha_before']==proof['parameter_sha_after']==asset.meta['parameter_sha256_before'], 'backbone modified')
    require(max(proof['peak_allocated'],proof['peak_reserved'])<cfg['max_gpu_gb']*1e9,'GPU allocator limit exceeded')
    require(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<cfg['max_rss_gb']*1e9,'RSS limit exceeded')
    arrays['subg_node_ptr'],arrays['subg_rel_ptr'] = n_ptr,r_ptr
    floats = {'topk_scores','topk_embs','head_embs','rel_embs','margin_12','subg_node_embs','subg_rel_embs'}
    arrays = {key:np.asarray(val,dtype=np.float32 if key in floats else str if key=='query_ids' else np.int64) for key,val in arrays.items()}
    arrays['subg_node_embs'] = arrays['subg_node_embs'].reshape(-1,dim)
    arrays['subg_rel_embs'] = arrays['subg_rel_embs'].reshape(-1,dim)
    source_files = [source/'query_ids.json',source/'full_scores.npz',source/'freeze_proof.json',v2/'query_ids.json',P2/'results/grounded_pcst_v2_pilot/provenance.json']
    source_files += [v2/'queries'/f"{r['fact_index']}-{r['direction']}.json" for r in chosen]
    manifest = dict(graph_name=name,dataset_sha256=asset.entry['sha256'],observation_graph_sha256=asset.entry['observed_sha256'],
                    embedding_source='motif_b2_dstar',backbone_checkpoint_sha256=CHECKPOINT,grounded_pcst_version='v2',
                    grounded_pcst_config_hash=sha256(P2/'configs/grounded_pcst_v2.json'),num_entities=graph.n,num_relations=graph.R,
                    num_queries=len(records),candidate_k=50,embedding_dim=dim,path_max_hops=3,evidence_budget=32,
                    has_entity_text=not text['anonymous_graph'],creation_code_commit=args.code_commit,
                    allowed_observation_sha256=observation_digest(observed),
                    source_asset_hashes={str(p):sha256(p) for p in source_files},
                    capabilities=dict(entity_features=True,relation_features=True,subgraph_features=True),score_semantics='raw_logits',
                    candidate_policy='observed_only_filter_no_test_siblings',run_kind='real_frozen_export',
                    exporter_code_sha256={str(p.relative_to(ROOT)):sha256(p) for p in [Path(__file__),*sorted((ROOT/'src').glob('*.py'))]},
                    source_split_policy='GraIL: merged valid_ind/test_ind as frozen upstream; InGram: test. No split altered.',
                    created_run_id=run.name)
    # Include working code and true vocab sources in identity as HEAD does not
    # include this uncommitted phase or the untracked upstream v2 fixes.
    manifest['source_asset_hashes'].update(manifest['exporter_code_sha256'])
    manifest['source_asset_hashes'].update(text['sources'])
    cache = write_cache(ROOT/'cache_krlm',manifest,arrays,records,text,observed)
    np.savez_compressed(directory/'allowed_observation.npz',triples=np.asarray(sorted(observed),np.int64))
    write_json(directory/'export_proof.json',dict(cache=str(cache),queries=proofs,freeze=proof,
               observation_sha256=sha256(directory/'allowed_observation.npz'),
               cache_manifest_sha256=sha256(cache/'manifest.json'),source_files={str(p):sha256(p) for p in source_files},
               resources=dict(rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                              gpu_peak_allocated=proof['peak_allocated'],gpu_peak_reserved=proof['peak_reserved'])))
    print(json.dumps(dict(graph=name,cache=str(cache),queries=len(records),dim=dim,proofs=proofs)),flush=True)
    del backbone,view,batch_cache
    gc.collect(); torch.cuda.empty_cache()
    return dict(graph=name,cache=str(cache),proof=str(directory/'export_proof.json'))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run-id',required=True)
    parser.add_argument('--queries-per-graph',type=int,default=4)
    parser.add_argument('--code-commit',required=True,help='Windows Git HEAD; Linux Git cannot resolve the Windows worktree gitdir')
    args=parser.parse_args()
    require(1 <= args.queries_per_graph <= 6, 'Phase 0 export limited to tiny sample')
    require(len(args.code_commit)==40 and all(c in '0123456789abcdef' for c in args.code_commit),'invalid creation commit')
    run=ROOT/'results'/args.run_id
    run.mkdir(exist_ok=False)
    cfg=read(P2/'configs/grounded_pcst_v2.json')
    require(sha256(HISTORY/'topology-semantic-stage4-20261102/checkpoints/B2_s1024_step1000.pth')==CHECKPOINT,'checkpoint file hash')
    before={str(p):sha256(p) for p in (P2/'p2f').glob('*.py')}
    p1=p1_root()
    exports=[export_graph(g,args,run,cfg,p1) for g in GRAPHS]
    require(before=={p:sha256(Path(p)) for p in before},'upstream code changed')
    write_json(run/'completed.json',dict(run_id=args.run_id,exports=exports,upstream_code_unchanged=True,
              llm_api_requests=0,train_backbone=False,upstream_code_sha256=before))
    write_json(ROOT/'results/real_cache_index.json',dict(run_id=args.run_id,exports=exports))
    progress(args,GRAPHS[-1],args.queries_per_graph,'真实缓存已完成，等待测试与报告核对')


if __name__=='__main__':
    main()
