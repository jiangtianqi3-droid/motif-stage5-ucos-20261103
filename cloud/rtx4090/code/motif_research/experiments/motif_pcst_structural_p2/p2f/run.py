"""One process, atomic query checkpoints, smoke-gated full experiment."""
import argparse
import fcntl
import gc
import json
import os
from pathlib import Path
import subprocess
import traceback
from time import perf_counter

import numpy as np
import torch

from p2f.common import ROOT,LEGACY,config,verify,read,dump,sha,identity,emit,resources
from p2f.grounding import MotifLookup
from p2f.retrieval import Retrieval
from p2f.evaluate import evaluate_one,baseline
from p2f.report import build
from p2f.audit import run_audit
from p2f.reuse import ResultCache
from p2.assets import Target,p1_root,P1_SHA,CHECKPOINT
from v21.backbone import FrozenBackbone
from v21.graph import FactIndex
from src.recovery import verify_runtime
from src.io_utils import HISTORY


def signature(cfg):
    code = {str(p.relative_to(ROOT)):sha(p) for base in ('p2f','tests','scripts') for p in sorted((ROOT/base).glob('*')) if p.is_file()}
    deps = {str(p.relative_to(LEGACY)):sha(p) for base in ('motif_pcst_structural_p1/p1','motif_pcst_diagnostic_p2/p2')
            for p in sorted((LEGACY/'experiments'/base).glob('*.py'))}
    for p in sorted((ROOT.parent/'p2a_evidence_audit_v21/v21').glob('*.py')):
        deps['v21/'+p.name] = sha(p)
    for base in ('motif_pcst_api_poc_v1/src','query_community_v1/src'):
        for p in sorted((LEGACY/'experiments'/base).glob('*.py')):
            deps[str(p.relative_to(LEGACY))] = sha(p)
    return identity(dict(config=cfg,code=code,dependencies=deps,p1=P1_SHA)),code,deps


def sample(view,cfg,smoke,pilot=False):
    indices = np.random.default_rng(cfg['seed']).permutation(sorted(view.indices)).tolist()
    if smoke:
        indices = indices[:cfg['smoke_queries']//2]
    elif pilot:
        count=cfg['study']['queries_per_graph']
        verify(count>0 and count%2==0,'pilot must preserve paired directions')
        indices=indices[:count//2]
    return [(int(i),d) for i in indices for d in (0,1)]


def git_identity():
    # Windows-created worktrees store a Windows absolute gitdir. Supply its
    # translated WSL path explicitly; keep the shared worktree metadata intact.
    work = ROOT.parents[1]
    marker = work/'.git'
    cmd = ['git']
    if marker.is_file():
        pointer = marker.read_text(encoding='utf-8').strip().removeprefix('gitdir: ')
        if len(pointer)>2 and pointer[1]==':':
            pointer = '/mnt/'+pointer[0].lower()+pointer[2:].replace('\\','/')
        cmd += ['--git-dir='+pointer,'--work-tree='+str(work)]
    return dict(branch=subprocess.check_output(cmd+['branch','--show-current'],cwd=work,text=True).strip(),
                git_head=subprocess.check_output(cmd+['rev-parse','HEAD'],cwd=work,text=True).strip())


def run(args):
    cfg = config()
    study=read(ROOT/'configs/pilot.json') if (ROOT/'configs/pilot.json').exists() else {}
    if study.get('enabled'):
        cfg['study']=study
    pilot=bool(args.pilot)
    if pilot: verify(study.get('enabled') and not study.get('auto_full'),'pilot profile must not auto-expand')
    eval_cfg=dict(cfg)
    if study.get('enabled') and (pilot or args.smoke):
        eval_cfg['random_variance_queries_per_graph']=study['random_variance_queries_per_graph']
    root = ROOT/'results'
    root.mkdir(exist_ok=True)
    lock = (root/'experiment.lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    run_id,code,deps = signature(cfg)
    mode = 'smoke' if args.smoke else 'pilot' if pilot else 'full'
    directory = root/run_id/mode
    directory.mkdir(parents=True,exist_ok=True)
    status = dict(run_id=run_id,mode=mode,pid=os.getpid(),state='preflight',llm_api_requests=0,
                  planned_queries={g:(cfg['smoke_queries'] if args.smoke else study['queries_per_graph'] if pilot else n) for g,n in cfg['datasets'].items()})
    dump(root/'status.json',status)
    dump(root/'latest.json',dict(run_id=run_id,directory=str(directory)))
    if not args.smoke:
        gate = root/run_id/'smoke/verified.json'
        verify(gate.exists() and read(gate)['run_id']==run_id,'full run requires verified smoke of identical code/config')
    try:
        runtime = verify_runtime()
        p1 = p1_root()
        verify(read(p1/'audit.json')['commit']==cfg['p1_commit'],'P1 baseline commit')
        checkpoint = HISTORY/'topology-semantic-stage4-20261102/checkpoints/B2_s1024_step1000.pth'
        verify(sha(checkpoint)==CHECKPOINT,'frozen checkpoint hash')
        table = read(p1/'source_calibration.json')['table']
        dump(directory/'provenance.json',dict(run_id=run_id,config=cfg,code=code,dependencies=deps,
             runtime=runtime,p1_run=p1.name,checkpoint_sha=CHECKPOINT,
             **git_identity(),
             torch=torch.__version__,gpu=torch.cuda.get_device_name(),llm_api_requests=0))
        # Preserve the exact user request alongside the preregistered configuration.
        started = perf_counter()
        for graph,total in cfg['datasets'].items():
            if args.dataset and graph!=args.dataset:
                continue
            folder = directory/graph
            folder.mkdir(exist_ok=True)
            status.update(state='loading',dataset=graph,completed=0,
                          total=status['planned_queries'][graph])
            dump(root/'status.json',status)
            view = Target(graph,p1,folder)
            selection = sample(view,cfg,args.smoke,pilot)
            verify(len(view.indices)*2==total,'historical dataset query count changed')
            selected = [dict(query_id=f'{graph}:{i}:{d}',fact_index=i,direction=d,
                            head=int(view.asset.queries[i,d,0]),relation=int(view.asset.queries[i,d,1])) for i,d in selection]
            dump(folder/'query_ids.json',selected)
            batch = view.asset.meta['batch']
            demand = {int(view.asset.queries[j,d,1]) for i,_ in selection
                      for j in range(i//batch*batch,min((i//batch+1)*batch,len(view.asset.queries))) for d in (0,1)}
            index = FactIndex(view.graph)
            audit_selection = selection[:min(len(selection),cfg['audit_queries'] if graph=='FBIngram_25' else 26)]
            if not (folder/'audit/audit_summary.json').exists():
                emit('audit_started',dataset=graph,queries=len(audit_selection))
                run_audit(view,audit_selection,index,table,folder/'audit',cfg)
            emit('model_precompute',dataset=graph,relations=len(demand))
            backbone = FrozenBackbone(view.asset,demand,folder,cfg)
            verify(max(backbone.precompute_peak_allocated,backbone.precompute_peak_reserved)<cfg['max_gpu_gb']*1e9,
                   'relation precompute exceeded GPU ceiling')
            status.update(state='baseline',dataset=graph)
            dump(root/'status.json',status)
            matrix,summaries,offline = baseline(backbone,view,selection,folder)
            if args.smoke:
                # Exercise the real GPU operator on an empty evidence graph,
                # retaining every entity and relation ID as isolated nodes.
                empty = backbone.score([view.asset.queries[selection[0][0],selection[0][1]].tolist()],[])
                verify(empty.shape==(1,view.graph.n) and np.isfinite(empty).all(),'empty evidence boundary')
                dump(folder/'empty_graph_verified.json',dict(entities=view.graph.n,edges=0,all_finite=True))
            ref = offline.ref
            dump(folder/'baseline_mrr.json',dict(historical_all_queries_mrr=float(np.mean(1/ref)),
                selected_mrr=float(np.mean([summaries[q]['rr'] for q in selection])),
                selected_queries=len(selection),all_entity_proxy_exact=True))
            emit('baseline_verified',dataset=graph,queries=len(selection),resources=resources(cfg))
            lookup = MotifLookup(view.asset,backbone)
            retriever = Retrieval(view,index,lookup,table,cfg)
            reusable=ResultCache(cfg,graph,selection,matrix,summaries,deps) if study.get('enabled') and (pilot or args.smoke) else None
            for ordinal,query in enumerate(selection):
                i,d = query
                dest = folder/'queries'/f'{i}-{d}.json'
                if not dest.exists():
                    q_started = perf_counter()
                    is_stress = ordinal < (study['pressure_queries_per_graph'] if study.get('enabled') and (pilot or args.smoke) else 2 if args.smoke else cfg['stress_queries']//len(cfg['datasets']))
                    rec=reusable.get(query,ordinal,run_id,eval_cfg,is_stress) if reusable else None
                    if rec is not None:
                        rec['reuse_wall_seconds']=perf_counter()-q_started
                        dump(dest,rec)
                        emit('query_reused',dataset=graph,index=i,direction=d,source=rec['reused_from']['mode'])
                    else:
                        rec=score_new(view,index,backbone,offline,matrix,summaries,retriever,query,folder,eval_cfg,ordinal,is_stress)
                        rec['wall_seconds']=perf_counter()-q_started
                        rec['run_id']=run_id
                        dump(dest,rec)
                else:
                    verify(read(dest)['run_id']==run_id,'query checkpoint provenance mismatch')
                status.update(state='running',dataset=graph,completed=ordinal+1,total=len(selection),
                              resources=resources(cfg),elapsed_seconds=perf_counter()-started)
                dump(root/'status.json',status)
                emit('query_complete',dataset=graph,completed=ordinal+1,total=len(selection),
                     seconds=read(dest).get('wall_seconds'),resources=status['resources'])
            proof = backbone.close()
            dump(folder/'completed.json',dict(queries=len(selection),freeze_proof=proof,resources=resources(cfg)))
            del retriever,lookup,backbone,matrix,summaries,offline,index,view,reusable
            gc.collect()
            torch.cuda.empty_cache()
            build(directory,cfg,complete=False,mode=mode)
        if args.dataset:
            status.update(state='partial_dataset_complete')
        else:
            counts = {g:len(list((directory/g/'queries').glob('*.json'))) for g in cfg['datasets']}
            expected = status['planned_queries']
            verify(counts==expected,'missing query outputs')
            if args.smoke:
                gate = dict(run_id=run_id,counts=counts,zero_leakage_assertions=True,resources=resources(cfg),
                    budgets=cfg['budgets'],all_entity_baseline_exact=True,stage_one=True,stage_two=True)
                dump(directory/'stage_one_verified.json',gate)
                dump(directory/'stage_two_verified.json',gate)
                dump(directory/'verified.json',gate)
            decision = build(directory,cfg,complete=True,mode=mode)
            status.update(state='complete',decision=decision,resources=resources(cfg),elapsed_seconds=perf_counter()-started)
        dump(root/'status.json',status)
        emit('run_finished',**status)
    except BaseException as exc:
        status.update(state='failed',error=str(exc),traceback=traceback.format_exc())
        dump(root/'status.json',status)
        stamp = __import__('datetime').datetime.now().strftime('%Y%m%dT%H%M%S%f')
        dump(root/'errors'/f'{run_id}_{mode}_{stamp}.json',status)
        raise


def score_new(view,index,backbone,offline,matrix,summaries,retriever,query,folder,cfg,ordinal,is_stress):
    i,d=query
    methods,diagnostics,job = retriever.query(i,d,matrix[i,d],cfg['budgets'])
    for name,arm in [('R0-PPR','R0'),('R1-Vanilla-PCST','R1'),('R2','R2'),('R3-Old-PCST','R3'),('R4','R4')]:
        verify(set(methods[f'{name}@32']['detail']['legacy_ids'])==set(job['arms'][arm]['ids']),
               f'P1 replay cache mismatch: {view.key}:{i}:{d}:{arm}')
    return evaluate_one(view,index,backbone,offline,matrix[i,d],summaries[i,d],query,
                        methods,diagnostics,folder,cfg,ordinal,stress=is_stress)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--smoke',action='store_true')
    group.add_argument('--full',action='store_true')
    group.add_argument('--pilot',action='store_true')
    parser.add_argument('--dataset')
    run(parser.parse_args())
