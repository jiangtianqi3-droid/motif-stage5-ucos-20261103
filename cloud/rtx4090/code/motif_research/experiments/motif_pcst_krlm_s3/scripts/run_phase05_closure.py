"""Ten-step, 16-real-query official-class engineering matrix; no gold labels."""
import copy
import argparse
import re
import datetime
import json
import sys
import time
import traceback
from contextlib import nullcontext
from pathlib import Path
import torch
import transformers.configuration_utils
from transformers import LlamaConfig
from experiments.motif_pcst_krlm_s3.src.krlm_official_loader import load_krlm_official_modules
from experiments.motif_pcst_krlm_s3.src.phase05_tiny_model import OfficialTinyClosure,read_real_batch
from experiments.motif_pcst_krlm_s3.src.distillation_loss import hybrid_distillation_loss,parameter_hashes,gradient_summary
from experiments.motif_pcst_krlm_s3.src.krlm_official_adapter import simulate_nf4_frozen_linears

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/phase05_closure'


def dump(path,value):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    temp.replace(path)


def precision_context(device,precision):
    if precision=='fp32':
        return nullcontext()
    return torch.autocast(device,dtype={'fp32':torch.float32,'bf16':torch.bfloat16,'fp16':torch.float16}[precision],enabled=precision!='fp32')


def full_mask_invariance(model,batch,device,precision):
    memory,valid=model.memory_inputs(batch)
    noise=torch.randn_like(memory)*1e4
    altered=torch.where(valid[...,None],memory,noise)
    results=[]
    for mem in (memory,altered):
        model.zero_grad(set_to_none=True)
        with precision_context(device,precision):
            out=model(batch,memory_override=(mem,valid))
            loss,_=hybrid_distillation_loss(out,batch['structure_scores'])
        (loss*256).backward(retain_graph=True)
        results.append((out.detach(),{name:p.grad.detach().clone() if p.grad is not None else None
                                     for name,p in model.named_parameters() if p.requires_grad}))
    error=float((results[0][0]-results[1][0]).abs().max()); grad_error=0.
    for name,a in results[0][1].items():
        b=results[1][1][name]
        if a is None or b is None:
            assert a is None and b is None
        else:
            grad_error=max(grad_error,float((a-b).abs().max()))
    assert error==0. and grad_error==0.
    return dict(masked_slots=int((~valid).sum()),output_error=error,gradient_error=grad_error)


def run(modules,batch,gqa,variant,device,precision,cp,nf4=False):
    seed=20261125
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    config=LlamaConfig(num_hidden_layers=4,hidden_size=128,intermediate_size=256,vocab_size=512,
                       num_attention_heads=4,num_key_value_heads=2 if gqa else 4,attention_dropout=0.,pad_token_id=0,use_cache=False)
    model=OfficialTinyClosure(modules,config,variant).to(device).train()
    quantized=simulate_nf4_frozen_linears(model.llm) if nf4 else 0
    if cp!='off':
        model.llm.gradient_checkpointing_enable({'use_reentrant':cp=='reentrant'})
    frozen=parameter_hashes(model)
    plugin_before={n:p.detach().clone() for n,p in model.named_parameters() if n.startswith(('path_encoder.','memory.'))}
    optimizer=torch.optim.SGD([p for p in model.parameters() if p.requires_grad],lr=.01,momentum=0.,weight_decay=0.)
    scaler=torch.cuda.amp.GradScaler(enabled=precision=='fp16',init_scale=256.,growth_interval=1000)
    if device=='cuda':
        torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
    start=time.monotonic(); history=[]; initial_logits=None
    for step in range(10):
        optimizer.zero_grad(set_to_none=True)
        with precision_context(device,precision):
            logits=model(batch)
            loss,parts=hybrid_distillation_loss(logits,batch['structure_scores'])
        if step==0: initial_logits=logits.detach().cpu().clone()
        assert torch.isfinite(loss) and float(loss)<1e4
        scaler.scale(loss).backward(); scaler.unscale_(optimizer)
        gradients=gradient_summary(model)
        assert all(group['finite'] for group in gradients.values())
        assert gradients['krl']['norm']>0 and gradients['predictor']['norm']>0
        if variant=='K1+':
            assert all(gradients[k]['norm']==0 for k in ('path_encoder','memory_projection','alpha_gate'))
        elif variant=='K5':
            if step==0:
                assert gradients['alpha_gate']['norm']>0
                assert gradients['path_encoder']['norm']==gradients['memory_projection']['norm']==0
            elif step==1:
                assert all(gradients[k]['norm']>0 for k in ('path_encoder','memory_projection','alpha_gate'))
        elif variant=='K4':
            assert gradients['path_encoder']['norm']>0 and gradients['memory_projection']['norm']>0
        assert batch['candidates'].grad is None and batch['relation_features'].grad is None
        scaler.step(optimizer); scaler.update()
        assert all(torch.isfinite(p).all() for p in model.parameters())
        if variant in ('K1+','K5'):
            memory,_=model.memory_inputs(batch)
            mask=batch['evidence_mask'] if variant=='K5' else torch.zeros_like(batch['evidence_mask'])
            assert torch.equal(memory[~mask],batch['candidates'][~mask])
        history.append(dict(step=step,loss=float(loss),ce=float(parts['ce']),kl=float(parts['kl']),gradients=gradients))
    unchanged=parameter_hashes(model)==frozen
    assert unchanged
    plugin_delta={n:float((p.detach()-plugin_before[n]).abs().max()) for n,p in model.named_parameters() if n in plugin_before}
    if variant=='K1+': assert all(value==0 for value in plugin_delta.values())
    alpha=float(model.memory.alpha.tanh().norm()) if variant in ('K1+','K5') else None
    if variant=='K5': assert alpha>0
    mask_check=full_mask_invariance(model,batch,device,precision) if variant=='K4' else None
    if device=='cuda': torch.cuda.synchronize()
    result=dict(architecture='GQA4:2' if gqa else 'MHA4:4',variant=variant,device=device,precision=precision,checkpointing=cp,
                nf4_simulation=nf4,nf4_simulated_linear_count=quantized,steps=10,history=history,seed=seed,
                step10_alpha_norm=alpha,plugin_max_update=max(plugin_delta.values(),default=0),frozen_unchanged=unchanged,
                frozen_hashes=frozen,allowlist=model.allowlist,finite=True,gate='passed',query_ids=batch['queries'],
                gpu_peak_allocated=torch.cuda.max_memory_allocated() if device=='cuda' else 0,
                gpu_peak_reserved=torch.cuda.max_memory_reserved() if device=='cuda' else 0,
                mask_invariance=mask_check,seconds=time.monotonic()-start)
    return result,initial_logits


def main():
    global OUT
    parser=argparse.ArgumentParser()
    parser.add_argument('--run-id',default='phase05_closure')
    args=parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]+',args.run_id):
        raise ValueError('run-id must be a simple directory name')
    OUT=ROOT/'results'/args.run_id
    OUT.mkdir(exist_ok=True)
    if (OUT/'matrix.json').exists():
        raise RuntimeError('do not overwrite completed Phase 0.5 run')
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    assert torch.cuda.is_available()
    modules=load_krlm_official_modules('/mnt/d/motif-phase4-work/motif-pcst-api-poc-20261117-codex/third_party_sources/KRLM')
    batches={device:read_real_batch(device) for device in ('cpu','cuda')}
    plans=[(gqa,device,precision,cp,variant,False) for gqa in (False,True)
           for device,precision,cp in [('cpu','fp32','off'),('cpu','fp32','nonreentrant'),('cpu','fp32','reentrant'),
                  ('cuda','bf16','nonreentrant'),('cuda','bf16','reentrant'),('cuda','fp16','nonreentrant'),('cuda','fp16','reentrant')]
           for variant in ('K1','K1+','K5','K4')]
    plans += [(gqa,'cuda','fp16','nonreentrant','K5',True) for gqa in (False,True)]
    baseline={}; baseline_loss={}; runs=[]; started=time.monotonic()
    for i,(gqa,device,precision,cp,variant,nf4) in enumerate(plans):
        name=f"{'gqa' if gqa else 'mha'}_{device}_{precision}_{cp}_{variant.replace('+','plus')}{'_nf4sim' if nf4 else ''}"
        try:
            result,logits=run(modules,batches[device],gqa,variant,device,precision,cp,nf4)
            key=gqa,device,precision,cp
            if variant=='K1':
                baseline[key]=logits; baseline_loss[key]=result['history'][0]['loss']
            if variant in ('K5','K1+') and not nf4:
                result['step0_logit_error']=float((logits-baseline[key]).abs().max())
                result['step0_loss_error']=abs(result['history'][0]['loss']-baseline_loss[key])
                assert result['step0_logit_error']==result['step0_loss_error']==0
            dump(OUT/(name+'.json'),result)
            runs.append(result)
        except Exception:
            (OUT/(name+'_error.txt')).write_text(traceback.format_exc(),encoding='utf-8')
            dump(ROOT/'results/phase05_progress.json',dict(status='failed',percent=100*i/len(plans),detail='Phase 0.5 validation failed: '+name,eta='See error log'))
            raise
        elapsed=time.monotonic()-started
        finish=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8)))+datetime.timedelta(seconds=elapsed/(i+1)*(len(plans)-i-1))
        dump(ROOT/'results/phase05_progress.json',dict(status='running',percent=85*(i+1)/len(plans),
             detail=f'Official 10-step matrix {i+1}/{len(plans)}: {name}',eta=f'ETA {finish:%H:%M:%S} Beijing time; tests/reports follow'))
        print(json.dumps(dict(done=i+1,total=len(plans),run=name,seconds=result['seconds'],loss=result['history'][-1]['loss'])),flush=True)
    dump(OUT/'matrix.json',dict(completed=True,run_id=args.run_id,run_kind='random_tiny_official_engineering_only',runs=runs,
         torch=torch.__version__,gpu=torch.cuda.get_device_name(0),seconds=time.monotonic()-started,
         data_gate='Data-Blocked',labels='frozen structure argmax pseudo-labels; no target gold loaded'))


if __name__=='__main__':
    main()
