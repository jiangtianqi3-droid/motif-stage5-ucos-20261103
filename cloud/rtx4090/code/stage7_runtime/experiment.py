"""Source-only selection -> immutable freeze -> target evaluation -> report."""
import itertools, sys
import numpy as np
from s7util import *
from calibration import ZERO

def grid():
    out=[dict(ZERO)]
    # U-Scale c is the effective edge factor, alpha=1 avoids redundant products.
    for c in [.50,.65,.75,.85,.95]:out.append(dict(kind='U-Scale',c=c,alpha=1.,anchor=False))
    for anchor in [False,True]:
        for kind in ['D1','D2','D2-Formula','D-Sender','D2-L5']:
            gammas=[.25,.5,.75,1.] if kind=='D-Sender' else ([.25,.5,.75] if kind=='D2-Formula' else [.25,.5,1.])
            for gamma,alpha in itertools.product(gammas,[.05,.1,.2,.4]):
                out.append(dict(kind=kind,gamma=gamma,alpha=alpha,anchor=anchor))
        # gamma2=0 cases are exactly D-Sender and are not redundantly rerun.
        for g1,alpha in itertools.product([.5,.75],[.05,.1,.2,.4]):
            out.append(dict(kind='D-Asym',gamma1=g1,gamma2=.15,alpha=alpha,anchor=anchor))
    return out

def initialize():
    if (ROOT/'protocol.json').exists():return
    for f in ['evaluation','results','logs']: (ROOT/f).mkdir(exist_ok=True)
    records=read(S6/'analysis/inputs.json')
    manifest=read(HISTORY/'frozen.json')['records']
    manifest={k:{a:r[a] for a in ['tag','seed','best_step','checkpoint','checkpoint_sha256','config']} for k,r in manifest.items() if k in [f'{b}_s{s}' for b in ['B1','B2'] for s in SEEDS]}
    assert len(manifest)==6
    for r in manifest.values():assert sha(HISTORY/r['checkpoint'])==r['checkpoint_sha256']
    dump(ROOT/'model_manifest.json',manifest,exclusive=True)
    dump(ROOT/'inputs.json',records,exclusive=True)
    protected={str(p):sha(p) for p in S6.rglob('*') if p.is_file() and not any(x in p.parts for x in ['triton_cache','__pycache__','torch_extensions'])}
    for p in list(HISTORY.glob('*.py'))+[HISTORY/'protocol.json',HISTORY/'frozen.json']+[HISTORY/r['checkpoint'] for r in manifest.values()]:protected[str(p)]=sha(p)
    dump(ROOT/'protected_inputs.json',protected,exclusive=True)
    protocol=dict(stage='7',created_at=now(),training_steps=0,sources=[r['key'] for r in records if r['source']],source_queries=512,
        selection='equal-source macro filtered bidirectional MRR only; all choices locked before target evaluation; no target adaptation',
        static_grid=grid(),query_grid=dict(alpha_max=[.3,.5],kappa=[2.,5.],tau=[0.,.5,1.],hard=True),
        query_base='source-best nonconstant static structural operator; select query gate on same source validation only',
        Dstar='source-best of static grid, B0 and query grid; one shared config transferred unchanged to every backbone and seed',
        tie='within 1e-12 choose smaller alpha, then config canonical hash',
        degree='new operators d=augmented effective incoming count; inverse paired: original incidence total; legacy D2 uses augmented in+out and gamma/2 per side',
        mean_anchor='global observation edge arithmetic mean, duplicates included; only edge messages scaled, boundary unscaled',
        dynamic_gate='population mean/std of log1p augmented incoming over all graph nodes; h from native negative_sample_to_tail',
        evaluation_batch=dict(source=4,target=16),batch_policy='fixed across all methods, fail rather than silently change after baseline',
        seeds=SEEDS,targets=[[r['group'],r['key']] for r in records if not r['source']],
        RRF=dict(k=60,component_candidate_ranking='unfiltered pessimistic ties; all entities; filtered evaluation only after fusion',
                 pools=['B0','B1','B2','B0+D*','B2+D*'],seed_pool='equal mean 1/(60+rank) over all three fixed training seeds',
                 weights='nonnegative simplex increments .25, all 70 weight vectors; three-source macro MRR only; tie lower nonzero count then lexicographic weights'),
        bootstrap=dict(replicates=5000,seed=20261106,unit='original fact, bind directions and average fixed seeds before resampling; stratified graph macro',
                       endpoint='P90 inclusive observation incoming degree; select directions then resample original facts with nonempty selection; bootstrap ratio sum selected directional deltas / selected direction count'),
        endpoint_groups=['source_endpoint_high','answer_endpoint_high','neither_endpoint_high'],
        exposure='11 historically exposed frozen targets; not a fresh blind evaluation',independent_source_confirmation=False,
        mechanism_controls='legacy D1(.2,.25), D2(.4,.5); matched anchor + D-Sender(gamma=.25/.5) + D2-L5(.4,.5) included alongside family source winners',
        numerical='native backend, native baseline path at alpha=0 and layer6 D2-L5; compare all baseline ranks to stage6/stage4, retain differences')
    dump(ROOT/'protocol.json',protocol,exclusive=True)
    dump(ROOT/'run_identity.json',dict(identity=identity(dict(code=codehash(),models=manifest,inputs=records)),code=codehash()),exclusive=True)
    emit('initialized',configs=len(grid()),protected_files=len(protected))

def choose(rows):
    maximum=max(x['macro_mrr'] for x in rows)
    return min((x for x in rows if x['macro_mrr']>=maximum-1e-12),key=lambda x:(x['config']['alpha'],tag(x['config'])))

def source_static():
    from engine import Session
    records=[r for r in read(ROOT/'inputs.json') if r['source']];rows=[]
    for rec in records:
        s=Session(rec)
        for cfg in grid():
            info=s.evaluate(tag(cfg),cfg)
            rows.append(dict(source=rec['key'],method=tag(cfg),config=cfg,**{k:info[k] for k in metric(np.array([1]))}))
        s.close()
    table=[dict(method=tag(c),config=c,macro_mrr=float(np.mean([r['mrr'] for r in rows if r['method']==tag(c)]))) for c in grid()]
    families={}
    zero=table[0]
    for kind,anchor in itertools.product(['D1','D2','D2-Formula','D-Sender','D2-L5','D-Asym'],[False,True]):
        eligible=[r for r in table if r['config']['kind']==kind and r['config'].get('anchor')==anchor]
        if kind=='D-Asym':
            eligible += [r for r in table if r['config']['kind']=='D-Sender' and r['config']['gamma'] in [.5,.75] and r['config']['anchor']==anchor]
        families[kind+('-MA' if anchor else '')]=choose([zero]+eligible)
    families['U-Scale']=choose([zero]+[r for r in table if r['config']['kind']=='U-Scale'])
    structural=choose([r for r in table if r['config']['kind'] not in ['B0','U-Scale']])
    dump(ROOT/'results/static_selection.json',dict(families=families,query_base=structural,rows=table))
    csvout(ROOT/'results/source_static_metrics.csv',[dict(r,config=__import__('json').dumps(r['config'],sort_keys=True)) for r in rows])
    csvout(ROOT/'results/source_static_grid.csv',[dict(r,config=__import__('json').dumps(r['config'],sort_keys=True)) for r in table])

def query_configs():
    base=read(ROOT/'results/static_selection.json')['query_base']['config'];out=[]
    for am,tau,mode in itertools.product([.3,.5],[0.,.5,1.],['sigmoid2','sigmoid5','hard']):
        cfg=dict(base);cfg['alpha']=am
        cfg['gate']=dict(amax=am,tau=tau,mode='hard' if mode=='hard' else 'sigmoid',kappa=0. if mode=='hard' else float(mode[-1]))
        out.append(cfg)
    return out

def source_query():
    from engine import Session
    rows=[];cfgs=query_configs()
    for rec in [r for r in read(ROOT/'inputs.json') if r['source']]:
        s=Session(rec)
        for cfg in cfgs:
            info=s.evaluate(tag(cfg),cfg);rows.append(dict(source=rec['key'],method=tag(cfg),config=cfg,mrr=info['mrr']))
        s.close()
    table=[dict(method=tag(c),config=c,macro_mrr=float(np.mean([r['mrr'] for r in rows if r['method']==tag(c)]))) for c in cfgs]
    static=read(ROOT/'results/static_selection.json');query=choose([static['rows'][0]]+table)
    best=choose(static['rows']+table)
    out=dict(selected_at=now(),Dstar=best,Dquery=query,static_families=static['families'],query_base=static['query_base'],query_rows=table)
    if (ROOT/'entity_frozen.json').exists():assert read(ROOT/'entity_frozen.json')['Dstar']==best
    else:dump(ROOT/'entity_frozen.json',out,exclusive=True)
    csvout(ROOT/'results/source_query_grid.csv',[dict(r,config=__import__('json').dumps(r['config'],sort_keys=True)) for r in table])
    csvout(ROOT/'results/source_query_metrics.csv',[dict(r,config=__import__('json').dumps(r['config'],sort_keys=True)) for r in rows])
    emit('entity_frozen',Dstar=best,Dquery=query)

def synergy(records):
    from engine import Session
    cfg=read(ROOT/'entity_frozen.json')['Dstar']['config']
    for rec in records:
        for family in ['B0','B1','B2']:
            for seed in ([1024] if family=='B0' else SEEDS):
                s=Session(rec,family,seed);base=family if family=='B0' else family+'_s'+str(seed)
                s.evaluate(base,ZERO,features=True)
                s.evaluate(base+'+Dstar',cfg,features=family!='B1')
                s.close()

def target_controls():
    f=read(ROOT/'entity_frozen.json');out={'B0':dict(ZERO),'D-Query':f['Dquery']['config'],'Dstar':f['Dstar']['config']}
    out.update({k:v['config'] for k,v in f['static_families'].items()})
    out['U-Scale-MA']=dict(ZERO) # Constant edge weight divided by its own mean is one.
    # Matched-alpha/exponent/layer controls fix hyperparameters, essential for mechanism.
    for name,g,a in [('D1-legacy',.25,.2),('D2-legacy',.5,.4),('D2-L5-matched',.5,.4),('D-Sender-matched',.25,.4),('D-Sender-strong-matched',.5,.4),('D2-Formula-matched',.25,.4)]:
        kind={'D1-legacy':'D1','D2-legacy':'D2','D2-L5-matched':'D2-L5','D-Sender-matched':'D-Sender','D-Sender-strong-matched':'D-Sender','D2-Formula-matched':'D2-Formula'}[name]
        for anchor in [False,True]:out[name+('-MA' if anchor else '')]=dict(kind=kind,gamma=g,alpha=a,anchor=anchor)
    # Pure uniform with exactly legacy D2 edge mean, fixed legacy alpha.
    out['U-D2-Mean']=dict(kind='U-Scale',alpha=.4,c='legacy_D2_edge_mean',anchor=False)
    return out

def formal():
    from engine import Session
    from calibration import factors
    f=read(ROOT/'frozen.json');assert f['code']==codehash(),'Frozen implementation changed'
    records=[r for r in read(ROOT/'inputs.json') if not r['source']]
    synergy(records)
    for rec in records:
        s=Session(rec)
        done={}
        for name,cfg in f['target_controls'].items():
            if name=='U-D2-Mean':
                _,_,_,stat=factors(s.d.edge_index,s.d.num_nodes,dict(kind='D2',gamma=.5,alpha=.4,anchor=False))
                cfg=dict(cfg,c=stat['raw_edge_mean'])
            if tag(cfg) in done:
                original=artifact(rec['key'],done[tag(cfg)]);p=artifact(rec['key'],name)
                if p!=original:
                    import shutil
                    shutil.copyfile(original,p)
                    dump(p.with_suffix('.json'),dict(alias=done[tag(cfg)],config=cfg,npz_sha256=sha(p)))
            else:
                s.evaluate(name,cfg);done[tag(cfg)]=name
        s.close()
    from fusion import target_rrf
    target_rrf(records)

def source_controls():
    from engine import Session
    from calibration import factors
    import shutil
    controls=target_controls()
    for rec in [r for r in read(ROOT/'inputs.json') if r['source']]:
        s=Session(rec)
        for name,cfg in controls.items():
            if name=='U-D2-Mean':
                _,_,_,st=factors(s.d.edge_index,s.d.num_nodes,dict(kind='D2',gamma=.5,alpha=.4,anchor=False))
                cfg=dict(cfg,c=st['raw_edge_mean'])
            origin=artifact(rec['key'],tag(cfg));p=artifact(rec['key'],name)
            if origin.exists():
                if not p.exists():
                    shutil.copyfile(origin,p)
                    dump(p.with_suffix('.json'),dict(alias=tag(cfg),config=cfg,npz_sha256=sha(p)))
            else:s.evaluate(name,cfg)
        s.close()

def main():
    step=sys.argv[1]
    if step=='init':initialize()
    elif step=='static':source_static()
    elif step=='query':source_query()
    elif step=='synergy':synergy([r for r in read(ROOT/'inputs.json') if r['source']])
    elif step=='source-controls':source_controls()
    elif step=='rrf':
        if (ROOT/'frozen.json').exists():
            assert read(ROOT/'frozen.json')['code']==codehash()
            emit('reuse_frozen',sha256=sha(ROOT/'frozen.json'))
            return
        from fusion import source_rrf
        r=source_rrf([x for x in read(ROOT/'inputs.json') if x['source']])
        value=dict(frozen_at=now(),entity=read(ROOT/'entity_frozen.json'),rrf=r,target_controls=target_controls(),code=codehash())
        if (ROOT/'frozen.json').exists():assert read(ROOT/'frozen.json')==value
        else:dump(ROOT/'frozen.json',value,exclusive=True)
        emit('all_choices_frozen',weights=r['weights'],sha256=sha(ROOT/'frozen.json'))
    elif step=='formal':formal()
    elif step=='report':
        from analyze import main as report
        report()
    else:raise ValueError(step)

if __name__=='__main__':main()
