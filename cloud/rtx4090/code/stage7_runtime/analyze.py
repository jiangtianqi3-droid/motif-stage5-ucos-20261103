"""Fact-paired inference, endpoint ratios and report from immutable rankings."""
import itertools,time
import numpy as np
from s7util import *

METRICS=['mrr','hits_at_1','hits_at_3','hits_at_10']
MAIN=['B0','B1','B2','Dstar','B1+Dstar','B2+Dstar','Dual-Ensemble']

def observations(ranks):
    r=np.asarray(ranks,dtype=np.float64)
    return np.stack([1/r,r<=1,r<=3,r<=10],axis=-1)

def fact_boot(values,mask,seed,reps=5000):
    """values N,2,M,4. Resample eligible facts; selected directions stay bound."""
    keep=mask.any(1);mask=mask[keep];values=values[keep]
    numerator=(values*mask[:,:,None,None]).sum(1).reshape(len(values),-1)
    denominator=mask.sum(1).astype(float)
    assert len(values)>0
    point=numerator.sum(0)/denominator.sum();dist=np.empty((reps,numerator.shape[1]),float)
    rng=np.random.default_rng(seed);n=len(values)
    for at in range(0,reps,64):
        count=min(64,reps-at);ix=rng.integers(0,n,size=(count,n))
        offset=ix+np.arange(count)[:,None]*n
        weights=np.bincount(offset.ravel(),minlength=count*n).reshape(count,n).astype(float)
        dist[at:at+count]=(weights@numerator)/(weights@denominator)[:,None]
    return point.reshape(values.shape[2:]),dist.reshape(reps,*values.shape[2:])

def grouped_values(rec,methods):
    key=rec['key'];base=load(artifact(key,'B0'));q=base['triples'];allv=[];seedmetrics=[]
    for m in methods:
        if m in ['B1','B2','B1+Dstar','B2+Dstar']:
            family=m.split('+')[0];suffix='+Dstar' if '+' in m else ''
            zs=[load(artifact(key,family+'_s'+str(s)+suffix)) for s in SEEDS]
            for s,z in zip(SEEDS,zs):seedmetrics.append(dict(key=key,group=rec['group'],method=m,seed=s,**metric(z['ranks'])))
        else:zs=[load(artifact(key,m))]
        assert all(np.array_equal(z['triples'],q) for z in zs)
        allv.append(np.mean([observations(z['ranks']) for z in zs],axis=0))
    return np.stack(allv,axis=2),base,seedmetrics

def mdtable(rows,columns):
    out=['| '+' | '.join(label for key,label in columns)+' |','|'+'|'.join(['---']*len(columns))+'|']
    for r in rows:
        cells=[]
        for key,label in columns:
            v=r.get(key)
            cells.append('NA' if v is None else (f'{v:.6f}' if isinstance(v,(float,np.floating)) else str(v)))
        out.append('| '+' | '.join(cells)+' |')
    return '\n'.join(out)

def verify(methods,records):
    from common import CKPT
    assert sha(CKPT)==read(ROOT/'results/official_checkpoint_audit.json')['expected_stage6_sha256']
    protected=read(ROOT/'protected_inputs.json');changed=[p for p,h in protected.items() if sha(p)!=h]
    assert not changed,changed
    run=read(ROOT/'frozen.json');assert run['code']==codehash()
    new_records=0;feature_records=0;anchor_errors=[]
    for p in (ROOT/'evaluation').rglob('*.json'):
        meta=read(p);assert sha(p.with_suffix('.npz'))==meta['npz_sha256'];new_records+=1
        if 'feature_sha256' in meta:
            assert sha(p.with_suffix('.rrf.npy'))==meta['feature_sha256'];feature_records+=1
        if meta.get('config',{}).get('anchor') and 'stats' in meta:
            anchor_errors.append(abs(meta['stats']['effective_edge_mean']-1.))
    assert not anchor_errors or max(anchor_errors)<1e-6
    audit=[];metadata=[];freeze_time=run['frozen_at']
    for rec in records:
        key=rec['key'];base=load(artifact(key,'B0'));old=load(S6/'evaluation/P0'/(key+'__B0.npz'))
        assert np.array_equal(base['triples'],old['triples'])
        assert np.array_equal(base['degree'],old['degree'])
        for family,seeds in [('B0',[1024]),('B1',SEEDS),('B2',SEEDS)]:
            for seed in seeds:
                name=family if family=='B0' else family+'_s'+str(seed)
                new=load(artifact(key,name))
                legacy=old if family=='B0' else load(HISTORY/'evaluation'/(key+'__'+name+'.npz'))
                assert np.array_equal(new['triples'],legacy['triples'])
                delta=float((1/new['ranks']-1/legacy['ranks']).mean())
                audit.append(dict(key=key,method=name,changed_directions=int((new['ranks']!=legacy['ranks']).sum()),directions=int(new['ranks'].size),delta_mrr=delta))
        for p in (ROOT/'evaluation'/key).glob('*.json'):
            meta=read(p)
            if 'parameter_sha256_before' in meta:
                assert meta['parameter_sha256_before']==meta['parameter_sha256_after']
                assert meta['completed_at']>freeze_time,'Target inference preceded freeze'
                assert sha(p.with_suffix('.npz'))==meta['npz_sha256']
                metadata.append(dict(key=key,method=p.stem,seconds=meta['seconds'],batch=meta['batch'],peak_allocated=meta['peak_allocated'],**meta['stats']))
        for m in methods:
            if m in ['B1','B2','B1+Dstar','B2+Dstar']:continue
            z=load(artifact(key,m));assert (z['ranks']>=1).all() and (z['ranks']<=rec['nodes']).all()
            assert np.array_equal(z['triples'],base['triples'])
    csvout(ROOT/'results/baseline_reproducibility.csv',audit)
    csvout(ROOT/'results/execution_and_scale.csv',metadata)
    # Recompute source selection from raw ranks instead of trusting JSON metric fields.
    from experiment import grid,query_configs,choose
    sources=[r for r in read(ROOT/'inputs.json') if r['source']]
    table=[]
    for cfg in grid()+query_configs():
        scores=[float((1/load(artifact(r['key'],tag(cfg)))['ranks']).mean()) for r in sources]
        table.append(dict(config=cfg,macro_mrr=float(np.mean(scores)),method=tag(cfg)))
    selected=choose(table);assert selected==read(ROOT/'entity_frozen.json')['Dstar']
    static=read(ROOT/'results/static_selection.json')
    for chosen in static['families'].values():
        actual=next(r for r in table if r['config']==chosen['config'])
        assert abs(actual['macro_mrr']-chosen['macro_mrr'])<1e-14
    # RRF optimum from stored validation rank grids, all 70 candidates retained.
    from fusion import weight_grid
    weights=weight_grid()
    scores=np.mean([[(1/rank).mean() for rank in load(ROOT/'results'/('source_rrf_'+r['key']+'.npz'))['ranks']] for r in sources],axis=0)
    ix=min(np.flatnonzero(scores>=scores.max()-1e-12),key=lambda i:(int((weights[i]>0).sum()),tuple(weights[i])))
    assert weights[ix].tolist()==run['rrf']['weights']
    result=dict(passed=True,checked_at=now(),protected_files=len(protected),changed_old_files=changed,
                target_graphs=len(records),methods=len(methods),verified_parameter_records=len(metadata),training_steps=0,
                source_selection_recomputed=True,RRF_selection_recomputed=True,bootstrap_replicates=5000,
                official_checkpoint_verified=True,statistical_unit_test=read(ROOT/'results/statistical_unit_test.json'),
                verified_new_rank_records=new_records,verified_full_candidate_feature_records=feature_records,
                max_production_anchor_mean_error=max(anchor_errors) if anchor_errors else 0.,
                B0_changed_directions=sum(r['changed_directions'] for r in audit if r['method']=='B0'),
                B1_B2_changed_directions=sum(r['changed_directions'] for r in audit if r['method']!='B0'),
                operator_tests=read(ROOT/'results/operator_tests.json'),frozen_sha256=sha(ROOT/'frozen.json'))
    dump(ROOT/'results/verification.json',result)
    return result

def report(macros,pairs,endpoints,graphrows,source,verification):
    f=read(ROOT/'frozen.json');sel=f['entity']['Dstar'];rrf=f['rrf'];parts=['# 新阶段七实验报告','',
        '## 1. 主要发现','',
        f"三源验证集选出的 D* 为 `{json.dumps(sel['config'],ensure_ascii=False,sort_keys=True)}`，源宏 MRR={sel['macro_mrr']:.6f}。双阶段 RRF 的五项权重 `{rrf['pools']}` 为 `{rrf['weights']}`。所有参数均在目标图非零评估前冻结。",'']
    for group in ['locked','historical','external']:
        entries={r['method']:r for r in macros if r['group']==group}
        s=[]
        for method,base in [('Dstar','B0'),('B1+Dstar','B1'),('B2+Dstar','B2'),('Dual-Ensemble','B2')]:
            row=next(r for r in pairs if r['key']=='macro' and r['group']==group and r['method']==method and r['baseline']==base and r['metric']=='mrr')
            s.append(f"{method}−{base}={row['delta']:+.6f} [{row['ci_low']:+.6f}, {row['ci_high']:+.6f}]")
        parts.append(f"- **{group}**："+'；'.join(s)+'。')
    if rrf['weights'][3]+rrf['weights'][4]==0:
        parts+=['','源选融合对两个新增实体校准池的权重均为 0；因此即使融合取得提升，也不能将其归因于新增实体校准分支。']
    parts+=['','以上区间是固定图集、检查点与已选配置条件下的查询抽样区间。11 图均有历史暴露；源验证集参与选模，无独立源确认；多重比较未校正。区间不覆盖图谱总体、训练随机性或执行数值波动。','',
        '![双阶段合体宏 MRR](results/main_comparison.png)','',
        '## 2. 协议与实现口径','',
        '沿用 P0：fb15k237_train、wn18rr_train、codex_medium_train 各 512 条固定验证事实，双方向、全部实体候选、严格 filtered 与悲观并列排名。只按三源等权宏 MRR 选模；目标观测图只提供度数及全边均值，不使用目标标签选参。神经网络训练与目标适配均为 0 次。源批量固定 4，目标批量固定 16；任何显存失败会停止，未按结果改变批量。','',
        '新算子的 d 为显式逆边增强图入度，等于原始事实总关联度，重复边按重数计。原阶段六 D2 实际使用增强总度 d_total=入度+出度、两端各 γ/2；本报告保留 D2/D2-L5 的原定义。D2-Formula 另按本次公式两端各 γ 实现。D-Sender、D-Asym 使用新增算子的 d；固定指数对照另列。原始未锚定 Sender-matched 与旧 D2 还存在 d_total=2d 的常数差，严格方向解释优先使用 MA 对照并结合 U-D2-Mean。MA-D2(γ=.5) 与 MA-D2-Formula(γ=.25) 在逆边配对图上数学等价，浮点执行仍可能有舍入差异，不能视为两个独立机制。','',
        'Triton 实际接收端为存储边第 0 行、发送端为第 1 行；关系标签保持原语义。均值锚定 MA 在完整当前观察边（含逆边与重复边）计算一次，除以全图均值；不是按批次、查询或入射组归一化。全图平均边权为 1 不保证每个节点的消息幅值不变。所有干预只修改边消息，Boundary、线性投影、LayerNorm、激活、快捷连接和评分 MLP 保留。','',
        'D-Asym 的 γ₂=0 与对应 D-Sender 完全相同，直接复用 γ₁=.5/.75 的发送端评估，并纳入 D-Asym 家族选优；γ₂=.15 则单独前向。动态门控从原生 negative_sample_to_tail 之后的真实查询起点读取度数，头预测使用原事实尾实体。log(1+d) 的均值与总体标准差覆盖全体观察节点。先在源端选择结构算子，再搜索 αmax∈{.3,.5}、τ∈{0,.5,1}、κ∈{2,5} 与硬阈值，共 18 个门控配置；源优 D-Query 和全局最优 D* 分别冻结。低度数 sigmoid 门控只是趋近于零，硬阈值版本才在阈值以下精确为零。','',
        'B1/B2 恢复阶段四真实三种子检查点及 Fdim=1 PMI 门控，完整实体评分分支也按原检查点加载；未用 T-4D 或 B1-short 替代。D* 完整配置跨三个骨干与所有训练种子直接迁移，不为各骨干或目标重选。B1/B2 主指标是三个固定种子逐查询指标平均，非挑选最优种子。','',
        'RRF 先把每个组件的未过滤全候选分数转成悲观并列排名，再计算 1/(60+rank)。B1、B2、B2+D* 各用三种子的倒数排名等权池；其余两项单模型。五项非负权重在步长 .25 的完整 70 点单纯形上只用源集选定；最终融合后才用 filtered mask 评测。组件候选排名不预先使用真值过滤，避免按答案改变融合特征。','',
        '## 3. 尺度与方向拆解','',
        '表中无后缀为各家族独立源选结果，MA 为全边均值锚定。B0 是各家族可选项，选为零干预时仍保留该家族标签。legacy/matched 为固定参数机制对照：原 D2 的 α=.4、γ=.5，D2-L5 只改最后一层；D-Sender-matched 匹配有效发送指数=.25，strong-matched 发送指数=.5。U-D2-Mean 用原 D2 当图实际边均值作常数且 α=.4，提供与原 D2 完全相同的全局均值。U-Scale 则独立搜索指定五个有效常数 c，以 α=1 表示直接边消息缩放；其 MA 版本 c/mean(c)=1，与 B0 等价，复用精确基线。','',
        mdtable(source,[('method','方法'),('source_mrr','源宏 MRR'),('locked','locked'),('historical','historical'),('external','external')]),'']
    parts+=['原始未锚定 D2 与 U-D2-Mean 共享边权均值；MA-D2 在同 α、γ 下仅消除全局均值因子。由于六层传播、Boundary、LayerNorm 与残差均为非线性系统，不能把两个 MRR 差值相除当作可识别的“收益因果占比”。以下给出直接数值差，避免把尺度作用写成已证明的唯一路径。','']
    for group in ['locked','historical','external']:
        m={r['method']:r['mrr'] for r in macros if r['group']==group}
        pair=next(r for r in pairs if r['key']=='macro' and r['group']==group and r['method']=='D2-legacy' and r['baseline']=='U-D2-Mean' and r['metric']=='mrr')
        parts.append(f"- {group}：原 D2 ΔB0={m['D2-legacy']-m['B0']:+.6f}；匹配均匀缩放 ΔB0={m['U-D2-Mean']-m['B0']:+.6f}；D2 减匹配均匀={pair['delta']:+.6f} [{pair['ci_low']:+.6f}, {pair['ci_high']:+.6f}]；同参 D2-MA ΔB0={m['D2-legacy-MA']-m['B0']:+.6f}。")
    focus=['D2-legacy','D-Sender-matched','D-Sender-matched-MA','D-Sender','D-Sender-MA','D2-L5-matched','D2-L5-matched-MA','D2-L5','D2-L5-MA','D-Query']
    e=[dict(r,interval=f"{r['delta_mrr']:+.6f} [{r['ci_low']:+.6f}, {r['ci_high']:+.6f}]") for r in endpoints if r['key']=='macro' and r['method'] in focus and r['entity_group'] in ['source_endpoint_high','answer_endpoint_high']]
    parts+=['','## 4. 端点角色分层：高源端与高答案端','',
        '与阶段六 entity_endpoint_stratified_metrics.csv 同口径：在每图所有观察节点上取增强入度 P90，degree≥P90 且 degree>0 为高连接节点；每个方向分别按查询起点、正确答案划分。二者可能重叠。Bootstrap 以原始事实为簇，保持该事实所有获选方向绑定，以重采样后的获选方向总数为分母，再等权平均图级结果。','',
        '![历史六图端点机制比较](results/endpoint_mechanism.png)','',
        mdtable(e,[('group','图组'),('method','方法'),('entity_group','端点分组'),('interval','ΔMRR [95% CI]')]),'']
    for group in ['locked','historical','external']:
        for method in ['D-Sender-matched','D2-L5-matched','D-Query']:
            row=next(r for r in endpoints if r['key']=='macro' and r['group']==group and r['method']==method and r['entity_group']=='answer_endpoint_high')
            conclusion='仍存在区间全负的退化' if row['ci_high']<0 else ('本轮区间全正' if row['ci_low']>0 else '区间跨零，未证明稳定消除退化')
            parts.append(f"- {group} 的 {method} 高答案端：{conclusion}（Δ={row['delta_mrr']:+.6f}）。")
    parts+=['','末层恢复 Sum 只保护第六层直接聚合；前五层已经改变节点状态，因此“末层豁免”不构成最终答案路径证据全程无损的保证。上述分层结果是预定干预的条件效应描述，未直接标注路径相关性，不能单独证明噪声的语义来源。','',
        '## 5. 双阶段合体主实验','',
        '每个数值括号为 5000 次事实配对 Bootstrap 的 95% percentile 区间。图组内先分别重采样事实，再等权宏平均；头尾方向与固定三种子先在事实内绑定。绝对指标区间和相对 B0/B1/B2 的配对差值均完整保存。','']
    for group in ['locked','historical','external']:
        rows=[]
        for m in MAIN:
            r=next(x for x in macros if x['group']==group and x['method']==m)
            rows.append(dict(method=m,**{k:f"{r[k]:.6f} [{r[k+'_ci_low']:.6f}, {r[k+'_ci_high']:.6f}]" for k in METRICS}))
        parts+=['### '+group,'',mdtable(rows,[('method','方法')]+[(k,k) for k in METRICS]),'']
    interaction=[]
    for group in ['locked','historical','external']:
        for base in ['B1','B2']:
            r=next(x for x in pairs if x['key']=='macro' and x['group']==group and x['method']==base+'+Dstar' and x['baseline']=='interaction' and x['metric']=='mrr')
            interaction.append(dict(group=group,backbone=base,interaction=f"{r['delta']:+.6f} [{r['ci_low']:+.6f}, {r['ci_high']:+.6f}]"))
    parts+=['相加交互量定义为 `(Bk+D*−Bk)−(B0+D*−B0)`。正值表示该骨干上实体校准收益大于 B0；区间跨零不能证明存在超加性交互。即使两部分均正，也只支持本轮可叠加性，不能宣称机制正交已被唯一识别。','',
        mdtable(interaction,[('group','图组'),('backbone','骨干'),('interaction','交互 ΔMRR [95% CI]')]),'',
        '## 6. 复现、数值回归与局限','',
        f"旧文件保护核验 {verification['protected_files']} 项，改变 0 项；本阶段训练 0 步。原生同批量 B0 与阶段六比较，变化方向数 {verification['B0_changed_directions']}；B1/B2 与阶段四历史排名合计变化方向数 {verification['B1_B2_changed_directions']}。实际逐图差异见 [baseline_reproducibility.csv](results/baseline_reproducibility.csv)，所有本轮合体比较使用本轮同环境基线。",'',
        '发送/接收方向、非对称小图、重复与多关系边、空边/零度、实际 Triton 与逐边参考、锚定均值、原 D2 等价、α=0 和末层原路径回退、RRF 并列排名均已核验。固定三个训练种子不是三个新的实体校准训练；Bootstrap 不把训练种子当独立查询扩大样本量。','',
        '本研究仍受三源反复选参、有限静态网格与 .25 步长融合搜索限制。三源选择分数具有选择乐观偏差；目标组存在家族来源共享；目标观测结构可以使用，但不能称完全不接触目标图。全图均值锚定可能使低发送度边权大于 1，可能放大低度路径；去掉接收端因子也不保证答案端永不退化。所有负结果与零回退配置均保留。','',
        '## 7. 文件索引','',
        '- [源静态完整网格](results/source_static_grid.csv)、[源查询门控完整网格](results/source_query_grid.csv)、[源 RRF 70 点网格](results/source_rrf_grid.csv)。',
        '- [尺度与方向拆解](results/scale_direction_summary.csv)、[逐图全指标](results/graph_metrics.csv)、[三种子逐图指标](results/seed_metrics.csv)。',
        '- [端点逐图分层](results/entity_endpoint_stratified_metrics.csv)、[端点宏平均区间](results/entity_endpoint_macro_bootstrap.csv)、[端点阈值审计](results/endpoint_audit.json)。',
        '- [主实验宏指标及区间](results/macro_metrics.csv)、[全部配对差值及区间](results/paired_bootstrap.csv)、[CSV 对应 JSON 总表](results/summary.json)。',
        '- [不可覆盖选择](frozen.json)、[协议](protocol.json)、[真实模型检查点清单](model_manifest.json)、[完整性核验](results/verification.json)、[执行尺度与显存](results/execution_and_scale.csv)。',
        '- evaluation 保存原始双方向排名与三元组；*.rrf.npy 保存全候选倒数排名特征。README 记录完整复现顺序。','']
    (ROOT/'report.md').write_text('\n'.join(parts),encoding='utf-8')

def main():
    started=time.perf_counter();f=read(ROOT/'frozen.json');records=[r for r in read(ROOT/'inputs.json') if not r['source']]
    controls=list(f['target_controls']);methods=list(dict.fromkeys(MAIN+controls))
    verification=verify(methods,records)
    graphs=[];seeds=[];pairs=[];endrows=[];macros=[];audit=[];distributions={};points={}
    for gi,rec in enumerate(records):
        values,base,sm=grouped_values(rec,methods);seeds+=sm
        q=base['triples'];deg=base['degree'];cut=float(np.quantile(deg,.9));nodes=(deg>=cut)&(deg>0)
        src=np.stack([q[:,0],q[:,1]],1);ans=src[:,::-1]
        masks=dict(all=np.ones(src.shape,bool),source_endpoint_high=nodes[src],answer_endpoint_high=nodes[ans],neither_endpoint_high=~(nodes[src]|nodes[ans]))
        audit.append(dict(key=rec['key'],cutoff=cut,high_nodes=int(nodes.sum()),nodes=len(deg),groups={k:dict(facts=int(v.any(1).sum()),directions=int(v.sum())) for k,v in masks.items()}))
        for si,(label,mask) in enumerate(masks.items()):
            if not mask.any():continue
            point,dist=fact_boot(values,mask,20261106+gi*10000+si*100)
            points[(rec['key'],label)]=point;distributions[(rec['key'],label)]=dist
            if label=='all':
                for mi,m in enumerate(methods):
                    row=dict(key=rec['key'],group=rec['group'],method=m,queries=len(q))
                    for ki,k in enumerate(METRICS):row.update({k:float(point[mi,ki]),k+'_ci_low':float(np.quantile(dist[:,mi,ki],.025)),k+'_ci_high':float(np.quantile(dist[:,mi,ki],.975))})
                    graphs.append(row)
            else:
                bi=methods.index('B0')
                for mi,m in enumerate(methods):
                    delta=dist[:,mi,0]-dist[:,bi,0];di=methods.index('D2-legacy');vsd2=dist[:,mi,0]-dist[:,di,0]
                    endrows.append(dict(key=rec['key'],group=rec['group'],method=m,entity_group=label,degree_threshold=cut,facts=int(mask.any(1).sum()),directions=int(mask.sum()),baseline_mrr=float(point[bi,0]),method_mrr=float(point[mi,0]),delta_mrr=float(point[mi,0]-point[bi,0]),ci_low=float(np.quantile(delta,.025)),ci_high=float(np.quantile(delta,.975)),delta_vs_legacy_D2=float(point[mi,0]-point[di,0]),ci_vs_D2_low=float(np.quantile(vsd2,.025)),ci_vs_D2_high=float(np.quantile(vsd2,.975)),bootstrap_replicates=5000))
        emit('statistics_complete',key=rec['key'],methods=len(methods))
    for group in ['locked','historical','external']:
        rr=[r for r in records if r['group']==group]
        for label in ['all','source_endpoint_high','answer_endpoint_high','neither_endpoint_high']:
            valid=[r for r in rr if (r['key'],label) in points]
            if not valid:continue
            pt=np.mean([points[(r['key'],label)] for r in valid],0)
            ds=np.mean([distributions[(r['key'],label)] for r in valid],0)
            for mi,m in enumerate(methods):
                if label=='all':
                    row=dict(group=group,method=m,graphs=len(valid))
                    for ki,k in enumerate(METRICS):row.update({k:float(pt[mi,ki]),k+'_ci_low':float(np.quantile(ds[:,mi,ki],.025)),k+'_ci_high':float(np.quantile(ds[:,mi,ki],.975))})
                    macros.append(row)
                    for bm in ['B0','B1','B2','U-D2-Mean','D2-legacy']:
                        bi=methods.index(bm)
                        for ki,k in enumerate(METRICS):
                            delta=ds[:,mi,ki]-ds[:,bi,ki]
                            pairs.append(dict(key='macro',group=group,method=m,baseline=bm,metric=k,delta=float(pt[mi,ki]-pt[bi,ki]),ci_low=float(np.quantile(delta,.025)),ci_high=float(np.quantile(delta,.975)),bootstrap_replicates=5000))
                else:
                    bi=methods.index('B0');delta=ds[:,mi,0]-ds[:,bi,0];di=methods.index('D2-legacy');vsd2=ds[:,mi,0]-ds[:,di,0]
                    endrows.append(dict(key='macro',group=group,method=m,entity_group=label,graphs=len(valid),baseline_mrr=float(pt[bi,0]),method_mrr=float(pt[mi,0]),delta_mrr=float(pt[mi,0]-pt[bi,0]),ci_low=float(np.quantile(delta,.025)),ci_high=float(np.quantile(delta,.975)),delta_vs_legacy_D2=float(pt[mi,0]-pt[di,0]),ci_vs_D2_low=float(np.quantile(vsd2,.025)),ci_vs_D2_high=float(np.quantile(vsd2,.975)),bootstrap_replicates=5000))
            if label=='all':
                for family in ['B1','B2']:
                    a,b,c,d=[methods.index(m) for m in [family+'+Dstar',family,'Dstar','B0']]
                    delta=ds[:,a,0]-ds[:,b,0]-ds[:,c,0]+ds[:,d,0]
                    pairs.append(dict(key='macro',group=group,method=family+'+Dstar',baseline='interaction',metric='mrr',delta=float(pt[a,0]-pt[b,0]-pt[c,0]+pt[d,0]),ci_low=float(np.quantile(delta,.025)),ci_high=float(np.quantile(delta,.975)),bootstrap_replicates=5000))
    # Per-graph paired CIs, using the exact same resample as absolute metrics.
    for rec in records:
        pt=points[(rec['key'],'all')];ds=distributions[(rec['key'],'all')]
        for mi,m in enumerate(methods):
            for bm in ['B0','B1','B2','U-D2-Mean','D2-legacy']:
                bi=methods.index(bm)
                for ki,k in enumerate(METRICS):
                    delta=ds[:,mi,ki]-ds[:,bi,ki]
                    pairs.append(dict(key=rec['key'],group=rec['group'],method=m,baseline=bm,metric=k,delta=float(pt[mi,ki]-pt[bi,ki]),ci_low=float(np.quantile(delta,.025)),ci_high=float(np.quantile(delta,.975)),bootstrap_replicates=5000))
    source=[]
    for m in controls:
        vals=[metric(load(artifact(r['key'],m))['ranks'])['mrr'] for r in read(ROOT/'inputs.json') if r['source']]
        source.append(dict(method=m,source_mrr=float(np.mean(vals)),**{g:next(r['mrr'] for r in macros if r['group']==g and r['method']==m) for g in ['locked','historical','external']}))
    csvout(ROOT/'results/graph_metrics.csv',graphs);csvout(ROOT/'results/seed_metrics.csv',seeds)
    csvout(ROOT/'results/macro_metrics.csv',macros);csvout(ROOT/'results/paired_bootstrap.csv',pairs)
    csvout(ROOT/'results/entity_endpoint_stratified_metrics.csv',[r for r in endrows if r['key']!='macro'])
    csvout(ROOT/'results/entity_endpoint_macro_bootstrap.csv',[r for r in endrows if r['key']=='macro'])
    csvout(ROOT/'results/scale_direction_summary.csv',source);dump(ROOT/'results/endpoint_audit.json',audit)
    summary=dict(macro=macros,paired_bootstrap=pairs,graph_metrics=graphs,seed_metrics=seeds,endpoint=endrows,scale_direction=source,verification=verification,selection=f,statistical_seconds=time.perf_counter()-started)
    dump(ROOT/'results/summary.json',summary)
    report(macros,pairs,endrows,graphs,source,verification)
    dump(ROOT/'results/completion.json',dict(completed_at=now(),passed=True,report_sha256=sha(ROOT/'report.md'),summary_sha256=sha(ROOT/'results/summary.json')))
    emit('complete',seconds=time.perf_counter()-started)

if __name__=='__main__':main()
