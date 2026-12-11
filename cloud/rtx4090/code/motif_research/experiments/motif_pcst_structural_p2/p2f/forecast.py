"""Small-sample population estimates; never label unrun data as observations."""
import numpy as np
from p2f.common import ROOT,read,dump,write_csv


def ci(x): return np.quantile(x,[.025,.975]).tolist()


def pilot_forecast(directory,point,replicates,records,cfg,complete):
    expected=cfg['study']['queries_per_graph']
    ready=complete and set(records)==set(cfg['datasets']) and all(len(v)==expected for v in records.values())
    result=dict(status='pilot_complete' if ready else 'pilot_running',complete=ready,
        decision='小样本评测进行中，尚未形成四图预测',scope='small_sample_forecast',
        measured_queries=sum(len(v) for v in records.values()),planned_queries=expected*len(cfg['datasets']),
        original_full_queries=sum(cfg['datasets'].values()),auto_full=False,
        assumptions=['每图按固定随机种子成对抽样，样本能代表原 P1 查询池',
                     '置信区间只反映查询抽样不确定性，不代表跨图谱来源的泛化保证',
                     '区间跨零表示方向不确定，不能据此证明两方法等效'])
    if not ready:
        dump(directory/'forecast.json',result)
        return result
    populations=read(ROOT/'expected_p1_baselines.json')
    labels=sorted(set.intersection(*(set(v) for v in point.values())))
    projected=[]
    for graph in point:
        baseline=populations[graph]['mrr']
        for label in labels:
            row=point[graph][label]
            b=replicates[graph,label]
            projected.append(dict(dataset=graph,method=label,sample_queries=expected,
                target_queries=cfg['datasets'][graph],known_population_baseline_mrr=baseline,
                estimated_full_suff_mrr=row['mrr'],estimated_full_recovery=row['mrr']/baseline,
                estimated_full_recovery_ci95=ci(b['mrr']/baseline),
                estimated_full_delta_suff=baseline-row['mrr'],
                estimated_full_delta_suff_ci95=ci(baseline-b['mrr']),
                estimated_full_net_comp=row['net_comp'],estimated_full_net_comp_ci95=ci(b['net_comp']),
                evidence='sample_estimate_not_full_observation'))
    pairs=[]
    for left,right in [('Direct-Path@32','Grounded-PCST@32'),('Direct-Path@32','R3-Old-PCST@32'),('Grounded-PCST@32','R3-Old-PCST@32')]:
        for graph in list(point)+['MACRO']:
            graphs=list(point) if graph=='MACRO' else [graph]
            boot_rec=np.mean([(replicates[g,left]['mrr']-replicates[g,right]['mrr'])/populations[g]['mrr'] for g in graphs],axis=0)
            boot_net=np.mean([replicates[g,left]['net_comp']-replicates[g,right]['net_comp'] for g in graphs],axis=0)
            values=dict(recovery=(float(np.mean([(point[g][left]['mrr']-point[g][right]['mrr'])/populations[g]['mrr'] for g in graphs])),boot_rec),
                        net_comp=(float(np.mean([point[g][left]['net_comp']-point[g][right]['net_comp'] for g in graphs])),boot_net))
            for metric,(estimate,boot) in values.items():
                pairs.append(dict(dataset=graph,comparison=f'{left} - {right}',metric=metric,
                    estimated_full_difference=estimate,ci95=ci(boot),
                    bootstrap_fraction_positive=float(np.mean(boot>0)),
                    interpretation='bootstrap stability, not posterior win probability'))
    primary=[p for p in pairs if p['dataset']=='MACRO' and p['comparison']=='Direct-Path@32 - Grounded-PCST@32']
    if all(p['ci95'][0]>0 for p in primary):
        tendency='小样本预测倾向 Direct-Path：两项宏平均指标均领先'
    elif all(p['ci95'][1]<0 for p in primary):
        tendency='小样本预测倾向 Grounded-PCST：两项宏平均指标均领先'
    elif all(p['estimated_full_difference']>=0 for p in primary) and any(p['estimated_full_difference']>0 for p in primary):
        tendency='点估计偏向 Direct-Path，置信区间尚不足以确认稳定胜出'
    elif all(p['estimated_full_difference']<=0 for p in primary) and any(p['estimated_full_difference']<0 for p in primary):
        tendency='点估计偏向 Grounded-PCST，置信区间尚不足以确认稳定胜出'
    else:
        tendency='两项指标持平或方向不一致，暂不能可靠预测 PCST 存废'
    result.update(decision=tendency,macro_comparison=primary,
        reused_queries=sum('reused_from' in r for rr in records.values() for r in rr),
        evidence='四图每图50条的实测样本，用于估计总体；未声称完成2146条全量',
        uncertainty='不以小样本的不显著差异证明等效，不自动扩展为全量测试')
    dump(directory/'forecast.json',result)
    write_csv(directory/'forecast_population_estimates.csv',projected)
    write_csv(directory/'forecast_paired_differences.csv',pairs)
    return result
