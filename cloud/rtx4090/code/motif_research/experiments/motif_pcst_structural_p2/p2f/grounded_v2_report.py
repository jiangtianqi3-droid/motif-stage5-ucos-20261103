"""Metrics and fact-cluster paired bootstrap for the two Grounded-PCST versions."""
from collections import defaultdict

import numpy as np

from p2f.common import atomic, dump, identity, verify, write_csv


VERSIONS = ('v1','v2')
METRICS = ('baseline_mrr','recovery','delta_suff','delta_comp','net_comp','gold_path_recall',
           'overlap10','spearman10','actual_facts','full_budget_rate','retrieval_ms')
PAIRED = ('recovery','delta_suff','net_comp')


def average(values):
    valid = [v for v in values if v is not None]
    return float(np.mean(valid)) if valid else None


def summarize(records, version):
    metrics = [r[f'metrics_{version}'] for r in records]
    base = average([r['full']['rr'] for r in records])
    row = dict(baseline_mrr=base,recovery=average([m['sufficiency']['rr'] for m in metrics])/base)
    for key in ('delta_suff','delta_comp','net_comp','gold_path_recall','actual_facts','retrieval_ms'):
        row[key] = average([m[key] for m in metrics])
    for key in ('overlap10','spearman10'):
        row[key] = average([m['sufficiency'][key] for m in metrics])
    row['full_budget_rate'] = average([m['actual_facts']==32 for m in metrics])
    if version=='v1':
        row['historical_net_comp'] = average([m['historical_net_comp'] for m in metrics])
    return row


def bootstrap(graph, records, cfg):
    clusters = defaultdict(list)
    for r in records:
        v1,v2 = (r[f'metrics_{v}'] for v in VERSIONS)
        clusters[r['fact_index']].append((r['direction'],r['full']['rr'],
            v2['sufficiency']['rr']-v1['sufficiency']['rr'], v2['delta_suff']-v1['delta_suff'], v2['net_comp']-v1['net_comp']))
    verify(all(sorted(r[0] for r in rows)==[0,1] for rows in clusters.values()), 'incomplete paired fact cluster')
    values = np.array([np.mean([r[1:] for r in rows],axis=0) for _,rows in sorted(clusters.items())])
    rng = np.random.default_rng(int(identity([cfg['seed'],graph,'grounded-v2-bootstrap'])[:16],16))
    draws = rng.integers(len(values), size=(cfg['bootstrap'],len(values)))
    sampled = values[draws].mean(axis=1)
    return dict(recovery=sampled[:,1]/sampled[:,0],delta_suff=sampled[:,2],net_comp=sampled[:,3])


def table(rows, columns):
    def fmt(value):
        if value is None:
            return 'NA'
        if isinstance(value,float):
            return f'{value:.5f}'
        return str(value)
    return '\n'.join(['|'+'|'.join(columns)+'|','|'+'|'.join('---' for _ in columns)+'|'] +
                     ['|'+'|'.join(fmt(row.get(c)) for c in columns)+'|' for row in rows])


def write_report(out, data, cfg, mode, finish):
    points = {g:{v:summarize(records,v) for v in VERSIONS} for g,records in data.items()}
    boots = {g:bootstrap(g,records,cfg) for g,records in data.items()}
    points['MACRO'] = {v:{k:average([points[g][v][k] for g in data]) for k in points[next(iter(data))][v]} for v in VERSIONS}
    boots['MACRO'] = {k:np.mean([boots[g][k] for g in data],axis=0) for k in PAIRED}
    main = [dict(dataset=g,method=f'Grounded-PCST-{v}@32',**points[g][v]) for g in points for v in VERSIONS]
    paired = []
    for g in points:
        for key in PAIRED:
            lo,hi = np.quantile(boots[g][key],[.025,.975])
            paired.append(dict(dataset=g,metric=key,difference=points[g]['v2'][key]-points[g]['v1'][key],
                          ci95_low=float(lo),ci95_high=float(hi)))
    diagnostics = []
    for graph, records in data.items():
        row = dict(dataset=graph,rank_slots=sum(r['rank_9_16']['v2']['eligible'] for r in records))
        for v in VERSIONS:
            for field in ('focus','selected','selected_with_path'):
                row[f'{v}_{field}_rate'] = sum(r['rank_9_16'][v][field] for r in records)/max(1,row['rank_slots'])
            row[f'{v}_actual_facts'] = points[graph][v]['actual_facts']
        row['delta_facts'] = row['v2_actual_facts']-row['v1_actual_facts']
        row['delta_budget_utilization'] = row['delta_facts']/32
        diagnostics.append(row)
    for name,rows in [('main_table.csv',main),('paired_bootstrap.csv',paired),('rank_9_16_diagnostics.csv',diagnostics)]:
        write_csv(out/name,rows)
    dump(out/'summary.json',dict(mode=mode,queries=sum(map(len,data.values())),main=main,paired=paired,diagnostics=diagnostics,**finish))

    def fmt_ci(graph,key):
        row = next(r for r in paired if r['dataset']==graph and r['metric']==key)
        return f"{row['difference']:+.5f}（95% CI [{row['ci95_low']:+.5f}, {row['ci95_high']:+.5f}]）"

    nell = next(r for r in diagnostics if r['dataset']=='NELLInductive_v1')
    ingram = next(r for r in diagnostics if r['dataset']=='FBIngram_25')
    lines = ['# Grounded-PCST-v2 验收报告','',
        f"本轮模式为 `{mode}`。四图共 {sum(map(len,data.values()))} 条，按 v1 清单逐条配对。只运行 v2 的 32 边检索和反事实传播。LLM API 调用为 0。",'',
        '## 表 1 · 32 边预算下的修复前后指标','',
        table(main,['dataset','method',*METRICS,'historical_net_comp']),'',
        '`net_comp` 对两版都使用同一份缓存 `Local-Rand@32` 的删除 RR。它来自 Pilot 的历史局部匹配流程，匹配对象为当时的 Direct-Path，复用后两版的边数和跳数配额仍可能不同。`historical_net_comp` 保留 v1 对自身匹配随机删边的原值。`retrieval_ms` 为各自原始测量，v1 包含局部图构建，v2 从缓存局部图开始并单独计时，差值不用于速度归因。','',
        '## 表 2 · v2 − v1 配对差异','',
        table(paired,['dataset','metric','difference','ci95_low','ci95_high']),'',
        '每图对原始测试事实簇重采样 2,000 次，正反方向一起抽取。每次重算恢复率分母，四图等权合成宏平均。`delta_suff` 为损失，负值有利。','',
        '## 表 3 · 第 9–16 名与预算利用率','',
        table(diagnostics,['dataset','rank_slots','v1_focus_rate','v2_focus_rate','v1_selected_rate','v2_selected_rate',
                           'v1_selected_with_path_rate','v2_selected_with_path_rate','v1_actual_facts','v2_actual_facts','delta_facts','delta_budget_utilization']),'',
        '分母为观测事实过滤后的所有第 9–16 名槽位。`selected` 指候选作为至少一条所选事实的端点，`selected_with_path` 要求在缓存局部有向边中保留从查询头出发的完整路径。预算利用率按真实事实数除以 32。','',
        '## 结论','',
        f"四图宏平均恢复率差 {fmt_ci('MACRO','recovery')}，净必要性差 {fmt_ci('MACRO','net_comp')}。",'',
        f"NELL 每查询保留事实从 {nell['v1_actual_facts']:.2f} 变为 {nell['v2_actual_facts']:.2f}（{nell['delta_facts']:+.2f}），预算利用率变化 {100*nell['delta_budget_utilization']:+.2f} 个百分点。FBIngram_25 恢复率差 {fmt_ci('FBIngram_25','recovery')}，净必要性差 {fmt_ci('FBIngram_25','net_comp')}。",'',
        '本轮将三项修复一起验收。第 9–16 名的覆盖统计可直接验证候选池变化，预测指标差异体现三项调整的联合效果。', '']
    atomic(out/f'report_grounded_pcst_v2_{mode}.md','\n'.join(lines))
