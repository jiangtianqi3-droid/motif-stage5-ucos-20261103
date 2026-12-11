from collections import defaultdict
import numpy as np

from p2f.common import ROOT,read,dump,atomic,write_csv,identity


def interval(x):
    return np.quantile(x,[.025,.975]).tolist()


def bootstrap(records,label,cfg):
    """Fact-cluster paired bootstrap, including denominator uncertainty in Rec."""
    grouped = defaultdict(list)
    for rec in records:
        m = rec['methods'][label]
        grouped[rec['fact_index']].append([rec['full']['rr'],m['sufficiency']['rr'],m['delta_suff'],m['delta_comp'],m['net_comp']])
    x = np.array([np.mean(v,axis=0) for _,v in sorted(grouped.items())])
    graph = records[0]['query_id'].split(':')[0]
    rng = np.random.default_rng(int(identity([cfg['seed'],graph,'bootstrap'])[:16],16))
    values = []
    for at in range(0,cfg['bootstrap'],100):
        ids = rng.integers(0,len(x),(min(100,cfg['bootstrap']-at),len(x)))
        values.append(x[ids].mean(1))
    b = np.concatenate(values)
    return dict(recovery=b[:,1]/np.maximum(b[:,0],1e-15),delta_suff=b[:,2],delta_comp=b[:,3],net_comp=b[:,4],mrr=b[:,1])


def build(directory,cfg,complete=False,mode='full'):
    all_records = {}
    for graph in cfg['datasets']:
        paths = sorted((directory/graph/'queries').glob('*.json'))
        if paths:
            all_records[graph] = [read(p) for p in paths]
    rows,paired,replicates,point,perquery = [],[],{}, {}, []
    for graph,records in all_records.items():
        labels = sorted(set.intersection(*(set(r['methods']) for r in records)))
        base = np.mean([r['full']['rr'] for r in records])
        point[graph] = {}
        for label in labels:
            ms = [r['methods'][label] for r in records]
            boot = bootstrap(records,label,cfg)
            replicates[graph,label] = boot
            rec = np.mean([m['sufficiency']['rr'] for m in ms])/base
            row = dict(dataset=graph,method=label,queries=len(ms),baseline_mrr=float(base),
                mrr=float(np.mean([m['sufficiency']['rr'] for m in ms])),recovery=float(rec),
                delta_suff=float(np.mean([m['delta_suff'] for m in ms])),
                delta_comp=float(np.mean([m['delta_comp'] for m in ms])),net_comp=float(np.mean([m['net_comp'] for m in ms])),
                gold_path_recall=float(np.mean([m['gold_path_recall'] for m in ms if m['gold_path_recall'] is not None]))
                  if any(m['gold_path_recall'] is not None for m in ms) else None,
                gold_path_eligible=sum(m['gold_path_recall'] is not None for m in ms),
                overlap10=float(np.mean([m['sufficiency']['overlap10'] for m in ms])),
                spearman10=float(np.mean([m['sufficiency']['spearman10'] for m in ms])),
                compression=float(np.mean([m['compression'] for m in ms])),
                retrieval_ms=float(np.mean([m['retrieval_ms'] for m in ms])),
                actual_facts=float(np.mean([m['actual_facts'] for m in ms])),
                full_budget_rate=float(np.mean([m['actual_facts']==m['budget'] for m in ms])),
                **{key+'_ci95':interval(val) for key,val in boot.items()})
            point[graph][label] = row
            rows.append(row)
            for rec_record,m in zip(records,ms):
                perquery.append(dict(dataset=graph,query_id=rec_record['query_id'],method=label,
                    full_rr=rec_record['full']['rr'],suff_rr=m['sufficiency']['rr'],comp_rr=m['complement']['rr'],
                    delta_suff=m['delta_suff'],delta_comp=m['delta_comp'],net_comp=m['net_comp'],facts=m['actual_facts']))
    comparisons = [('Direct-Path@32','Grounded-PCST@32'),('Direct-Path@32','R3-Old-PCST@32'),
                   ('Grounded-PCST@32','R3-Old-PCST@32')]
    common_labels = set.intersection(*(set(v) for v in point.values())) if point else set()
    for label in sorted(common_labels):
        meanrow = dict(dataset='MACRO',method=label,queries=sum(len(v) for v in all_records.values()))
        for key in ('baseline_mrr','mrr','recovery','delta_suff','delta_comp','net_comp','overlap10','spearman10','compression','retrieval_ms','actual_facts','full_budget_rate'):
            meanrow[key] = float(np.mean([point[g][label][key] for g in point]))
        golds = [point[g][label]['gold_path_recall'] for g in point if point[g][label]['gold_path_recall'] is not None]
        meanrow['gold_path_recall'] = float(np.mean(golds)) if golds else None
        for key in ('recovery','delta_suff','net_comp'):
            meanrow[key+'_ci95'] = interval(np.mean([replicates[g,label][key] for g in point],axis=0))
        rows.append(meanrow)
    for a,b in comparisons:
        for graph in list(point)+(['MACRO'] if point else []):
            graphs = list(point) if graph=='MACRO' else [graph]
            if any(a not in point[g] or b not in point[g] for g in graphs):
                continue
            for metric in ('recovery','delta_suff','net_comp'):
                delta = float(np.mean([point[g][a][metric]-point[g][b][metric] for g in graphs]))
                boot = np.mean([replicates[g,a][metric]-replicates[g,b][metric] for g in graphs],axis=0)
                paired.append(dict(dataset=graph,comparison=f'{a} - {b}',metric=metric,difference=delta,ci95=interval(boot)))
    decision = dict(status='pending_full_run',decision='不能用冒烟或未完成数据裁决 PCST',complete=complete)
    if complete and mode=='full' and set(all_records)==set(cfg['datasets']) and all(len(all_records[g])==cfg['datasets'][g] for g in all_records):
        wins = {metric:[] for metric in ('recovery','net_comp')}
        for metric in wins:
            for g in point:
                ci = interval(replicates[g,'Grounded-PCST@32'][metric]-replicates[g,'Direct-Path@32'][metric])
                if ci[0]>0: wins[metric].append(g)
        comp = [p for p in paired if p['dataset']=='MACRO' and p['comparison']=='Direct-Path@32 - Grounded-PCST@32']
        retain = (len(set.intersection(*(set(v) for v in wins.values())))>=3 and
                  all(next(p for p in comp if p['metric']==k)['ci95'][1]<0 for k in wins))
        eligible = all((p['difference']>=0 or p['ci95'][0]<=0<=p['ci95'][1] or abs(p['difference'])<.005)
                       for p in comp if p['metric'] in wins)
        latency = np.mean([point[g]['Direct-Path@32']['retrieval_ms']-point[g]['Grounded-PCST@32']['retrieval_ms'] for g in point])
        decision = dict(status='complete',decision='保留 PCST' if retain else '砍掉 PCST，锁定 Direct-Path' if eligible and latency<0 else '证据未满足预注册存废门，保留未决结论',
                        grounded_significant_wins=wins,direct_minus_pcst_latency_ms=float(latency),eligible_metrics=eligible)
    if mode=='pilot':
        from p2f.forecast import pilot_forecast
        decision=pilot_forecast(directory,point,replicates,all_records,cfg,complete)
    dump(directory/'summary.json',dict(rows=rows,paired=paired,decision=decision,mode=mode,complete=complete))
    write_csv(directory/'main_table.csv',rows)
    write_csv(directory/'paired_differences.csv',paired)
    write_csv(directory/'per_query_metrics.csv',perquery)
    def table(columns,data):
        def fmt(value):
            if value is None: return 'NA'
            if isinstance(value,float): return f'{value:.5f}'
            return str(value)
        return '\n'.join(['|'+'|'.join(columns)+'|','|'+'|'.join(['---']*len(columns))+'|']+
                         ['|'+'|'.join(fmt(r.get(c)) for c in columns)+'|' for r in data])
    main_columns = ['dataset','method','queries','baseline_mrr','recovery','delta_suff','delta_comp','net_comp','gold_path_recall','overlap10','spearman10','compression','retrieval_ms','actual_facts','full_budget_rate']
    phase_one = {'G_q@32','Local-Rand@32','R0-PPR@32','R1-Vanilla-PCST@32','R2@32','R3-Old-PCST@32','R4@32'}
    phase_two = {'Local-Rand@32','R0-PPR@32','R1-Vanilla-PCST@32','R3-Old-PCST@32','Grounded-PCST@32','Direct-Path@32'}
    ablations = {'Direct-Path@32','Direct-Path-w-o-Grounding@32','Direct-Path-w-o-Contrastive@32','Direct-Path-w-o-Margin-Focus@32','Direct-Path-B2-only@32'}
    budget_names = {'Direct-Path','Grounded-PCST','R3-Old-PCST'}
    budget_rows = [r for r in rows if r['method'].split('@')[0] in budget_names]
    write_csv(directory/'budget_table.csv',budget_rows)
    write_csv(directory/'ablation_table.csv',[r for r in rows if r['method'] in ablations])
    lines = ['# P2 冻结主干保真度与 PCST 存废实验','',
      f'状态：{decision["status"]}；模式：{mode}。{decision["decision"]}。',
      '','## 冻结与零泄漏协议','',
      'LLM/API 调用为 0；参数、全图关系表示、完整实体词表和原始 ID 固定。主表固定全图 D* 发送端缩放及全图均值锚点。事实按原始有向观测三元组去重计预算，传播时保留/删除全部对应逆向记录。候选生成仅屏蔽 Gobs 已知事实；alltrue 仅进入最终 Filtered 排名与金路径诊断。',
      '','实体传播还保留原历史批次的查询投影、顺序与行位置，对整批使用当前查询的事实掩码并仅读取当前行。四图统一使用该规则；不裁剪时 logits 与历史批次逐位相同。NELL 单查询数值偏差诊断保存在 results/batch_diagnosis/，不允许将批次分组造成的近并列秩变化当作证据必要性。',
      '','分层随机对照只在同一 Gq 内匹配 1/2/3-hop 比例；允许与所选边重叠，不引入排斥 S 的额外条件。超参在 fixed.json 中全局固定，无目标验证集选参。主表只用一个固定随机种子；抽样附录保留三个种子的全部结果。',
      '','## 全局固定配置','', '```json',__import__('json').dumps(cfg,ensure_ascii=False,indent=2),'```',
      '','## 阶段一：历史检索器主表','',table(main_columns,[r for r in rows if r['method'] in phase_one]),
      '','## 阶段二：六方法决胜主表','',table(main_columns,[r for r in rows if r['method'] in phase_two]),
      '','## 三大机制消融与纯 B2 消融','',table(main_columns,[r for r in rows if r['method'] in ablations]),
      '','## 16 / 32 / 48 边预算敏感性','',table(main_columns,budget_rows),
      '','## 配对 2000 次 Bootstrap','',
      '同一原始测试事实的正反查询成对重采样，四图独立分层后等权宏平均；恢复率在每次重采样中重新计算分母。',
      '',table(['dataset','comparison','metric','difference','ci95'],paired),
      '','## T0–T4 与聚合诊断','']
    if mode=='pilot':
        forecast_lines=['## 小样本预测（不是全量实测）','',
          f"按固定种子每图抽取 {cfg['study']['queries_per_graph']} 条查询，总计 {cfg['study']['queries_per_graph']*len(cfg['datasets'])} 条；完成后停止，不自动运行原 2146 条计划。",
          '',decision['decision'],'',
          '总体恢复率预估使用样本充分性 MRR 除以已知的原查询池基线 MRR；其他总体均值按样本估计。95% 区间来自 2000 次配对事实簇 Bootstrap，反映抽样不确定性。区间跨零不构成等效证明；重采样正差比例不是胜出的后验概率。',
          '',table(['metric','estimated_full_difference','ci95','bootstrap_fraction_positive'],decision.get('macro_comparison',[])),
          '',f"复用了 {decision.get('reused_queries',0)} 条数值核心、配置和全图 logits 校验一致的既有结果。各查询保留来源路径与 SHA256；原结果不改写。缓存中超出本轮预定辅助配额的记录只在本轮视图中裁剪，原始记录完整保留。",
          '', '时延沿用各查询原始实测（含缓存），不是本轮统一重测的时延基准；仅作工程参考。',
          '', '完整预测数字在 forecast_population_estimates.csv 与 forecast_paired_differences.csv 中。','']
        lines[3:3]=forecast_lines
    for graph in all_records:
        audit = directory/graph/'audit/propagation/summary.json'
        if audit.exists():
            lines += [f'### {graph}','', '```json',__import__('json').dumps(read(audit),ensure_ascii=False,indent=2),'```','']
        agg = directory/graph/'audit/audit_summary.json'
        if agg.exists():
            lines += [table(['method','aggregator','queries','MRR','spearman_paths','spearman_outdegree','spearman_indegree'],read(agg)['aggregation']),'']
    pressure = []
    variance = []
    for graph,records in all_records.items():
        groups = defaultdict(list)
        for rec in records:
            for label,modes in rec['pressure'].items():
                for name,out in modes.items():
                    groups[label,name].append(out['rr'])
            for label,m in rec['methods'].items():
                if len(m['random'])>=3:
                    variance.append(dict(dataset=graph,query_id=rec['query_id'],method=label,
                        keep_rr_std=float(np.std([x['keep']['rr'] for x in m['random']])),
                        remove_rr_std=float(np.std([x['remove']['rr'] for x in m['random']]))))
        for (label,name),rr in groups.items():
            pressure.append(dict(dataset=graph,method=label,mode=name,queries=len(rr),mrr=float(np.mean(rr))))
    write_csv(directory/'pressure_table.csv',pressure)
    write_csv(directory/'random_variance.csv',variance)
    lines += ['## D* 与关系重编码压力测试（独立附录）','',
      table(['dataset','method','mode','queries','mrr'],pressure),'',
      '## 预算、消融与实现边界','',
      '主表含 B=16/32/48 的三种决胜方法及三个机制消融，并另列 B2-only。仅给完整候选路径上的边接地奖励。余预算只补正接地边，无法填满时记录实际边数及 full_budget_rate；严格预算指上限而非虚构 32 条证据。',
      '','Direct-Path 按指定完整路径效用做贪心；完整路径的边互补性意味着该效用一般不是边集合上的次模函数，不声称经典次模近似保证。新增边代价为零的路径自动覆盖，效用每次重算所有完整路径，包含间接完成的路径。',
      '','MOTIF 角色：1-hop 为 HH/TT；2-hop 以符号查询边为中心匹配唯一 HFT(r1,q,r2)，再纳入合法二元；3-hop 为 TFH 内部、HFH 首端与 TFT 尾端三等权分量。关系 ID 使用冻结图的逆关系映射，假设边从不加入观察图或关系编码。缺失的完整观察图模体先验记 0，并保留缺失计数。排他度采用目标观察图原生 B2 的标准化 1D 排他度通道 sigmoid(z_excl)，不另训练。',
      '','六层 B2 门值采用与 P1 相同的固定有界映射 sigmoid(log(gate)) 后平均。纯 B2 与 w/o Grounding 消融固定同一竞争池，以隔离路径先验的贡献。Top-10 指标在标准 Filtered 实体空间计算，Spearman 支持集为两份 Top-10 的并集；常量并列秩一致记 1，否则记 0。Local-Rand 单独计量匹配采样时间；决胜两方法均计入相同共享局部图与接地开销。',
      '','## KRLM 接口建议','',
      '输出 query_id、原实体/关系 ID、候选竞争权重、原始观测事实 ID、逆边映射、完整有向路径及各路径效用、预算与冻结资产哈希。结构记忆保存事实和路径；语义记忆后续单独接入，保留独立来源。假设闭合边仅作路径注释，禁止输出为事实。',
      '','## 可复核产物','',
      '各图 queries/*.json 保存每查询全部方法、原始事实集合、随机控制、排名和资源；full_scores.npz 保存全实体原始 logits；baseline_verification.json 核验历史全实体秩；freeze_proof.json 核验模型、关系及 D* 未变。失败保留在 errors/，不覆盖历史 P1。','']
    text = '\n'.join(lines)
    atomic(directory/'report_p2_fidelity_and_pcst_decision.md',text)
    atomic(ROOT/'report_p2_fidelity_and_pcst_decision.md',text)
    return decision
