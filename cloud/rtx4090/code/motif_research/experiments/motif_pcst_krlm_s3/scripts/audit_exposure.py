"""CPU-only, read-only source audit. No model imports or data downloads.

Default panel = 12 GraIL + 13 InGram, matching KRLM configs.py's target list.
Three pretraining sources and six supplemental graphs are reported separately.
Missing raw data is an explicit audit failure, never an inferred zero overlap.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
HISTORY = Path('D:/motif-phase4-work')
SPECS = [(name, 'v'+str(v),family) for name,family in [('FB15k237Inductive','Freebase'),('WN18RRInductive','WordNet'),('NELLInductive','NELL')] for v in range(1,5)]
SPECS += [(name,str(v),family) for name,family,versions in [('FBIngram','Freebase',[25,50,75,100]),('WKIngram','Wikidata',[25,50,75,100]),('NLIngram','NELL',[0,25,50,75,100])] for v in versions]
SOURCE_CACHE = {}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def triples(path):
    rows = [tuple(line.split()) for line in path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    if not all(len(row) == 3 for row in rows):
        raise ValueError('malformed triple file '+str(path))
    return rows


def normalized(value):
    value = value.strip('<>')
    for prefix in ('http://www.wikidata.org/entity/','https://www.wikidata.org/entity/',
                   'http://www.wikidata.org/prop/direct/','https://www.wikidata.org/prop/direct/'):
        value = value.removeprefix(prefix)
    value = value.replace('http://rdf.freebase.com/ns/', '/').replace('https://rdf.freebase.com/ns/', '/')
    if value.startswith('/m.'):
        value = value.replace('/m.','/m/',1)
    return value


def vocab(rows):
    return {v for h,r,t in rows for v in (h,t)}, {r for h,r,t in rows}


def locate(name, version):
    key = name+'_'+version
    if 'Inductive' in name:
        relative = Path('grail') / {'FB15k237Inductive':'IndFB15k237','WN18RRInductive':'IndWN18RR','NELLInductive':'IndNELL'}[name] / version / 'raw'
    else:
        relative = Path('ingram') / {'FBIngram':'fb','WKIngram':'wk','NLIngram':'nl'}[name] / version / 'raw'
    options = [REPO/'data/downstream'/relative, HISTORY/'topology-semantic-stage4-20261102/data/downstream'/relative,
               HISTORY/'data'/relative, ROOT/'results/raw_snapshot'/key]
    for base in options:
        names = ['train.txt','valid.txt','train_ind.txt','valid_ind.txt','test_ind.txt'] if 'Inductive' in name else ['transductive_train.txt','inference_graph.txt','inf_valid.txt','inf_test.txt']
        if all((base/f).is_file() for f in names):
            return base, names
    return None, []


def audit_graph(name, version, family, files, sources, history_index):
    splits = {p.name:triples(p) for p in files}
    allrows = list({row for rows in splits.values() for row in rows})
    entities, relations = vocab(allrows)
    # Anonymous text is independent of namespace comparability: WN synset IDs
    # and Wikidata Q/P IDs can be compared but are not natural-language names.
    anon = family in ('WordNet','Wikidata','synthetic-family')
    overlaps = {}
    for source, src in sources.items():
        if source not in SOURCE_CACHE:
            se,sr = vocab(src)
            SOURCE_CACHE[source] = ({tuple(map(normalized,t)) for t in src}, {normalized(e) for e in se}, {normalized(r) for r in sr})
        normalized_source, ne, nr = SOURCE_CACHE[source]
        hits = sum(tuple(map(normalized,t)) in normalized_source for t in allrows)
        comparable = family != 'synthetic-family'
        overlaps[source] = dict(entity_overlap=None if not comparable else len({normalized(e) for e in entities}&ne),
                                relation_overlap=None if not comparable else len({normalized(r) for r in relations}&nr),
                                facts_overlap=None if not comparable else hits, facts_rate=None if not comparable else hits/max(1,len(allrows)),
                                entity_rate=None if not comparable else len({normalized(e) for e in entities}&ne)/max(1,len(entities)),
                                relation_rate=None if not comparable else len({normalized(r) for r in relations}&nr)/max(1,len(relations)),
                                by_split={split:dict(facts=len(rows), overlap=None if not comparable else sum(tuple(map(normalized,t)) in normalized_source for t in rows)) for split,rows in splits.items()})
    key = name+'_'+version
    dev = key in ('NELLInductive_v1','NLIngram_25')
    observed_metrics = history_index.get(key,[])
    # All 25 share source families already used in modeling/diagnostics; a fresh
    # version is not independent across source. Exact version exposure is separate.
    category = '开发与超参选择图' if dev else '历史实验已暴露图'
    return dict(graph=key, family=family, category=category, exact_version_metrics_found=bool(observed_metrics),
                history_evidence=observed_metrics[:12], exposure_scope='exact_version' if observed_metrics else 'source_family_only; version not proven exposed',
                independent_cross_source_blind=False, anonymous_graph=anon, entities=len(entities), relations=len(relations),
                unique_facts=len(allrows), files=[dict(path=str(p),sha256=sha(p)) for p in files], overlaps=overlaps)


def main():
    output = ROOT/'results/exposure_20261125'
    output.mkdir(parents=True,exist_ok=True)
    sources = {p.stem:set(triples(p)) for p in (HISTORY/'datasets/audit/pretraining').glob('*train.txt')}
    if len(sources) != 3:
        raise RuntimeError('three real source snapshots required')
    # Filename-based metric inventory, never scan handoff or load target metrics.
    index = {}
    metric_roots = [REPO/'evaluation', REPO/'stage6/evaluation',REPO/'stage7/evaluation',
                    HISTORY/'topology-semantic-stage4-20261102/evaluation']
    for directory in metric_roots:
        for p in directory.glob('*.json'):
            key = p.name.split('__')[0]
            index.setdefault(key,[]).append(str(p))
    rows = []
    for name,version,family in SPECS:
        base, names = locate(name,version)
        if base is None:
            rows.append(dict(graph=name+'_'+version, family=family, status='MISSING_RAW', independent_cross_source_blind=False))
        else:
            rows.append(audit_graph(name,version,family,[base/f for f in names],sources,index))
    supplemental = []
    for name,family in [('ILPC2022SmallInductive_small','Wikidata'),('Metafam_Metafam','synthetic-family'),
                        ('WikiTopicsMT1_tax','Wikidata'),('WikiTopicsMT2_org','Wikidata'),('WikiTopicsMT3_art','Wikidata'),('FBNELL_FBNELL_v1','Freebase/NELL')]:
        base = HISTORY/'datasets/raw'/name
        row = audit_graph(*name.rsplit('_',1),family,sorted(base.glob('*.txt')),sources,index)
        row['category'] = '历史实验已暴露图'
        row['exposure_scope'] = 'historical audit/development; source documents in data_split_manifest.json and dataset_audit.csv'
        row['permanently_excluded'] = name.startswith('ILPC')
        supplemental.append(row)
    result = dict(panel_definition='12 GraIL + 13 InGram (KRLM configs.py list; three source graphs separate)',
                  sources={key:dict(category='源域训练图',facts=len(val)) for key,val in sources.items()},
                  source_files=[dict(path=str(p),sha256=sha(p)) for p in (HISTORY/'datasets/audit/pretraining').glob('*train.txt')],
                  target_graphs=rows,supplemental_graphs=supplemental,
                  missing=sum(r.get('status')=='MISSING_RAW' for r in rows),
                  true_cross_source_blind_count=0,
                  limitations=['Raw lexical namespaces only; no claim of semantic equivalence resolution.',
                                'Anonymous cross-file IDs are not comparable; overlap is null, never fabricated zero.',
                                'Development takes precedence over historical category; source-family-only exposure is explicit.',
                                'No model inference or target-label-based parameter choice.'])
    (output/'exposure.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    lines = ['# 25 图暴露与源图重叠审计','', '口径：12 张 GraIL + 13 张 InGram。三张源图另列；ILPC-small 等外部历史图为补充审计。',
             '四类采用优先级：源域训练 / 开发选参 / 历史已暴露 / 独立跨源盲测。历史暴露区分精确版本实测与仅来源家族暴露。',
             '三源：FB15k-237、WN18RR、CoDEx-M。事实去重后重叠率为交集/目标独特事实数；实体、关系重叠率另存 JSON。',
             '无名称的 WN/Wikidata ID 仍可比较同一来源命名空间；名称匿名性不等于不可比较。合成或不可映射命名空间返回 null。文本词典不能从 ID 凭空恢复。','',
             '|图|分级|精确版本指标|匿名|三源事实重叠数（FB/WN/CoDEx）|', '|---|---|---|---|---|']
    for row in rows+supplemental:
        overlap = row.get('overlaps',{})
        counts = '/'.join(str(overlap.get(s,{}).get('facts_overlap','unknown')) for s in ('fb15k237_train','wn18rr_train','codex_medium_train'))
        lines.append('|{}|{}|{}|{}|{}|'.format(row['graph'],row.get('category','缺原始文件'),row.get('exact_version_metrics_found','未知'),row.get('anonymous_graph','未知'),counts))
    ilpc = next(r for r in supplemental if r['graph'].startswith('ILPC'))
    lines += ['', f"ILPC-small 永久剔除：与 CoDEx-M 的规范事实交集 {ilpc['overlaps']['codex_medium_train']['facts_overlap']}；逐划分计数见 results/exposure_20261125/exposure.json。",
              f"独立跨源盲测图：0。缺失原始图：{result['missing']}。未证明精确版本接触不代表可恢复盲测资格。",
              'Metafam 虽与三源来源不同，历史已审计并运行，不再是真正未暴露盲测。',
              '词典：官方只携带 FB15k237_V1。其余 Freebase 图只可按真实 MID 交集部分复用；WN/NELL/Wikidata 需资产映射。数字/哈希 ID 不当文本。',
              '历史证据：protocol.json、stage6/stage7、D:/motif-phase4-work/data_split_manifest.json 和 dataset_audit.csv；这些文件只读。',
              '全部文件 SHA256、源图两端命名空间、每个 split 重叠数和率均保存在 JSON。']
    (ROOT/'reports/dataset_exposure_audit.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(dict(targets=len(rows),missing=result['missing'],ilpc=ilpc['overlaps']['codex_medium_train']),ensure_ascii=False))


if __name__ == '__main__':
    main()
