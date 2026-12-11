"""Read-only CPU diagnostics, labels strictly confined to offline MemRecall."""
import json
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from experiments.motif_pcst_krlm_s3.src.cache_validator import validate_cache, sha256, require
from experiments.motif_pcst_krlm_s3.src.cache_exporter import select_topk, write_json

ROOT=Path(__file__).resolve().parents[1]
REPO=ROOT.parents[1]
P2=REPO/'experiments/motif_pcst_structural_p2'


def path(value):
    return Path(value.replace('/mnt/d/','D:/',1)) if sys.platform=='win32' else Path(value)


def read(value):
    return json.loads(Path(value).read_text(encoding='utf-8-sig'))


def metrics(masks,recall):
    masks=np.asarray(masks,bool)
    return dict(queries=len(masks),MemRecall_at_50=float(np.mean(recall)),top50_evidence_fraction=float(masks.mean()),
                zero_evidence_fallback_fraction=float((~masks).mean()),top16_evidence_fraction=float(masks[:,:16].mean()),
                ranks17_50_evidence_fraction=float(masks[:,16:].mean()),top16_minus_top50=float(masks[:,:16].mean()-masks.mean()))


def main():
    index=read(ROOT/'results/real_cache_index.json')
    result=dict(run_id=index['run_id'],scope='Read-only diagnostics; no model inference, fitting, or gate selection',graphs=[])
    for entry in index['exports']:
        cache=path(entry['cache']); proof=read(path(entry['proof']))
        require(sha256(cache/'manifest.json')==proof['cache_manifest_sha256'],'real manifest differs from export proof')
        observation=path(entry['proof']).parent/'allowed_observation.npz'
        require(sha256(observation)==proof['observation_sha256'],'observation proof corruption')
        with np.load(observation,allow_pickle=False) as z:
            observed=set(map(tuple,z['triples'].tolist()))
        manifest=read(cache/'manifest.json')
        # Verify every externally named frozen source asset. Export code hashes
        # use relative keys and are compared separately by final integrity audit.
        for filename,expected in manifest['source_asset_hashes'].items():
            if filename.startswith('/mnt/'):
                require(sha256(path(filename))==expected,'upstream asset changed: '+filename)
        manifest,a,records=validate_cache(cache,manifest,observed)
        name=entry['graph']
        source=P2/'results/46bdfabd6296682ce3f0ee11f436f3d4bfc2cb0026111e76aa8f553ebc11ee89/pilot'/name
        plan=read(source/'query_ids.json')
        with np.load(source/'full_scores.npz',allow_pickle=False) as z:
            full={tuple(map(int,pair)):score.copy() for pair,score in zip(z['indices'],z['scores'])}
        sample_recall=[]
        # Targets are opened only here, after candidate generation/export; never
        # passed into select_topk or feature encoding.
        bundle=Path('D:/motif-phase4-work/motif-stage6-entity-degree-p0p1-v2/data')/(name+'.npz')
        if sys.platform!='win32':
            bundle=Path(str(bundle).replace('D:/','/mnt/d/',1))
        with np.load(bundle,allow_pickle=False) as z:
            targets=z['queries'].copy()
        def gold(row):
            return int(targets[row['fact_index'],2 if row['direction']==0 else 0])
        queries={r['query_id']:r for r in plan}
        for at,rec in enumerate(records):
            row=queries[rec['query_id']]
            logits=full[row['fact_index'],row['direction']]
            expected=select_topk(logits,rec['head_id'],rec['relation_id'],observed)
            require(np.array_equal(expected,a['topk_ids'][at]) and np.array_equal(logits[expected],a['topk_scores'][at]),'candidate IDs/logits differ from read-only baseline')
            sample_recall.append(gold(row) in expected)
        masks,recall=[],[]
        for row in plan:
            raw=read(P2/'results/grounded_pcst_v2_pilot'/name/'queries'/f"{row['fact_index']}-{row['direction']}.json")
            candidates=select_topk(full[row['fact_index'],row['direction']],row['head'],row['relation'],observed)
            masks.append([bool(raw['paths'].get(str(int(c)),[])) for c in candidates])
            recall.append(gold(row) in candidates)
        result['graphs'].append(dict(graph=name,cache=str(cache),dimensions={key:list(value.shape) for key,value in a.items()},
                 real_sample=metrics([r['evidence_mask'] for r in records],sample_recall),
                 pilot_50_readonly=metrics(masks,recall),has_entity_text=manifest['has_entity_text'],
                 text_coverage_rate=read(cache/'text_vocab.json')['text_coverage_rate'],
                 bridges_outside_top50=sum(r['intermediate_not_top50'] for r in proof['queries']),
                 nonquery_relation_entries=sum(r['nonquery_relations'] for r in proof['queries']),
                 resources=proof['resources'],all_logits_bitwise_equal=all(r['logits_bitwise_equal'] for r in proof['queries'])))
    write_json(ROOT/'results/real_cache_diagnostics.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
