# -*- coding: utf-8 -*-
"""New vocabulary overlay; Phase 0 cache bundles stay immutable."""
import json
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from experiments.motif_pcst_krlm_s3.src.text_vocab import restore_vocabulary
from experiments.motif_pcst_krlm_s3.src.cache_validator import sha256

ROOT=Path(__file__).resolve().parents[1]


def main():
    out=ROOT/'results/phase05_vocab_check'
    definitions=out/'wordnet-mlj12-definitions.txt'
    mapping={}
    for line in definitions.read_text(encoding='utf-8').splitlines():
        fields=line.split('\t')
        if len(fields)!=3:
            raise ValueError('invalid real WordNet definition')
        offset,synset,description=fields
        name=synset[2:].rsplit('_',2)[0].replace('_',' ')
        mapping[offset]=dict(name=name,description=description,aliases=[],source_identifier=offset,
                             synset_identifier=synset,source='KG-BERT mirrored original WordNet definitions')
    index=json.loads((ROOT/'results/real_cache_index.json').read_text(encoding='utf-8'))
    rows=[]
    for entry in index['exports']:
        cache=Path(entry['cache'].replace('/mnt/d/','D:/',1))
        manifest=json.loads((cache/'manifest.json').read_text(encoding='utf-8'))
        old=json.loads((cache/'text_vocab.json').read_text(encoding='utf-8'))
        new=json.loads(json.dumps(old))
        name=entry['graph']
        if name=='WN18RRInductive_v1':
            bundle=Path('D:/motif-phase4-work/motif-stage6-entity-degree-p0p1-v2/data')/(name+'.npz')
            raw=ROOT.parents[1]/'data/downstream/grail/IndWN18RR/v1/raw'
            with np.load(bundle,allow_pickle=False) as z:
                entities,relations,_=restore_vocabulary(name,raw,int(z['n']),int(z['R']),z['edge_index'],z['edge_type'])
            new['entities']={str(i):mapping[token] for token,i in entities.items() if token in mapping}
            new['text_coverage_rate']=len(new['entities'])/manifest['num_entities']
            new['anonymous_graph']=not bool(new['entities'])
            new['sources'][str(definitions)]=sha256(definitions)
            new['wordnet_license']='WORDNET_LICENSE.txt; Princeton WordNet license preserved'
        destination=out/name
        destination.mkdir(exist_ok=True)
        (destination/'text_vocab.json').write_text(json.dumps(new,ensure_ascii=False,indent=2),encoding='utf-8')
        rows.append(dict(graph=name,entities=manifest['num_entities'],relations=manifest['num_relations'],
                         old_entity_coverage=old['text_coverage_rate'],new_entity_coverage=new['text_coverage_rate'],
                         old_relation_coverage=old['relation_text_coverage_rate'],new_relation_coverage=new['relation_text_coverage_rate'],
                         old_cache_manifest_sha256=sha256(cache/'manifest.json'),new_vocab_sha256=sha256(destination/'text_vocab.json'),
                         anonymous_graph=new['anonymous_graph']))
    (out/'coverage.json').write_text(json.dumps(dict(run_id='phase05_vocab_check',definitions_sha256=sha256(definitions),graphs=rows),ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(rows,ensure_ascii=False))


if __name__=='__main__':
    main()
