"""Restore upstream vocabulary order, then join real text by source identifiers."""
from pathlib import Path
import re
from .cache_validator import require, sha256


def lines(path):
    return [line.split() for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def restore_vocabulary(graph_name, raw, n, num_relations, edge_index, edge_type):
    raw = Path(raw)
    ents, rels = {}, {}
    if 'Inductive' in graph_name:
        # Exact GrailInductiveDataset.process order, including training-domain
        # relation vocabulary. Targets only restore public vocabulary metadata;
        # their triples never enter G_obs or candidate generation.
        for name in ('train.txt','valid.txt'):
            for h,r,t in lines(raw/name):
                rels.setdefault(r,len(rels))
        files = ('train_ind.txt','valid_ind.txt','test_ind.txt')
        observed_file = 'train_ind.txt'
    else:
        files = ('inference_graph.txt','inf_valid.txt','inf_test.txt')
        observed_file = 'inference_graph.txt'
    for name in files:
        for h,r,t in lines(raw/name):
            ents.setdefault(h,len(ents)); ents.setdefault(t,len(ents)); rels.setdefault(r,len(rels))
    require(len(ents)==n and 2*len(rels)==num_relations, 'restored vocabulary dimensions differ')
    facts = [(ents[h],rels[r],ents[t]) for h,r,t in lines(raw/observed_file)]
    actual = list(zip(edge_index[0,:len(facts)].tolist(), edge_type[:len(facts)].tolist(), edge_index[1,:len(facts)].tolist()))
    require(actual==facts, 'vocabulary ID order does not reproduce observation graph')
    return ents, rels, [raw/name for name in files] + ([raw/'train.txt',raw/'valid.txt'] if 'Inductive' in graph_name else [])


def build_text_vocab(graph_name, ents, rels, official_root, raw_files):
    official_root = Path(official_root)
    entities, relations, sources = {}, {}, list(raw_files)
    def read_names(path):
        result = {}
        if path.exists():
            sources.append(path)
            for line in path.read_text(encoding='utf-8').splitlines():
                key,name = line.split('\t',1)
                result[key] = name
        return result
    enames = read_names(official_root/'data/FB15k237_V1/name_entity.txt')
    rnames = read_names(official_root/'data/FB15k237_V1/name_relation.txt')
    for key,idx in ents.items():
        name = enames.get(key)
        origin = 'KRLM/name_entity.txt'
        if key.startswith('concept:'):
            name,origin = key.split(':')[-1].replace('_',' '), 'NELL lexical identifier'
        if name and not re.fullmatch(r'\d+|[0-9a-fA-F]{16,}|Q\d+|/m/[\w]+',name):
            entities[str(idx)] = dict(name=name,description=None,aliases=[],source_identifier=key,source=origin)
    for key,idx in rels.items():
        name = rnames.get(key)
        origin = 'KRLM/name_relation.txt'
        if key.startswith('concept:') or (graph_name.startswith('WN') and key.startswith('_')):
            name,origin = key.split(':')[-1].strip('_').replace('_',' '), 'source lexical relation identifier'
        if name:
            for rid,text in ((idx,name),(idx+len(rels),'inverse of '+name)):
                relations[str(rid)] = dict(name=text,description=None,aliases=[],source_identifier=key,source=origin)
    return dict(anonymous_graph=not bool(entities),entities=entities,relations=relations,
                text_coverage_rate=len(entities)/max(1,len(ents)),relation_text_coverage_rate=len(relations)/max(1,2*len(rels)),
                sources={str(p):sha256(p) for p in sources},
                description_alias_policy='Only actual supplied names; missing descriptions/aliases are null/empty, never invented.')
