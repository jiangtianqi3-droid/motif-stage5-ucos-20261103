"""Fail-closed cache contracts, content fingerprints, and observation-only proof."""
import hashlib
import json
import re
import zipfile
from pathlib import Path
import numpy as np


class CacheError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise CacheError(message)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False,
                                     allow_nan=False).encode('utf-8')).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


IDENTITY = ('graph_name', 'dataset_sha256', 'observation_graph_sha256', 'embedding_source',
            'backbone_checkpoint_sha256', 'grounded_pcst_version', 'grounded_pcst_config_hash',
            'num_entities', 'num_relations', 'num_queries', 'candidate_k', 'embedding_dim',
            'path_max_hops', 'evidence_budget', 'has_entity_text', 'creation_code_commit',
            'source_asset_hashes', 'capabilities', 'score_semantics', 'candidate_policy', 'run_kind',
            'allowed_observation_sha256')


def observation_digest(observed):
    return hashlib.sha256(np.asarray(sorted(set(map(tuple,observed))),dtype='<i8').reshape(-1,3).tobytes()).hexdigest()


def fingerprint(manifest):
    require(all(key in manifest for key in IDENTITY), 'missing manifest identity field')
    return digest({key: manifest[key] for key in IDENTITY})


def canonical(triple, num_relations):
    h, r, t = map(int, triple[:3])
    return (h, r, t) if r < num_relations // 2 else (t, r - num_relations // 2, h)


def validate_evidence(rec, ids, observed, num_relations, evidence_budget):
    """observed is an externally supplied allowed graph, never taken from cache."""
    require(rec['prediction_direction'] in (0, 1), 'invalid query direction')
    half = num_relations // 2
    require((rec['relation_id'] >= half) == bool(rec['prediction_direction']), 'direction/relation mismatch')
    candidates = list(map(int, ids))
    require(len(rec['evidence_mask']) == len(candidates), 'evidence mask alignment')
    require(all(x in (0, 1) for x in rec['evidence_mask']), 'nonbinary evidence mask')
    hypotheses = {(rec['head_id'], rec['relation_id'], c) for c in candidates}
    hypotheses |= {(t, (r + half) % num_relations, h) for h, r, t in list(hypotheses)}
    facts = rec['facts']
    require(len(facts) <= evidence_budget, 'evidence budget exceeded')
    canonical_facts = {}
    for fact in facts:
        triple = tuple(fact['triple'])
        require(triple in observed, 'fact outside allowed observation graph')
        require(triple not in hypotheses, 'hypothesis leaked into evidence')
        require(triple[1] < half and fact['is_inverse'] is False, 'facts must keep original observation direction')
        fid = fact['canonical_fact_id']
        require(fid not in canonical_facts, 'duplicate canonical fact')
        canonical_facts[fid] = triple
    require(len(set(canonical_facts.values())) == len(facts), 'duplicate observation facts')
    messages = set()
    for h, r, t in canonical_facts.values():
        messages.update(((h, r, t), (t, r + half, h)))
    require(not messages & hypotheses, 'hypothesis leaked into message graph')
    require(messages <= observed, 'missing inverse observation edge')
    path_count, found = 0, set()
    for key, paths in rec['paths'].items():
        candidate = int(key)
        require(candidate in candidates, 'path candidate outside original slots')
        for path in paths:
            edges = path['facts']
            require(1 <= len(edges) <= 3 and path['hops'] == len(edges), 'bad path length')
            require(len(path['canonical_fact_ids']) == len(edges), 'canonical path alignment')
            require(len(path['deg_quantile']) == len(edges) + 1, 'node degree features missing')
            require(all(0 <= x <= 1 for x in path['deg_quantile']), 'invalid degree quantile')
            require(np.isfinite(path['b2_grounding']) and path['b2_grounding'] >= 0, 'invalid B2 grounding')
            node = rec['head_id']
            for edge, fid in zip(edges, path['canonical_fact_ids']):
                triple = tuple(edge[:3])
                require(triple in messages and triple in observed and triple not in hypotheses, 'path edge leakage')
                require(edge[0] == node, 'disconnected directed path')
                require(bool(edge[3]) == (edge[1] >= half), 'inverse direction mismatch')
                require(fid in canonical_facts and canonical(triple, num_relations) == canonical_facts[fid], 'canonical fact ID mismatch')
                node = edge[2]
            require(node == candidate, 'path ends at wrong candidate')
            require(path['intermediate_nodes'] == [int(e[2]) for e in edges[:-1]], 'bridge node mismatch')
            path_count += 1
            found.add(candidate)
    require(rec['evidence_mask'] == [int(c in found) for c in candidates], 'mask does not describe actual paths')
    require(rec['counts'] == dict(canonical_facts=len(facts), original_directed_facts=len(set(canonical_facts.values())),
                                  message_edges=len(messages), paths=path_count), 'fact/message/path counts disagree')
    require(rec['candidate_policy'] == 'observed_only_filter_no_test_siblings', 'forbidden candidate filtering')


def validate_cache(directory, expected, observed, expected_queries=None):
    """expected is caller-trusted provenance; every supplied key must match.

    observed is inverse-augmented G_obs. No pickle, object arrays or labels.
    """
    directory = Path(directory)
    try:
        manifest = read_json(directory / 'manifest.json')
        trusted = ('graph_name','dataset_sha256','observation_graph_sha256','embedding_source',
                   'backbone_checkpoint_sha256','grounded_pcst_version','grounded_pcst_config_hash')
        require(all(key in expected for key in trusted), 'caller must provide trusted expected provenance')
        require(manifest['fingerprint'] == fingerprint(manifest) == directory.name, 'graph fingerprint mismatch')
        for key, value in expected.items():
            require(manifest.get(key) == value, 'manifest mismatch: ' + key)
        require(manifest['embedding_source'] in ('motif_b2_dstar', 'krlm_native'), 'unknown embedding source')
        require(manifest['grounded_pcst_version'] in ('v1', 'v2'), 'unknown evidence version')
        require(manifest['score_semantics'] == 'raw_logits', 'rank proxies cannot stand in for raw logits')
        for key in ('entity_features', 'relation_features', 'subgraph_features'):
            require(manifest['capabilities'].get(key) is True, 'missing real feature capability: ' + key)
        for name in ('struct_cache.npz', 'pcst_evidence.jsonl', 'text_vocab.json'):
            require(sha256(directory / name) == manifest['file_sha256'][name], 'file corrupted: ' + name)
        with np.load(directory / 'struct_cache.npz', allow_pickle=False) as archive:
            a = {name: archive[name] for name in archive.files}
        q, k, d = (manifest[name] for name in ('num_queries', 'candidate_k', 'embedding_dim'))
        require(q > 0 and k == 50 and manifest['path_max_hops'] == 3, 'invalid dimensions')
        shapes = dict(topk_ids=(q,k), topk_scores=(q,k), topk_embs=(q,k,d), head_embs=(q,d), rel_embs=(q,d),
                      margin_12=(q,), head_ids=(q,), relation_ids=(q,), directions=(q,), query_ids=(q,))
        for name, shape in shapes.items():
            require(name in a and a[name].shape == shape, 'bad shape: ' + name)
        for name, value in a.items():
            require(not value.dtype.hasobject, 'object array prohibited')
            if value.dtype.kind == 'f':
                require(value.dtype == np.float32 and np.isfinite(value).all(), 'invalid numeric values: ' + name)
        for name in ('topk_ids','head_ids','relation_ids','directions','subg_node_ids','subg_rel_ids','subg_node_ptr','subg_rel_ptr'):
            require(a[name].dtype == np.int64, 'ID/CSR dtype must be int64: ' + name)
        require(((a['topk_ids'] >= 0) & (a['topk_ids'] < manifest['num_entities'])).all(), 'candidate ID bounds')
        require(all(len(set(row)) == k for row in a['topk_ids']), 'duplicate candidate slots')
        require((a['topk_scores'][:, :-1] >= a['topk_scores'][:, 1:]).all(), 'candidate order changed')
        require(((a['head_ids']>=0)&(a['head_ids']<manifest['num_entities'])).all(), 'head bounds')
        require(((a['relation_ids']>=0)&(a['relation_ids']<manifest['num_relations'])).all(), 'relation bounds')
        require(np.array_equal(a['margin_12'], a['topk_scores'][:,0] - a['topk_scores'][:,1]), 'wrong raw logit margin')
        for prefix, upper in (('node',manifest['num_entities']),('rel',manifest['num_relations'])):
            ptr, ids, embs = (a['subg_' + prefix + suffix] for suffix in ('_ptr','_ids','_embs'))
            require(ptr.shape == (q+1,) and ptr[0] == 0 and (np.diff(ptr) >= 0).all() and ptr[-1] == len(ids), 'CSR pointer invalid')
            require(embs.shape == (len(ids),d) and ((ids >= 0) & (ids < upper)).all(), 'CSR embeddings invalid')
        records = [json.loads(line) for line in (directory/'pcst_evidence.jsonl').read_text(encoding='utf-8').splitlines()]
        require(len(records) == q and len(set(a['query_ids'])) == q, 'duplicate/incorrect query count')
        observed = set(map(tuple, observed))
        require(observation_digest(observed)==manifest['allowed_observation_sha256'], 'external observation graph fingerprint mismatch')
        for row, rec in enumerate(records):
            require((rec['query_id'],rec['head_id'],rec['relation_id'],rec['prediction_direction']) ==
                    (str(a['query_ids'][row]),int(a['head_ids'][row]),int(a['relation_ids'][row]),int(a['directions'][row])), 'query/candidate index mismatch')
            require(rec['graph_id'] == manifest['graph_name'] and rec['grounded_pcst_version'] == manifest['grounded_pcst_version'], 'query graph/version mismatch')
            if expected_queries is not None:
                require(expected_queries[rec['query_id']] == (rec['head_id'],rec['relation_id'],rec['prediction_direction']), 'query direction mismatch')
            validate_evidence(rec, a['topk_ids'][row], observed, manifest['num_relations'], manifest['evidence_budget'])
            nodes = set(map(int,a['subg_node_ids'][a['subg_node_ptr'][row]:a['subg_node_ptr'][row+1]]))
            rels = set(map(int,a['subg_rel_ids'][a['subg_rel_ptr'][row]:a['subg_rel_ptr'][row+1]]))
            require(len(nodes) == a['subg_node_ptr'][row+1]-a['subg_node_ptr'][row], 'duplicate CSR node')
            require(len(rels) == a['subg_rel_ptr'][row+1]-a['subg_rel_ptr'][row], 'duplicate CSR relation')
            for fact in rec['facts']:
                h,r,t = fact['triple']
                require({h,t} <= nodes and {r,r+manifest['num_relations']//2} <= rels, 'S_q CSR feature closure missing')
        vocab = read_json(directory/'text_vocab.json')
        require(not vocab['anonymous_graph'] or not manifest['has_entity_text'], 'anonymous graph marked textual')
        require(bool(vocab['entities']) == bool(manifest['has_entity_text']), 'text availability mismatch')
        require(vocab['text_coverage_rate'] == len(vocab['entities'])/manifest['num_entities'], 'text coverage mismatch')
        for key,record in vocab['entities'].items():
            require(0<=int(key)<manifest['num_entities'], 'text entity ID bounds')
            require(bool(record['name'].strip()) and not re.fullmatch(r'\d+|[0-9a-fA-F]{16,}|Q\d+|/m/[\w]+', record['name']), 'numeric/hashed identifier masquerading as text')
        return manifest, a, records
    except (OSError, KeyError, TypeError, IndexError, EOFError, zipfile.BadZipFile, json.JSONDecodeError, ValueError) as error:
        if isinstance(error, CacheError):
            raise
        raise CacheError('invalid cache: ' + str(error)) from error
