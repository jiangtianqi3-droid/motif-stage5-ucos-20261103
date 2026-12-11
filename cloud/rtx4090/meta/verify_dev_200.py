#!/usr/bin/env python3
"""Validate all 200 frozen cache rows without loading an LLM or GPU."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'code/motif_research'))
from experiments.motif_pcst_krlm_s3.src.cache_validator import validate_cache,sha256
index=json.loads((root/'meta/dev_200_portable_index.json').read_text())
count=0;train_facts=set();val_facts=set()
for entry in index['exports']:
    cache=root/entry['cache'];proof_path=root/entry['proof']
    proof=json.loads(proof_path.read_text(encoding='utf-8'))
    assert sha256(cache/'manifest.json')==proof['cache_manifest_sha256']
    manifest=json.loads((cache/'manifest.json').read_text(encoding='utf-8'))
    with np.load(proof_path.parent/'allowed_observation.npz',allow_pickle=False) as z:
        observed=set(map(tuple,z['triples'].tolist()))
    _,arrays,records=validate_cache(cache,manifest,observed)
    assert len(records)==50
    assert [r['query_id'] for r in records]==entry['query_ids']
    assert arrays['topk_embs'].shape==(50,50,64)
    assert all(p['logits_bitwise_equal'] for p in proof['queries'])
    count+=len(records)
assert count==200
split=json.loads((root/'data/dev_200_regression/split.json').read_text(encoding='utf-8'))
assert len(split['train'])==160 and len(split['validation'])==40
for name,target in [('train',train_facts),('validation',val_facts)]:
    target.update(q.rsplit(':',1)[0] for q in split[name])
assert not train_facts&val_facts
print('PASS 200 frozen cache rows, IDs, manifest hashes, shapes and observation boundary')
print('This validates frozen artifacts; no cross-GPU logit recomputation or PT training was performed.')
