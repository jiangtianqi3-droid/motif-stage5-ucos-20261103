"""Immutable bundle writer and label-free candidate selection."""
import json
import os
import shutil
import tempfile
from pathlib import Path
import numpy as np
from .cache_validator import IDENTITY, fingerprint, sha256, validate_cache, require, read_json


def select_topk(logits, head, relation, observed, k=50):
    """Only G_obs determines known answers. There is no label/filter argument."""
    logits = np.asarray(logits)
    require(logits.ndim == 1 and np.isfinite(logits).all(), 'invalid raw logits')
    known = {t for h,r,t in observed if h == head and r == relation}
    order = np.lexsort((np.arange(len(logits)), -logits))
    result = np.array([int(c) for c in order if int(c) not in known][:k], dtype=np.int64)
    require(len(result) == k, 'not enough observable candidate entities')
    return result


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)+'\n', encoding='utf-8')


def write_cache(cache_root, manifest, arrays, evidence, text_vocab, observed):
    """Never overwrite existing cache. Identical repeated exports reuse a bundle."""
    manifest = dict(manifest)
    manifest['fingerprint'] = fingerprint(manifest)
    parent = Path(cache_root) / manifest['graph_name']
    parent.mkdir(parents=True, exist_ok=True)
    destination = parent / manifest['fingerprint']
    temp = Path(tempfile.mkdtemp(prefix='staging-', dir=parent))
    try:
        np.savez_compressed(temp/'struct_cache.npz', **arrays)
        (temp/'pcst_evidence.jsonl').write_text(''.join(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False)+'\n' for row in evidence), encoding='utf-8')
        write_json(temp/'text_vocab.json', text_vocab)
        manifest['file_sha256'] = {name:sha256(temp/name) for name in ('struct_cache.npz','pcst_evidence.jsonl','text_vocab.json')}
        if destination.exists():
            previous, old_arrays, old_evidence = validate_cache(destination, {key:manifest[key] for key in IDENTITY}, observed)
            require(old_evidence == evidence and all(np.array_equal(old_arrays[key], val) for key,val in arrays.items()), 'duplicate query export changed content')
            require(read_json(destination/'text_vocab.json')==text_vocab, 'duplicate export changed vocabulary')
            return destination
        # Validate under its final fingerprint name before publishing.
        check = temp / manifest['fingerprint']
        check.mkdir()
        for name in manifest['file_sha256']:
            os.replace(temp/name, check/name)
        write_json(check/'manifest.json', manifest)
        validate_cache(check, {key:val for key,val in manifest.items() if key != 'file_sha256'}, observed)
        os.replace(check, destination)
        return destination
    finally:
        shutil.rmtree(temp)
