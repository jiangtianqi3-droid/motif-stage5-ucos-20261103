import copy
import inspect
import json
from pathlib import Path
import numpy as np
import pytest
from experiments.motif_pcst_krlm_s3.src.cache_exporter import select_topk
from experiments.motif_pcst_krlm_s3.src.cache_validator import CacheError, validate_evidence, validate_cache
from test_candidate_slots import local_path


def test_observed_only_candidates_do_not_filter_test_siblings():
    logits=np.arange(65,dtype=np.float32)[::-1]
    observed={(0,0,1),(1,4,0)}
    candidates=select_topk(logits,0,0,observed)
    # Synthetic held-out sibling IDs 2/3 must survive; no label input exists.
    assert 1 not in candidates and {2,3}<=set(candidates)
    assert set(inspect.signature(select_topk).parameters)=={'logits','head','relation','observed','k'}


@pytest.mark.parametrize('attack',['outside','hypothesis','inverse','canonical','split','direction'])
def test_injected_leakage_rejected(bundle,attack):
    _,manifest,arrays,records,_,observed=bundle
    record=copy.deepcopy(records[0])
    if attack=='outside':
        record['facts'][0]['triple']=[0,1,63]
    elif attack=='hypothesis':
        record['facts'][0]['triple']=[0,0,3]
        observed=set(observed)|{(0,0,3),(3,4,0)}
    elif attack=='inverse':
        record['paths']['3'][0]['facts'][0][3]=True
    elif attack=='canonical':
        record['paths']['3'][0]['canonical_fact_ids'][0]=999
    elif attack=='split':
        observed=set(observed)-{(2,2,3)}  # a train/valid/test mix cannot substitute for G_obs
    elif attack=='direction':
        record['prediction_direction']=1
    with pytest.raises(CacheError):
        validate_evidence(record,arrays['topk_ids'][0],observed,manifest['num_relations'],32)


def test_real_cache_observation_membership_and_closure():
    root=Path(__file__).resolve().parents[1]
    index=json.loads((root/'results/real_cache_index.json').read_text(encoding='utf-8'))
    for entry in index['exports']:
        directory=local_path(entry['cache'])
        manifest=json.loads((directory/'manifest.json').read_text(encoding='utf-8'))
        proof=local_path(entry['proof'])
        with np.load(proof.parent/'allowed_observation.npz',allow_pickle=False) as z:
            observed=set(map(tuple,z['triples'].tolist()))
        _,_,records=validate_cache(directory,manifest,observed)
        assert len(records)>0
