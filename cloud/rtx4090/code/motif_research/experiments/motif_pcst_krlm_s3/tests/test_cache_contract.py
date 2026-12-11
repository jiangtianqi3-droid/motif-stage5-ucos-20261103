import copy
import json
from pathlib import Path
import numpy as np
import pytest
from experiments.motif_pcst_krlm_s3.src.cache_exporter import write_cache, write_json
from experiments.motif_pcst_krlm_s3.src.cache_validator import CacheError, validate_cache, sha256


def test_cache_roundtrip_and_duplicate_export_reuse(bundle):
    directory,manifest,arrays,records,vocab,observed=bundle
    _,loaded,restored=validate_cache(directory,manifest,observed)
    assert np.array_equal(loaded['subg_node_embs'],arrays['subg_node_embs']) and restored==records
    before={p.name:sha256(p) for p in directory.iterdir()}
    assert write_cache(directory.parents[1],manifest,arrays,records,vocab,observed)==directory
    assert before=={p.name:sha256(p) for p in directory.iterdir()}


@pytest.mark.parametrize('key,value',[('dataset_sha256','0'*64),('grounded_pcst_version','v1'),('embedding_source','krlm_native'),('observation_graph_sha256','0'*64)])
def test_trusted_fingerprint_mismatch_rejected(bundle,key,value):
    directory,manifest,_,_,_,observed=bundle
    with pytest.raises(CacheError,match='mismatch'):
        validate_cache(directory,dict(manifest,**{key:value}),observed)


def test_external_observation_graph_mismatch(bundle):
    directory,manifest,_,_,_,observed=bundle
    with pytest.raises(CacheError,match='external observation'):
        validate_cache(directory,manifest,set(observed)|{(63,1,62)})


@pytest.mark.parametrize('filename',['struct_cache.npz','pcst_evidence.jsonl','text_vocab.json','manifest.json'])
def test_file_corruption_is_intercepted(bundle,filename):
    directory,manifest,_,_,_,observed=bundle
    (directory/filename).write_bytes(b'corrupt')
    with pytest.raises(CacheError):
        validate_cache(directory,manifest,observed)


@pytest.mark.parametrize('attack',['direction','ids','csr','capability','mask','version'])
def test_export_rejects_inconsistent_query_and_csr(bundle,tmp_path,attack):
    _,manifest,arrays,records,vocab,observed=bundle
    manifest=copy.deepcopy(manifest); arrays=copy.deepcopy(arrays); records=copy.deepcopy(records)
    if attack=='direction':
        arrays['directions'][0]=1
    elif attack=='ids':
        arrays['topk_ids'][0,1]=arrays['topk_ids'][0,0]
    elif attack=='csr':
        arrays['subg_node_ptr'][-1]+=1
    elif attack=='capability':
        manifest['capabilities']['subgraph_features']=False
    elif attack=='mask':
        records[0]['evidence_mask'][3]=0
    else:
        records[0]['grounded_pcst_version']='v1'
    with pytest.raises(CacheError):
        write_cache(tmp_path/'invalid',manifest,arrays,records,vocab,observed)


def test_query_direction_checked_against_trusted_query_index(bundle):
    directory,manifest,arrays,records,vocab,observed=bundle
    with pytest.raises(CacheError,match='direction'):
        validate_cache(directory,manifest,observed,{'MOCK:0:0':(0,0,1)})
