"""Synthetic fixtures are exclusively Mock fixtures; never production results."""
import copy
import sys
from pathlib import Path
import numpy as np
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from experiments.motif_pcst_krlm_s3.src.cache_exporter import write_cache
from experiments.motif_pcst_krlm_s3.src.cache_validator import observation_digest


@pytest.fixture(autouse=True)
def deterministic():
    torch.manual_seed(7241)
    np.random.seed(7241)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)


@pytest.fixture
def paths():
    b,k,p,d = 2,50,3,8
    mask = torch.zeros(b,k,p,3,dtype=torch.bool)
    for pi in range(p):
        mask[:,:12,pi,:pi+1] = True
    return dict(nodes=torch.randn(b,k,p,4,d,requires_grad=True),relations=torch.randn(b,k,p,3,d,requires_grad=True),
                grounding=torch.rand(b,k,p),deg_quantile=torch.rand(b,k,p,4),hop_mask=mask)


def mock_bundle():
    q,k,d=1,50,8
    ids=np.arange(k,dtype=np.int64)[None]
    floats=lambda *shape:np.random.default_rng(333).normal(size=shape).astype(np.float32)
    arrays=dict(topk_ids=ids,topk_scores=np.arange(50,0,-1,dtype=np.float32)[None],topk_embs=floats(q,k,d),
                head_embs=floats(q,d),rel_embs=floats(q,d),margin_12=np.ones(q,np.float32),head_ids=np.array([0],np.int64),
                relation_ids=np.array([0],np.int64),directions=np.array([0],np.int64),query_ids=np.array(['MOCK:0:0']),
                subg_node_ptr=np.array([0,3],np.int64),subg_node_ids=np.array([0,2,3],np.int64),subg_node_embs=floats(3,d),
                subg_rel_ptr=np.array([0,4],np.int64),subg_rel_ids=np.array([1,2,5,6],np.int64),subg_rel_embs=floats(4,d))
    facts=[dict(triple=[0,1,2],canonical_fact_id=10,is_inverse=False),dict(triple=[2,2,3],canonical_fact_id=11,is_inverse=False)]
    path=dict(hops=2,facts=[[0,1,2,False],[2,2,3,False]],canonical_fact_ids=[10,11],
              b2_grounding=.6,deg_quantile=[.1,.8,.2],intermediate_nodes=[2])
    records=[dict(query_id='MOCK:0:0',graph_id='MOCK',head_id=0,relation_id=0,prediction_direction=0,num_relations=8,
                  grounded_pcst_version='v2',facts=facts,paths={'3':[path]},evidence_mask=[int(i==3) for i in range(k)],
                  counts=dict(canonical_facts=2,original_directed_facts=2,message_edges=4,paths=1),candidate_policy='observed_only_filter_no_test_siblings')]
    observed={(0,1,2),(2,2,3),(2,5,0),(3,6,2)}
    manifest=dict(graph_name='MOCK',dataset_sha256='a'*64,observation_graph_sha256='b'*64,embedding_source='motif_b2_dstar',
                  backbone_checkpoint_sha256='c'*64,grounded_pcst_version='v2',grounded_pcst_config_hash='d'*64,
                  num_entities=64,num_relations=8,num_queries=1,candidate_k=50,embedding_dim=d,path_max_hops=3,
                  evidence_budget=32,has_entity_text=False,creation_code_commit='MOCK',source_asset_hashes={'fixture':'e'*64},
                  capabilities=dict(entity_features=True,relation_features=True,subgraph_features=True),score_semantics='raw_logits',
                  candidate_policy='observed_only_filter_no_test_siblings',run_kind='mock_unit_test',allowed_observation_sha256=observation_digest(observed))
    vocab=dict(anonymous_graph=True,entities={},relations={},text_coverage_rate=0.)
    return manifest,arrays,records,vocab,observed


@pytest.fixture
def bundle(tmp_path):
    manifest,arrays,records,vocab,observed=mock_bundle()
    directory=write_cache(tmp_path,manifest,arrays,records,vocab,observed)
    return directory,manifest,arrays,records,vocab,observed
