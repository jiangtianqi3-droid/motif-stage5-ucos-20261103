import json
from pathlib import Path
import numpy as np
import pytest
import torch
from experiments.motif_pcst_krlm_s3.src.hybrid_memory import ResidualHybridMemory, SlotSplitHybridMemory
from experiments.motif_pcst_krlm_s3.src.krlm_adapter import MockKRLAttention, inject_structure_memory
from experiments.motif_pcst_krlm_s3.src.margin_fusion import MarginGatedFusion
from experiments.motif_pcst_krlm_s3.src.cache_inputs import encoder_inputs
from experiments.motif_pcst_krlm_s3.src.path_tree_encoder import MotifPathTreeEncoder


def test_mode_b_candidate_slot_order_is_identity():
    base=torch.arange(50*8,dtype=torch.float32).reshape(1,50,8)
    memory=ResidualHybridMemory(8,12)
    out=memory(base,torch.randn(1,50,12),torch.ones(1,50,dtype=torch.bool))
    assert out.shape==base.shape and torch.equal(out,base)


@pytest.mark.parametrize('k1,k2',sorted(SlotSplitHybridMemory.ALLOWED))
def test_mode_a_capacity_right_padding_mask_and_gradient(k1,k2):
    memory=SlotSplitHybridMemory(8,12,k1,k2)
    base=torch.randn(2,50,8); z=torch.randn(2,10,12,requires_grad=True)
    mask=torch.zeros(2,10,dtype=torch.bool); mask[:,[1,3]]=True
    out,valid=memory(base,z,mask)
    assert out.shape==(2,50,8) and valid.shape==(2,50)
    assert valid[:,:k1].all()
    count=min(2,k2)
    assert valid[:,k1:k1+count].all() and not valid[:,k1+count:].any()
    assert torch.equal(out[:,k1+count:],torch.zeros_like(out[:,k1+count:]))
    attention=MockKRLAttention(16,8)
    before=attention(torch.ones(2,3,16),out,valid)
    altered=out.clone(); altered[~valid]=10000
    assert torch.equal(before,attention(torch.ones(2,3,16),altered,valid))
    before.square().sum().backward()
    assert memory.type_embeddings.grad is not None
    if k2:
        assert z.grad is not None and torch.count_nonzero(z.grad)>0


def test_margin_gate_anonymous_exact_structure_fallback():
    structure=torch.randn(2,50)
    language=torch.randn(2,50)
    out,gamma=MarginGatedFusion()(structure,language,torch.tensor([0.,1.]),torch.tensor([20.,32.]),torch.tensor([False,True]))
    assert gamma[0]==0 and torch.equal(out[0],structure[0])
    assert 0<gamma[1]<=.5


def test_official_hook_refuses_missing_memory_mask_support():
    endpoint=torch.nn.Linear(8,8)
    with pytest.raises(ValueError,match='padding'):
        with inject_structure_memory(endpoint,torch.randn(1,50,8),torch.zeros(1,50,dtype=torch.bool)):
            pass


def local_path(value):
    return Path(value.replace('/mnt/d/','D:/',1))


def test_real_cache_slots_and_encoder_end_to_end():
    root=Path(__file__).resolve().parents[1]
    index=json.loads((root/'results/real_cache_index.json').read_text(encoding='utf-8'))
    assert len(index['exports'])==4, 'real exports required; this check cannot silently skip'
    for entry in index['exports']:
        directory=local_path(entry['cache'])
        with np.load(directory/'struct_cache.npz',allow_pickle=False) as z:
            arrays={key:z[key] for key in z.files}
        records=[json.loads(line) for line in (directory/'pcst_evidence.jsonl').read_text(encoding='utf-8').splitlines()]
        data=encoder_inputs(arrays,records)
        encoder=MotifPathTreeEncoder(arrays['topk_embs'].shape[-1],12,use_tree_gnn=True)
        encoded=encoder(**data)
        mask=torch.tensor([r['evidence_mask'] for r in records]).bool()
        assert torch.equal(encoded[~mask],torch.zeros_like(encoded[~mask]))
        memory=ResidualHybridMemory(arrays['topk_embs'].shape[-1],12)
        base=torch.from_numpy(arrays['topk_embs'])
        assert torch.equal(memory(base,encoded,mask),base)
        assert arrays['topk_ids'].shape==(len(records),50)
