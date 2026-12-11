import copy
import pytest
import torch
from phase05_helpers import official,config
from experiments.motif_pcst_krlm_s3.src.krlm_official_adapter import official_attention_class


@pytest.mark.parametrize('gqa',[False,True])
@pytest.mark.parametrize('all_false',[False,True])
def test_real_attention_masked_garbage_exact_forward_and_grad(gqa,all_false):
    cfg=config(gqa); cfg.structure_fq=1
    model=official_attention_class(official().llama)(cfg,0,64,True)
    hidden=torch.randn(2,5,128,requires_grad=True)
    memory=torch.randn(2,50,64,requires_grad=True)
    mask=torch.zeros(2,50,dtype=torch.bool)
    if not all_false:
        mask[:,:43]=True  # Mode A 40+3 valid summaries, seven padded slots
    zero=torch.where(mask[...,None],memory,torch.zeros_like(memory)).detach().requires_grad_(True)
    garbage=zero.detach().clone(); garbage[~mask]=torch.randn_like(garbage[~mask])*1e4; garbage.requires_grad_(True)
    def run(mem):
        model.zero_grad(set_to_none=True)
        if hidden.grad is not None: hidden.grad.zero_()
        output=model(hidden,position_ids=torch.arange(5)[None],structure_embeddings=mem,memory_valid_mask=mask)[0]
        output.square().sum().backward()
        grads={n:p.grad.clone() if p.grad is not None else None for n,p in model.named_parameters()}
        return output.detach(),grads,hidden.grad.clone(),mem.grad.clone()
    a,ga,ha,ma=run(zero); b,gb,hb,mb=run(garbage)
    assert torch.equal(a,b) and (a-b).abs().max().item()==0.
    assert torch.equal(ha,hb) and torch.equal(ma,mb)
    assert all((ga[n] is None and gb[n] is None) or torch.equal(ga[n],gb[n]) for n in ga)
    assert torch.count_nonzero(mb[~mask])==0 and torch.isfinite(b).all()


def test_mha_wrapper_matches_unmodified_official_attention():
    cfg=config(False); cfg.structure_fq=1
    original=official().llama.LlamaAttention(cfg,0,64).eval()
    adapted=official_attention_class(official().llama)(cfg,0,64,True).eval()
    adapted.load_state_dict(original.state_dict())
    x=torch.randn(2,5,128); memory=torch.randn(2,50,64)
    causal=torch.zeros(2,1,5,5).masked_fill(torch.ones(5,5,dtype=torch.bool).triu(1),-torch.inf)
    kwargs=dict(position_ids=torch.arange(5)[None],attention_mask=causal,structure_embeddings=memory)
    assert torch.equal(original(x,**kwargs)[0],adapted(x,**kwargs)[0])
