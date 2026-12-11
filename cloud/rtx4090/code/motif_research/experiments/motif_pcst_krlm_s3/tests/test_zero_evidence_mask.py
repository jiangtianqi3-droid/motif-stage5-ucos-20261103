import pytest
import torch
from experiments.motif_pcst_krlm_s3.src.hybrid_memory import ResidualHybridMemory


def test_random_nonzero_gate_and_bias_exact_fallback():
    memory=ResidualHybridMemory(8,12)
    with torch.no_grad():
        memory.alpha.copy_(torch.randn_like(memory.alpha))
        memory.projection.bias.copy_(torch.randn_like(memory.projection.bias))
    e=torch.randn(3,50,8); z=torch.randn(3,50,12)
    mask=torch.randint(0,2,(3,50)).bool()
    result=memory(e,z,mask)
    assert torch.equal(result[~mask],e[~mask])
    assert not torch.equal(result[mask],e[mask])
    optimizer=torch.optim.SGD(memory.parameters(),lr=.1)
    result.square().mean().backward(); optimizer.step()
    assert torch.equal(memory(e,z,mask)[~mask],e[~mask])
    assert torch.isfinite(memory(e,z,mask)).all()


def test_mask_must_be_binary():
    with pytest.raises(ValueError,match='binary'):
        ResidualHybridMemory(8,12)(torch.zeros(1,50,8),torch.zeros(1,50,12),torch.full((1,50),.5))
