import json
import torch
from experiments.motif_pcst_krlm_s3.src.path_tree_encoder import MotifPathTreeEncoder
from experiments.motif_pcst_krlm_s3.src.hybrid_memory import ResidualHybridMemory
from experiments.motif_pcst_krlm_s3.src.krlm_adapter import MockKRLAttention, structure_anchor_kl


def assert_grad(module,nonzero):
    for name,p in module.named_parameters():
        assert p.grad is not None, name+' missing grad'
        assert torch.isfinite(p.grad).all(), name+' nonfinite grad'
        assert bool(torch.count_nonzero(p.grad)) == nonzero, name+' incorrect zero/nonzero gradient'


def test_three_phase_precise_gradient_contract(paths):
    encoder=MotifPathTreeEncoder(8,12)
    memory=ResidualHybridMemory(8,12)
    adapter=MockKRLAttention(16,8)
    for name,p in adapter.named_parameters():
        p.requires_grad_('structure_' in name)
    parameters=list(encoder.parameters())+list(memory.parameters())+[p for p in adapter.parameters() if p.requires_grad]
    optimizer=torch.optim.SGD(parameters,lr=.1)
    candidates=torch.randn(2,50,8,requires_grad=True)
    hidden=torch.randn(2,5,16)
    valid=paths['hop_mask'].any(-1).any(-1)
    def step(mask):
        optimizer.zero_grad(set_to_none=True)
        z=encoder(**paths)
        output=adapter(hidden,memory(candidates,z,mask))
        loss=output.square().sum()+output.sum()*.1
        loss.backward()
        assert candidates.grad is None
        assert paths['nodes'].grad is None and paths['relations'].grad is None
        return loss
    assert torch.equal(memory.alpha,torch.zeros_like(memory.alpha))
    step(valid)
    assert torch.count_nonzero(memory.alpha.grad)>0
    assert_grad(memory.projection,False); assert_grad(encoder,False)
    for name,p in adapter.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.count_nonzero(p.grad)>0
    optimizer.step()
    assert torch.count_nonzero(memory.alpha)>0
    step(valid)
    assert_grad(encoder,True); assert_grad(memory,True)
    optimizer.step()
    before={n:p.detach().clone() for n,p in adapter.named_parameters() if p.requires_grad}
    step(torch.zeros_like(valid))
    assert_grad(encoder,False); assert_grad(memory,False)
    assert all(torch.isfinite(p.grad).all() for p in parameters if p.grad is not None)
    optimizer.step()
    assert any(not torch.equal(before[n],p) for n,p in adapter.named_parameters() if p.requires_grad)
    assert all(torch.isfinite(p).all() for p in parameters)
    print('Step0: alpha/adapter nonzero, encoder/Wp/bp exact zero; Step1: all nonzero; K1+: plugin exact zero, adapter updates')


def test_single_direction_structure_anchor():
    language=torch.randn(2,50,requires_grad=True)
    structure=torch.randn(2,50,requires_grad=True)
    structure_anchor_kl(language,structure).backward()
    assert language.grad is not None and torch.count_nonzero(language.grad)>0
    assert structure.grad is None
