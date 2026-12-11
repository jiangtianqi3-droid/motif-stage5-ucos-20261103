import torch
from experiments.motif_pcst_krlm_s3.src.hybrid_memory import ResidualHybridMemory
from experiments.motif_pcst_krlm_s3.src.krlm_adapter import MockKRLAttention, inject_structure_memory


def test_step0_attention_bitwise_equivalence():
    candidates=torch.randn(2,50,8)
    z=torch.randn(2,50,12)
    mask=torch.randint(0,2,(2,50),dtype=torch.bool)
    memory=ResidualHybridMemory(8,12)
    attention=MockKRLAttention(16,8).eval()
    h=torch.randn(2,7,16)
    augmented=memory(candidates,z,mask)
    native=attention(h,candidates)
    result=attention(h,augmented)
    assert torch.count_nonzero(memory.alpha)==0
    assert torch.equal(augmented,candidates)
    assert torch.equal(result,native), 'max absolute error='+str((result-native).abs().max().item())
    print('Step-0 float32 CPU max_abs_error=',(result-native).abs().max().item())


def test_actual_keyword_hook_and_cleanup():
    class Endpoint(torch.nn.Module):
        def forward(self, hidden_states, structure_embeddings=None):
            return structure_embeddings.sum()+hidden_states.sum()
    endpoint=Endpoint()
    memory=torch.randn(2,50,8,requires_grad=True)
    with inject_structure_memory(endpoint,memory):
        endpoint(hidden_states=torch.zeros(1)).backward()
    assert memory.grad is not None and torch.count_nonzero(memory.grad)>0
    assert len(endpoint._forward_pre_hooks)==0
