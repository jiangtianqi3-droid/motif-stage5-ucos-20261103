import copy
import json
from contextlib import nullcontext
import pytest
import torch
from phase05_helpers import tiny,batch
from experiments.motif_pcst_krlm_s3.src.distillation_loss import hybrid_distillation_loss
from experiments.motif_pcst_krlm_s3.src.krlm_official_adapter import simulate_nf4_frozen_linears


@pytest.mark.parametrize('gqa',[False,True])
@pytest.mark.parametrize('reentrant',[False,True])
@pytest.mark.parametrize('precision',['fp32','bf16','fp16'])
def test_checkpoint_output_loss_and_white_gradients(gqa,reentrant,precision):
    device='cpu' if precision=='fp32' else 'cuda'
    assert precision=='fp32' or torch.cuda.is_available(), 'GPU compatibility must not silently skip'
    dtype={'fp32':torch.float32,'bf16':torch.bfloat16,'fp16':torch.float16}[precision]
    plain=tiny(gqa).to(device); checked=copy.deepcopy(plain)
    with torch.no_grad():
        plain.memory.alpha.fill_(.02); checked.memory.alpha.fill_(.02)
    checked.llm.gradient_checkpointing_enable({'use_reentrant':reentrant})
    data=batch(device)
    with torch.no_grad():
        fp32_reference=plain(data).detach()
    values=[]
    for model in (plain,checked):
        with (nullcontext() if precision=='fp32' else torch.autocast(device,dtype=dtype)):
            out=model(data); loss,_=hybrid_distillation_loss(out,data['structure_scores'])
        # Scale both paths equally, including CPU; compare unscaled gradients.
        (loss*256).backward()
        values.append((out.detach(),loss.detach(),{n:p.grad.detach()/256 if p.grad is not None else None for n,p in model.named_parameters() if p.requires_grad}))
    a,b=values
    output_error=float((a[0]-b[0]).abs().max()); loss_error=float(abs(a[1]-b[1])); gradient_error=0.
    for name,grad in a[2].items():
        assert grad is not None and b[2][name] is not None,name
        assert torch.isfinite(grad).all() and torch.isfinite(b[2][name]).all()
        gradient_error=max(gradient_error,float((grad-b[2][name]).abs().max()))
    print(json.dumps(dict(gqa=gqa,reentrant=reentrant,precision=precision,output_error=output_error,
                          loss_error=loss_error,gradient_error=gradient_error,
                          autocast_vs_fp32_error=float((a[0]-fp32_reference).abs().max()))))
    assert output_error==0. and loss_error==0. and gradient_error==0.


@pytest.mark.parametrize('gqa',[False,True])
def test_nf4_codebook_simulation_backward(gqa):
    model=tiny(gqa).cuda()
    assert simulate_nf4_frozen_linears(model.llm)>0
    with torch.autocast('cuda',dtype=torch.float16):
        out=model(batch('cuda')); loss,_=hybrid_distillation_loss(out,batch('cuda')['structure_scores'])
    (loss*256).backward()
    assert torch.isfinite(loss) and model.memory.alpha.grad is not None
    assert torch.count_nonzero(model.memory.alpha.grad)>0
