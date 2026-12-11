import copy
import pytest
import torch
from experiments.motif_pcst_krlm_s3.src.path_tree_encoder import MotifPathTreeEncoder
from experiments.motif_pcst_krlm_s3.src.cache_inputs import encoder_inputs


@pytest.mark.parametrize('length',[1,2,3])
def test_lengths_empty_padding_and_evidence_sensitivity(paths,length):
    encoder=MotifPathTreeEncoder(8,12)
    mask=torch.zeros_like(paths['hop_mask']); mask[:,:12,0,:length]=True
    data=dict(paths,hop_mask=mask)
    result=encoder(**data)
    assert result.shape==(2,50,12) and torch.isfinite(result).all()
    assert torch.equal(result[:,12:],torch.zeros_like(result[:,12:]))
    altered=dict(data,nodes=data['nodes'].detach().clone(),relations=data['relations'].detach().clone())
    node_mask=torch.cat((mask[...,:1],mask),-1)
    altered['nodes'][~node_mask]=1e12; altered['relations'][~mask]=-1e12
    assert torch.equal(result,encoder(**altered)), 'padding leaked into real paths'
    altered['relations'][:,:12,0,0]+=2
    assert not torch.equal(result[:,:12],encoder(**altered)[:,:12])


def test_tree_switch_real_connectivity_and_empty_zero(bundle):
    _,_,arrays,records,_,_=bundle
    data=encoder_inputs(arrays,records)
    encoder=MotifPathTreeEncoder(8,12,use_tree_gnn=True)
    result=encoder(**data)
    assert torch.isfinite(result).all()
    assert torch.equal(result[:,4:],torch.zeros_like(result[:,4:]))
    changed=copy.deepcopy(data)
    changed['tree']['rel_embs'][0]+=5
    assert not torch.equal(result[:,3],encoder(**changed)[:,3])
    result.square().sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in encoder.tree_messages.parameters())


def test_nonprefix_mask_rejected(paths):
    paths['hop_mask'][0,0,0]=torch.tensor([True,False,True])
    with pytest.raises(ValueError,match='prefix'):
        MotifPathTreeEncoder(8,12)(**paths)
