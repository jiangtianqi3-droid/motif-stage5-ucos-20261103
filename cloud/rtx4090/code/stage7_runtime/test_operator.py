"""Independent edge enumeration tests plus the actual frozen fused path."""
import types
import numpy as np
import torch
from torch_geometric.data import Data
from motif.layers import GeneralizedRelationalConv
from calibration import factors,query_alpha,install,ZERO
from entity_normalization import edge_sum,normalized_sum
from s7util import ROOT,dump,now

@torch.no_grad()
def main():
    torch.manual_seed(7117)
    e=torch.tensor([[0,0,0,1,2,2],[1,1,2,2,0,3]],device='cuda');r=torch.tensor([0,1,0,0,1,0],device='cuda')
    n=5;X=torch.randn(2,n,4,device='cuda');R=torch.randn(2,2,4,device='cuda');errors=[]
    for orientation in ['triton','pyg']:
        v,u=e if orientation=='triton' else e.flip(0)
        for cfg in [dict(kind='D-Sender',gamma=.75,anchor=False),dict(kind='D-Asym',gamma1=.5,gamma2=.15,anchor=True),dict(kind='D2',gamma=.5,anchor=True),dict(kind='D1',gamma=.5,anchor=True)]:
            a,b,z,stat=factors(e,n,cfg,orientation=orientation)
            got=edge_sum(X*a[None,:,None],R,e,r,'torch',orientation=orientation)*b[None,:,None]
            ref=torch.zeros_like(X)
            # Direct edge enumeration is independent of CSR aggregation.
            for j in range(len(r)):ref[:,v[j]]+=X[:,u[j]]*R[:,r[j]]*(a[u[j]]*b[v[j]])
            err=float((got-ref).abs().max());assert err<2e-6;errors.append(err)
            if cfg['anchor']:assert abs(stat['effective_edge_mean']-1)<2e-7
            if orientation=='triton':
                fused=edge_sum(X*a[None,:,None],R,e,r,'triton')*b[None,:,None]
                assert float((fused-ref).abs().max())<2e-6
    # Legacy D2 is bitwise compatible with the previous operator.
    cfg=dict(kind='D2',gamma=.5,alpha=.4,anchor=False)
    a,b,_,_=factors(e,n,cfg)
    got=edge_sum(X*a[None,:,None],R,e,r,'triton')*b[None,:,None]
    old=normalized_sum(X,R,e,r,cfg,'triton','triton')
    assert torch.equal(got,old)
    # Hard gate boundary and source direction; no degree dependence on answer.
    z=torch.tensor([-2.,0.,.5,1.,2.],device='cuda')
    g=dict(alpha=.5,gate=dict(amax=.5,tau=.5,mode='hard',kappa=0.))
    assert query_alpha(z,g).tolist()==[0.,0.,0.,.5,.5]
    # Empty edges, zero degree and repeated/multi-relation edges all stay finite.
    for edge in [e,e[:,:0]]:
        for kind in ['D1','D2','D2-Formula','D-Sender','D2-L5']:
            a,b,z,_=factors(edge,n,dict(kind=kind,gamma=.5,anchor=True))
            assert torch.isfinite(a).all() and torch.isfinite(b).all() and torch.isfinite(z).all()
    # Native layer alpha0 and L5 last layer exactly preserve boundary/update path.
    class Fake(torch.nn.Module):
        def __init__(self):
            super().__init__();self.entity_model=types.SimpleNamespace()
            self.entity_model.layers=torch.nn.ModuleList([GeneralizedRelationalConv(4,4,1,4,message_func='distmult',aggregate_func='sum',project_relations=True).cuda() for _ in range(6)])
            self.entity_model.bellmanford=lambda *a:None
    m=Fake();d=Data(edge_index=e,num_nodes=n);boundary=torch.randn_like(X);query=torch.randn(2,4,device='cuda')
    layer=m.entity_model.layers[-1];layer.relation=R
    native=layer(X,query,boundary,e,r,(n,n))
    install(m,d,ZERO);zero=layer(X,query,boundary,e,r,(n,n));assert torch.equal(native,zero)
    install(m,d,dict(kind='D2-L5',gamma=.5,alpha=.4,anchor=True))
    last=layer(X,query,boundary,e,r,(n,n));assert torch.equal(native,last)
    # Unfiltered pessimistic candidate-rank ties used for RRF, checked by enumeration.
    scores=torch.tensor([[3.,2.,2.,1.]],device='cuda')
    rank=4-torch.searchsorted(scores.sort().values.contiguous(),scores,right=False)
    assert rank.tolist()==[[1,3,3,4]]
    dump(ROOT/'results/operator_tests.json',dict(passed=True,at=now(),reference_max_error=max(errors),legacy_D2_bitwise_equal=True,
         anchor_mean_tolerance=2e-7,native_alpha0_equal=True,last_layer_equal=True,orientations=['triton','pyg'],hard_threshold_equal=True,empty_duplicate_multirelation=True,RRF_ties=True))
    print('operator tests passed',flush=True)

if __name__=='__main__':main()
