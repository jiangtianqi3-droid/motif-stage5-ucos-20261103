"""Observation-only separable edge weights; preserves native entity operator.

Production Triton receiver=edge[0], sender=edge[1]. New d is observation
augmented incoming degree, equal to original total incidence with inverse pairs.
Legacy D2 intentionally retains augmented total and gamma/2 at each endpoint.
"""
import types
import torch
from entity_normalization import edge_sum

ZERO=dict(kind='B0',alpha=0.,gamma=0.,anchor=False)

def factors(edge,n,cfg,dtype=torch.float32,orientation='triton'):
    v,u=edge if orientation=='triton' else edge.flip(0)
    inc=torch.bincount(v,minlength=n).to(dtype)
    d=inc.clamp_min(1)
    one=torch.ones_like(d);kind=cfg['kind'];g=cfg.get('gamma',.5)
    if kind=='B0':a,b=one,one
    elif kind=='U-Scale':a,b=one,one*cfg['c']
    elif kind=='D1':a,b=one,d.pow(-g)
    elif kind in ('D2','D2-L5'):
        total=(inc+torch.bincount(u,minlength=n).to(dtype)).clamp_min(1)
        a=total.pow(-g/2);b=a
    elif kind=='D2-Formula':a=d.pow(-g);b=a
    elif kind=='D-Sender':a,b=d.pow(-g),one
    elif kind=='D-Asym':a,b=d.pow(-cfg['gamma1']),d.pow(-cfg['gamma2'])
    else:raise ValueError(kind)
    mean=(a[u].double()*b[v].double()).mean() if len(u) else a.new_tensor(1.,dtype=torch.float64)
    if cfg.get('anchor'):b=b/(mean.to(dtype)+1e-12)
    actual=(a[u].double()*b[v].double()).mean() if len(u) else mean
    log=torch.log1p(inc)
    z=(log-log.mean())/(log.std(unbiased=False)+1e-6)
    return a,b,z,dict(raw_edge_mean=float(mean),effective_edge_mean=float(actual),degree_mu=float(log.mean()),degree_sigma=float(log.std(unbiased=False)))

def query_alpha(z,cfg):
    if 'gate' not in cfg:return torch.full_like(z,cfg['alpha'])
    c=cfg['gate'];x=z-c['tau']
    return c['amax']*((x>0).to(z.dtype) if c['mode']=='hard' else torch.sigmoid(c['kappa']*x))

def install(m,data,cfg,backend=None):
    a,b,z,stats=factors(data.edge_index,data.num_nodes,cfg)
    entity=m.entity_model
    if not hasattr(entity,'_s7_original_bellmanford'):
        entity._s7_original_bellmanford=entity.bellmanford
        entity.bellmanford=types.MethodType(_bellmanford,entity)
    entity.s7_z=z;entity.s7_cfg=cfg
    for i,layer in enumerate(entity.layers):
        if not hasattr(layer,'_s7_original_forward'):
            layer._s7_original_forward=layer.forward
            layer.forward=types.MethodType(_forward,layer)
        layer.s7_cfg=cfg;layer.s7_a=a;layer.s7_b=b;layer.s7_index=i
        layer.s7_backend=backend
    m.eval()
    for p in m.parameters():p.requires_grad_(False)
    return stats

def _bellmanford(self,data,h_index,r_index,separate_grad=False):
    # h_index comes from native negative_sample_to_tail, including head queries.
    alpha=query_alpha(self.s7_z[h_index],self.s7_cfg)
    for layer in self.layers:layer.s7_alpha=alpha[:,None,None]
    return self._s7_original_bellmanford(data,h_index,r_index,separate_grad)

def _forward(self,input,query,boundary,edge_index,edge_type,size,edge_weight=None):
    cfg=self.s7_cfg
    if cfg['alpha']==0 or (cfg['kind']=='D2-L5' and self.s7_index==5):
        return self._s7_original_forward(input,query,boundary,edge_index,edge_type,size,edge_weight)
    orientation='triton' if self.use_triton else 'pyg'
    backend=self.s7_backend or ('triton' if self.use_triton else 'torch')
    relation=self.relation_projection(self.relation)
    raw=edge_sum(input,relation,edge_index,edge_type,backend,edge_weight,orientation)
    if cfg['kind'] in ('D1','U-Scale'):
        norm=raw*self.s7_b[None,:,None]
    else:
        norm=edge_sum(input*self.s7_a[None,:,None],relation,edge_index,edge_type,backend,edge_weight,orientation)*self.s7_b[None,:,None]
    aggregate=raw+self.s7_alpha*(norm-raw)+boundary
    return self.update(aggregate,input)
