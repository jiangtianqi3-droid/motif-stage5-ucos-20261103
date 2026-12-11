"""Frozen, entity-only residual degree calibration, with exact alpha=0 fallback.

The archived Triton implementation receives at stored edge_index[0] and sends
from edge_index[1]. This convention is preserved. The ordinary PyG path uses
the opposite convention. Degrees are computed for the actually used operator.
All production graphs have complete explicit inverse pairs, so effective input
degree equals stored incoming degree; relation labels are never flipped here.
"""
import types
import torch
from motif.util import coo_to_csr

ZERO = dict(kind='B0', alpha=0.0, gamma=0.5)

def edge_sum(input, relation, edge_index, edge_type, backend='triton', edge_weight=None,
             orientation='triton'):
    n = input.shape[1]
    if backend == 'triton':
        from motif.rspmm.triton_rspmm import RelConvSumAggr
        assert edge_weight is None or bool((edge_weight == 1).all()), 'Triton ignores edge weights'
        rowptr, indices, types_ = coo_to_csr(edge_index[0], edge_index[1], edge_type, n)
        x = input.transpose(0, 1).flatten(1)
        r = relation.transpose(0, 1).flatten(1)
        out = RelConvSumAggr.apply(x, rowptr, indices, n, types_, r, 0)
        return out.view(n, input.shape[0], -1).transpose(0, 1)
    assert backend == 'torch'
    receiver, sender = edge_index if orientation == 'triton' else edge_index.flip(0)
    out = torch.zeros_like(input)
    # Bound edge tensors even in diagnostics on large graphs.
    for at in range(0, len(edge_type), 2048):
        sl = slice(at, at + 2048)
        msg = input[:, sender[sl]] * relation[:, edge_type[sl]]
        if edge_weight is not None:
            msg = msg * edge_weight[sl][None, :, None]
        out.index_add_(1, receiver[sl], msg)
    return out

def normalized_sum(input, relation, edge_index, edge_type, config, backend, orientation, edge_weight=None, raw=None):
    receiver, sender = edge_index if orientation == 'triton' else edge_index.flip(0)
    n = input.shape[1]
    inc = torch.bincount(receiver, minlength=n).to(input.dtype).clamp_min(1)
    gamma, kind = config['gamma'], config['kind']
    if kind == 'D2':
        total = (torch.bincount(receiver, minlength=n) + torch.bincount(sender, minlength=n)).to(input.dtype).clamp_min(1)
        scale = total.pow(-gamma / 2)
        return edge_sum(input * scale[None, :, None], relation, edge_index, edge_type,
                        backend, edge_weight, orientation) * scale[None, :, None]
    if raw is None:
        raw = edge_sum(input, relation, edge_index, edge_type, backend, edge_weight, orientation)
    if kind == 'D1':
        scale = inc.pow(-gamma)
    elif kind == 'D3':
        # log base 2 ensures degree one has scale one; degree zero is clamped safely.
        scale = (torch.log1p(inc) / torch.log(inc.new_tensor(2.0))).pow(-gamma)
    else:
        raise ValueError(kind)
    return raw * scale[None, :, None]

def install(model, config=None, observer=None, backend=None):
    """Patch only the six entity forward methods; no learned modules or state keys."""
    config = dict(ZERO if config is None else config)
    for ix, layer in enumerate(model.entity_model.layers):
        if not hasattr(layer, '_stage6_original_forward'):
            layer._stage6_original_forward = layer.forward
            layer.forward = types.MethodType(_forward, layer)
        layer.stage6_config = config
        layer.stage6_observer = observer
        layer.stage6_index = ix
        layer.stage6_backend = backend
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model

def _forward(self, input, query, boundary, edge_index, edge_type, size, edge_weight=None):
    cfg, observer = self.stage6_config, self.stage6_observer
    if cfg['alpha'] == 0:
        # Preserve the full original path, summation order, boundary addition and update.
        result = self._stage6_original_forward(input, query, boundary, edge_index, edge_type, size, edge_weight)
        if observer is None:
            return result
    else:
        result = None
    assert self.project_relations and self.message_func == 'distmult' and self.aggregate_func == 'sum'
    relation = self.relation_projection(self.relation)
    orientation = 'triton' if self.use_triton else 'pyg'
    backend = self.stage6_backend or ('triton' if self.use_triton else 'torch')
    raw = edge_sum(input, relation, edge_index, edge_type, backend, edge_weight, orientation)
    if cfg['alpha']:
        norm = normalized_sum(input, relation, edge_index, edge_type, cfg, backend, orientation, edge_weight, raw)
        calibrated = raw + cfg['alpha'] * (norm - raw)
    else:
        calibrated = raw
    aggregate = calibrated + boundary
    if result is None:
        result = self.update(aggregate, input)
    if observer is not None:
        observer(self.stage6_index, input, relation, boundary, edge_index, edge_type,
                 raw, calibrated, aggregate, result, self, orientation)
    return result
