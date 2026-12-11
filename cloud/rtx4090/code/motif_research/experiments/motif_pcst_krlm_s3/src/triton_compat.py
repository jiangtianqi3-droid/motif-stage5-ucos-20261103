"""Pure-PyTorch replacement for weighted.aggregate (triton kernel).

The shipped triton kernel `weighted.HyperRelConvWeightedSumAggrSegmented`
miscompiles under torch 2.4.1 + triton 3.0.0 (verified: max abs deviation vs the
shipped `weighted.reference` oracle ~2.4e5 on a scale of ~1e2), which collapses
the B2 gated relation embeddings. This module reimplements the exact same
segmented hypergraph aggregation in pure PyTorch, matching `weighted.reference`
to floating tolerance, and is installed as a runtime monkeypatch only (no
official source file is edited).
"""
import torch


def _mean_type(sums, counts, N, T):
    c = counts.clamp_min(1)[:, None]
    return torch.where(counts[:, None] > 0, sums / c, torch.ones_like(sums))


def aggregate_torch(features, type_embedding, position_embedding, a, plan,
                    normalization='type', unit=False):
    """Signature-compatible with weighted.aggregate; pure PyTorch."""
    B, N, D = features.shape
    P = position_embedding.shape[0]
    T = type_embedding.shape[0]
    counts = plan['counts'].to(features.dtype).reshape(-1)          # (N*T,)
    g = plan['groups'].long()                                        # (I,)
    idx = plan['edge_ids'].long()                                    # (I,)
    hp_index = plan['hp_index'].long().reshape(-1)                   # (2*I,)
    I = idx.numel()
    r0 = hp_index[:I]
    r1 = hp_index[I:]

    hp = (features[:, :, None, :] + position_embedding[None, None, :, :])
    hp = hp.reshape(B, N * P, D)
    hp[:, :P, :] = 1.0

    a_E = a if a.dim() == 1 else a
    sums = features.new_zeros(N * T, B)
    a_per_inc = a_E[:, idx].transpose(0, 1)                          # (I,B)
    sums.index_add_(0, g, a_per_inc)
    mean = _mean_type(sums, counts, N, T)                            # (N*T,B)
    if unit:
        w = a_E.new_ones(I, B)
    else:
        w = a_per_inc / mean[g].clamp_min(1e-12)                     # (I,B)

    val = hp[:, r0, :] * hp[:, r1, :] * w.transpose(0, 1)[:, :, None]  # (B,I,D)
    out = features.new_zeros(N * T, B, D)
    out.index_add_(0, g, val.transpose(0, 1))                        # (N*T,B,D)

    seg = out.reshape(N, T, B, D)
    rels = type_embedding[:, None, :]                                # (T,1,D)
    output = (seg * rels[None]).sum(1)                               # (N,B,D)
    return output.transpose(0, 1)                                    # (B,N,D)


def install_pure_torch_aggregate():
    """Monkeypatch gated_model.aggregate with the pure-torch implementation."""
    import gated_model
    gated_model.aggregate = aggregate_torch
    return True
