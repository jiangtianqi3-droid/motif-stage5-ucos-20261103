"""Masked directed path encoder and optional two-layer graph message passing."""
import torch
from torch import nn
from .hybrid_memory import binary_mask


def masked_pool(values, logits, mask, axis):
    mask = binary_mask(mask)
    axis = axis % logits.ndim  # values has one extra trailing feature axis
    # Finite sentinel + explicit normalization handles empty rows exactly.
    weights = logits.masked_fill(~mask, torch.finfo(logits.dtype).min).softmax(axis)
    weights = weights * mask.to(weights.dtype)
    weights = weights / weights.sum(axis, keepdim=True).clamp_min(torch.finfo(weights.dtype).tiny)
    return (values * weights.unsqueeze(-1)).sum(axis)


class MotifPathTreeEncoder(nn.Module):
    """nodes [B,K,P,4,d], relations [B,K,P,3,d], hop_mask [B,K,P,3].

    Paths run from query head to candidate using only observed directed edges;
    the hypothesized closing edge is never an input edge. No ID embedding table.
    """
    def __init__(self, embedding_dim, hidden_dim, use_tree_gnn=False):
        super().__init__()
        self.embedding_dim, self.hidden_dim = embedding_dim, hidden_dim
        self.use_tree_gnn = use_tree_gnn
        self.edge = nn.Linear(3 * embedding_dim + 3, hidden_dim)
        self.relation_attention = nn.Linear(embedding_dim, hidden_dim, bias=False)
        self.hop_attention = nn.Linear(hidden_dim, 1, bias=False)
        self.path_attention = nn.Linear(hidden_dim, 1, bias=False)
        if use_tree_gnn:
            self.tree_input = nn.Linear(embedding_dim, hidden_dim)
            self.tree_messages = nn.ModuleList([nn.Linear(hidden_dim + embedding_dim, hidden_dim) for _ in range(2)])
            self.tree_updates = nn.ModuleList([nn.Linear(2 * hidden_dim, hidden_dim) for _ in range(2)])

    def tree_encode(self, graph):
        """graph: node_embs [N,d], edge_index [2,E], rel_embs [E,d].

        Edges must be the actual S_q observation edges, not hypothesized edges.
        Caller supplies path_nodes [B,K,P,4] mapping into this disjoint union.
        """
        h = self.tree_input(graph['node_embs'].detach()).tanh()
        edge_index = graph['edge_index']
        src, dst = edge_index
        rel = graph['rel_embs'].detach()
        for message, update in zip(self.tree_messages, self.tree_updates):
            aggregate = torch.zeros_like(h)
            degree = h.new_zeros(len(h), 1)
            if src.numel():
                aggregate.index_add_(0, dst, message(torch.cat((h[src], rel), -1)).tanh())
                degree.index_add_(0, dst, h.new_ones(len(src), 1))
            h = update(torch.cat((h, aggregate / degree.clamp_min(1)), -1)).tanh()
        return h

    def forward(self, nodes, relations, grounding, deg_quantile, hop_mask, tree=None):
        if nodes.shape[-2:] != (4, self.embedding_dim) or relations.shape[-2:] != (3, self.embedding_dim):
            raise ValueError('paths must have 1-3 hops padded to 3')
        mask = binary_mask(hop_mask)
        if mask.shape != relations.shape[:-1] or nodes.shape[:-2] != relations.shape[:-2]:
            raise ValueError('path mask shape mismatch')
        # Prefix masks only; reject holes rather than joining disconnected hops.
        if bool((mask[..., 1:] & ~mask[..., :-1]).any()):
            raise ValueError('non-prefix path mask')
        nm = torch.cat((mask[..., :1], mask), -1)
        nodes = torch.where(nm.unsqueeze(-1), nodes.detach(), torch.zeros_like(nodes))
        relations = torch.where(mask.unsqueeze(-1), relations.detach(), torch.zeros_like(relations))
        deg = torch.where(nm, deg_quantile.detach(), torch.zeros_like(deg_quantile))
        ground = torch.where(mask, grounding.detach().unsqueeze(-1).expand_as(mask), torch.zeros_like(mask, dtype=nodes.dtype))
        features = torch.cat((nodes[..., :-1, :], relations, nodes[..., 1:, :],
                              ground.unsqueeze(-1), deg[..., :-1, None], deg[..., 1:, None]), -1)
        edge = self.edge(features).tanh()
        logits = self.hop_attention((edge + self.relation_attention(relations)).tanh()).squeeze(-1)
        paths = masked_pool(edge, logits, mask, -1)
        path_mask = mask.any(-1)
        if self.use_tree_gnn:
            if tree is None:
                raise ValueError('tree GNN enabled but S_q is missing')
            encoded = self.tree_encode(tree)
            ix = tree['path_nodes']
            if ix.shape != nm.shape:
                raise ValueError('tree path mapping mismatch')
            if bool(((ix < 0) & nm).any()) or bool(((ix >= len(encoded)) & nm).any()):
                raise ValueError('tree path node index out of bounds')
            safe_ix = torch.where(nm, ix, torch.zeros_like(ix))
            values = encoded[safe_ix] if len(encoded) else nodes.new_zeros(*nm.shape, self.hidden_dim)
            values = torch.where(nm.unsqueeze(-1), values, torch.zeros_like(values))
            paths = paths + values.sum(-2) / nm.sum(-1, keepdim=True).clamp_min(1)
        result = masked_pool(paths, self.path_attention(paths).squeeze(-1), path_mask, -1)
        # Even learned biases cannot move no-path candidates away from zero.
        return torch.where(path_mask.any(-1).unsqueeze(-1), result, torch.zeros_like(result))
