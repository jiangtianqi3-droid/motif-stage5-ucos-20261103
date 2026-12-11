"""Candidate IDs are metadata, never learned vocabulary embeddings."""
import torch
from torch import nn


def binary_mask(mask):
    if not bool(((mask == 0) | (mask == 1)).all()):
        raise ValueError('evidence/slot mask must be binary')
    return mask.bool()


class ResidualHybridMemory(nn.Module):
    def __init__(self, embedding_dim, path_dim, candidate_k=50):
        super().__init__()
        self.candidate_k = candidate_k
        self.alpha = nn.Parameter(torch.zeros(embedding_dim))
        self.projection = nn.Linear(path_dim, embedding_dim)

    def forward(self, candidates, evidence, evidence_mask):
        if candidates.shape[:-1] != evidence.shape[:-1] or candidates.shape[-2] != self.candidate_k:
            raise ValueError('candidate slots must be aligned')
        if evidence_mask.shape != candidates.shape[:-1]:
            raise ValueError('mask shape mismatch')
        mask = binary_mask(evidence_mask)
        # Cache inputs are frozen, even if the caller accidentally enables grad.
        base = candidates.detach()
        residual = self.alpha.tanh() * self.projection(evidence)
        # No post-LayerNorm: mask=0 remains bitwise identical after training.
        # Step-0 identity does NOT guarantee later ranking/MRR preservation:
        # other slots can change shared attention and final decoder scores.
        return torch.where(mask.unsqueeze(-1), base + residual, base)


class SlotSplitHybridMemory(nn.Module):
    ALLOWED = {(50, 0), (45, 5), (40, 10), (35, 15), (30, 20)}

    def __init__(self, embedding_dim, path_dim, k1=40, k2=10):
        super().__init__()
        if (k1, k2) not in self.ALLOWED:
            raise ValueError('unsupported slot ratio')
        self.k1, self.k2 = k1, k2
        self.projection = nn.Linear(path_dim, embedding_dim)
        self.type_embeddings = nn.Parameter(torch.zeros(2, embedding_dim))
        nn.init.normal_(self.type_embeddings, std=.02)

    def forward(self, candidates, evidence, evidence_mask):
        if candidates.shape[1] != 50 or evidence_mask.shape != evidence.shape[:-1]:
            raise ValueError('unaligned input')
        mask = binary_mask(evidence_mask)
        base = candidates.detach()[:, :self.k1] + self.type_embeddings[0]
        extra = candidates.new_zeros(candidates.shape[0], self.k2, candidates.shape[-1])
        valid = torch.zeros(candidates.shape[0], self.k2, dtype=torch.bool, device=candidates.device)
        # Compact valid evidence in input order, then right-pad with exact zeros.
        for b in range(len(candidates)):
            selected = evidence[b, mask[b]][:self.k2]
            n = len(selected)
            if n:
                extra[b, :n] = self.projection(selected) + self.type_embeddings[1]
                valid[b, :n] = True
        return torch.cat((base, extra), 1), torch.cat((torch.ones_like(base[..., 0], dtype=torch.bool), valid), 1)
