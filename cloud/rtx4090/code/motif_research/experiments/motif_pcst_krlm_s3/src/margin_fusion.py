"""Fixed rule in raw score units, never fit with target labels in Phase 0."""
import torch
from torch import nn


class MarginGatedFusion(nn.Module):
    def __init__(self, gamma_max=.5, margin_scale=1., evidence_scale=32.):
        super().__init__()
        if not 0 <= gamma_max <= 1 or margin_scale <= 0 or evidence_scale <= 0:
            raise ValueError('invalid fixed gate settings')
        self.gamma_max, self.margin_scale, self.evidence_scale = gamma_max, margin_scale, evidence_scale

    def forward(self, structure_scores, krlm_scores, margin_12, evidence_count, has_text):
        if structure_scores.shape != krlm_scores.shape or bool((margin_12 < 0).any()):
            raise ValueError('scores must align and margin must be nonnegative')
        gamma = self.gamma_max * torch.exp(-margin_12.detach() / self.margin_scale)
        gamma = gamma * (evidence_count.detach() / self.evidence_scale).clamp(0, 1)
        gamma = torch.where(has_text.bool(), gamma, torch.zeros_like(gamma))
        fused = (1 - gamma.unsqueeze(-1)) * structure_scores + gamma.unsqueeze(-1) * krlm_scores
        return torch.where(has_text.bool().unsqueeze(-1), fused, structure_scores), gamma
