"""Audited interface: structure_embeddings [B,K,d]; independent of Transformers.

MockKRLAttention reproduces the audited joint attention topology, not a KRLM
experiment. Runtime hook only supports fully valid slots in official attention.
Masked variants need the independent attention wrapper (Phase 1).
"""
import math
from contextlib import contextmanager
import torch
from torch import nn
from torch.nn import functional as F
from .hybrid_memory import binary_mask


class MockKRLAttention(nn.Module):
    def __init__(self, hidden_dim, embedding_dim, num_heads=2):
        super().__init__()
        if hidden_dim % num_heads or embedding_dim % num_heads:
            raise ValueError('head dimensions must divide both representations')
        self.num_heads = num_heads
        self.head_dim, self.mem_head_dim = hidden_dim // num_heads, embedding_dim // num_heads
        self.q_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.o_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.structure_q_proj = nn.Linear(hidden_dim, embedding_dim, bias=False)
        self.structure_v_proj = nn.Linear(embedding_dim, hidden_dim, bias=False)

    def forward(self, hidden_states, structure_embeddings, memory_mask=None):
        b, length, hidden = hidden_states.shape
        k = structure_embeddings.shape[1]
        def heads(x, dim):
            return x.reshape(b, -1, self.num_heads, dim).transpose(1, 2)
        q = heads(self.q_proj(hidden_states), self.head_dim)
        key = heads(self.k_proj(hidden_states), self.head_dim)
        value = heads(self.v_proj(hidden_states), self.head_dim)
        sq = heads(self.structure_q_proj(hidden_states), self.mem_head_dim)
        sk = heads(structure_embeddings, self.mem_head_dim)
        sv = heads(self.structure_v_proj(structure_embeddings), self.head_dim)
        memory_logits = sq @ sk.transpose(-1, -2) / math.sqrt(self.head_dim)
        if memory_mask is not None:
            memory_logits = memory_logits.masked_fill(~binary_mask(memory_mask)[:, None, None, :], -torch.inf)
        token_logits = q @ key.transpose(-1, -2) / math.sqrt(self.head_dim)
        causal = torch.ones(length, length, dtype=torch.bool, device=q.device).triu(1)
        token_logits = token_logits.masked_fill(causal, -torch.inf)
        weights = torch.cat((memory_logits, token_logits), -1).softmax(-1, dtype=torch.float32).to(q.dtype)
        out = weights @ torch.cat((sv, value), -2)
        return self.o_proj(out.transpose(1, 2).reshape(b, length, hidden))


@contextmanager
def inject_structure_memory(llm, memory, memory_mask=None):
    """Non-invasive pre-hook for actual LlamaForKGReasoning.forward keyword.

    No detach of memory: gradients must reach alpha/encoder. Refuses unsupported
    padding and broken native checkpoint path instead of silently ignoring masks.
    """
    if memory_mask is not None and not bool(binary_mask(memory_mask).all()):
        raise ValueError('official KRL attention has no memory padding mask; use independent wrapper')
    if getattr(getattr(llm, 'model', None), 'gradient_checkpointing', False) and llm.training:
        raise ValueError('official checkpoint path loses structure_embeddings')
    def hook(module, args, kwargs):
        kwargs = dict(kwargs, structure_embeddings=memory)
        return args, kwargs
    handle = llm.register_forward_pre_hook(hook, with_kwargs=True)
    try:
        yield llm
    finally:
        handle.remove()


def structure_anchor_kl(language_logits, frozen_structure_logits):
    return F.kl_div(F.log_softmax(language_logits, -1),
                    F.softmax(frozen_structure_logits.detach(), -1), reduction='batchmean')
