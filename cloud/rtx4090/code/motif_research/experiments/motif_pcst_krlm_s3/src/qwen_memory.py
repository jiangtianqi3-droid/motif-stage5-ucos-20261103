"""Qwen2 eager attention with KRLM-style joint token and structure attention.

This adapter targets Transformers 4.45.2 and full-sequence candidate scoring.
"""

from contextvars import ContextVar
from math import sqrt
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F
from transformers.models.qwen2.modeling_qwen2 import Qwen2Attention, apply_rotary_pos_emb, repeat_kv

from .distillation_loss import freeze_and_allow
from .hybrid_memory import ResidualHybridMemory
from .path_tree_encoder import MotifPathTreeEncoder
from .phase05_tiny_model import OfficialTinyClosure, install_native_sum_backend


MEMORY = ContextVar("qwen_structure_memory", default=None)


class QwenMemoryAttention(Qwen2Attention):
    def __init__(self, native, memory_dim):
        super().__init__(native.config, native.layer_idx)
        self.q_proj, self.k_proj, self.v_proj = native.q_proj, native.k_proj, native.v_proj
        self.o_proj, self.rotary_emb = native.o_proj, native.rotary_emb
        if memory_dim % self.num_key_value_heads:
            raise ValueError("Memory dimension must divide into Qwen KV heads")
        self.memory_head_dim = memory_dim // self.num_key_value_heads
        self.structure_q_proj = nn.Linear(self.hidden_size, self.num_heads * self.memory_head_dim)
        self.structure_v_proj = nn.Linear(memory_dim, self.num_key_value_heads * self.head_dim)
        self.to(native.q_proj.weight.device)

    def forward(
        self, hidden_states, attention_mask=None, position_ids=None, past_key_value=None,
        output_attentions=False, use_cache=False, cache_position=None, position_embeddings=None,
    ):
        context = MEMORY.get()
        if context is None:
            return super().forward(
                hidden_states, attention_mask, position_ids, past_key_value,
                output_attentions, use_cache, cache_position, position_embeddings,
            )
        if use_cache or past_key_value is not None:
            raise ValueError("Structure attention requires use_cache=False")

        memory, valid = context
        batch_size, length, _ = hidden_states.shape

        def heads(tensor, count, width):
            return tensor.reshape(batch_size, -1, count, width).transpose(1, 2)

        query = heads(self.q_proj(hidden_states), self.num_heads, self.head_dim)
        key = heads(self.k_proj(hidden_states), self.num_key_value_heads, self.head_dim)
        value = heads(self.v_proj(hidden_states), self.num_key_value_heads, self.head_dim)
        cos, sin = position_embeddings if position_embeddings is not None else self.rotary_emb(value, position_ids)
        query, key = apply_rotary_pos_emb(query, key, cos, sin)
        key = repeat_kv(key, self.num_key_value_groups)
        value = repeat_kv(value, self.num_key_value_groups)
        token_logits = (query @ key.transpose(-1, -2)) / sqrt(self.head_dim)
        if attention_mask is None:
            causal = torch.ones(length, length, device=query.device, dtype=torch.bool).triu(1)
            token_logits = token_logits.masked_fill(causal, -torch.inf)
        else:
            token_logits = token_logits + attention_mask[..., :length]

        safe_memory = torch.where(valid.unsqueeze(-1), memory, torch.zeros_like(memory))
        structure_query = self.structure_q_proj(hidden_states.float())
        structure_query = heads(structure_query, self.num_heads, self.memory_head_dim)
        structure_key = heads(safe_memory, self.num_key_value_heads, self.memory_head_dim)
        structure_key = repeat_kv(structure_key, self.num_key_value_groups)
        structure_value = heads(self.structure_v_proj(safe_memory), self.num_key_value_heads, self.head_dim)
        structure_value = repeat_kv(structure_value, self.num_key_value_groups)
        structure_logits = (structure_query @ structure_key.transpose(-1, -2)) / sqrt(self.head_dim)
        structure_logits = structure_logits.masked_fill(~valid[:, None, None, :], -torch.inf)
        weights = torch.cat((structure_logits, token_logits.float()), -1).softmax(-1).to(value.dtype)
        weights = F.dropout(weights, p=self.attention_dropout, training=self.training)
        values = torch.cat((structure_value.to(value.dtype), value), -2)
        output = (weights @ values).transpose(1, 2).reshape(batch_size, length, self.hidden_size)
        return self.o_proj(output), weights if output_attentions else None, None


def qwen_injection_layers(config):
    return tuple(range(0, config.num_hidden_layers, 3))


class QwenClosure(OfficialTinyClosure):
    def __init__(self, modules, llm):
        nn.Module.__init__(self)
        self.llm = llm
        self.variant = "K5"
        llm.injected_layer_ids = qwen_injection_layers(llm.config)
        for index in llm.injected_layer_ids:
            layer = llm.model.layers[index]
            layer.self_attn = QwenMemoryAttention(layer.self_attn, memory_dim=64)
        args = SimpleNamespace(device=str(llm.device), dim=64, aggregate_func_nbf="sum", aggregate_func_text="mean")
        config = SimpleNamespace(model=SimpleNamespace(entity_model=dict(
            input_dim=64, hidden_dims=[64, 64], message_func="distmult",
            aggregate_func="sum", short_cut=True, layer_norm=True,
        )))
        self.predictor = modules.prediction.LQLModel(args, config, llm=llm, kgmodel=None)
        install_native_sum_backend(self.predictor.tail_context_retriever)
        self.path_encoder = MotifPathTreeEncoder(64, 32, use_tree_gnn=False)
        self.memory = ResidualHybridMemory(64, 32)
        self.allowlist = freeze_and_allow(self)

    def forward(self, batch, memory_override=None):
        memory, valid = self.memory_inputs(batch) if memory_override is None else memory_override
        if memory is not None and (valid.dtype != torch.bool or valid.shape != memory.shape[:2]):
            raise ValueError("Memory mask must be bool [batch, slots]")
        embedded = self.llm.get_input_embeddings()(batch["token_ids"])
        embedded[:, 1] = self.predictor.up_scaling_ent_rel_graph(batch["head_features"]).to(embedded.dtype)
        state = MEMORY.set((memory, valid) if memory is not None else None)
        try:
            hidden = self.llm.model(
                inputs_embeds=embedded, attention_mask=batch["token_mask"], use_cache=False, return_dict=True,
            ).last_hidden_state
        finally:
            MEMORY.reset(state)

        final_positions = batch["token_mask"].sum(-1) - 1
        rows = torch.arange(len(hidden), device=hidden.device)
        predictor = self.predictor
        predictor.bs = len(hidden)
        entity_tokens = batch["entity_tokens"]
        # The official aggregator projects its whole input table before lookup.
        # Compact the token rows first so the FP32 decoder does not expand the
        # entire frozen BF16 vocabulary for every backward pass.
        token_rows, token_ids = torch.unique(entity_tokens["input_ids"], return_inverse=True)
        text_weight = self.llm.lm_head.weight.detach()[token_rows].float()
        predictor.entity2orgTokens = {
            "input_ids": token_ids, "attention_mask": entity_tokens["attention_mask"],
        }
        predictor.tail_context_retriever.eval()
        return predictor.get_target_embedding(
            text_weight, batch["graph"],
            predictor.down_scaling_hidden(hidden[rows, final_positions].float()),
            batch["relation_features"], batch["head_ids"], batch["query_relations"],
            batch["triples"], predictor.text_aggregator_tail,
        )
