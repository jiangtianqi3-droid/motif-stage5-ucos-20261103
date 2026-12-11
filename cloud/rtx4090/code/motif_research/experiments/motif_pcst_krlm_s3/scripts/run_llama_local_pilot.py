"""Run a frozen LinkSoul Llama-2 NF4 candidate-ranking pilot on a single CUDA GPU."""

import argparse
import copy
import gc
import hashlib
import json
import os
from pathlib import Path
import time
from contextvars import ContextVar

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb, repeat_kv
from bitsandbytes.nn import Linear4bit

from .prepare_llama_local_pilot import REVISION, update, write_json
from ..src.cache_inputs import encoder_inputs
from ..src.cache_validator import sha256, validate_cache
from ..src.distillation_loss import hybrid_distillation_loss
from ..src.hybrid_memory import ResidualHybridMemory
from ..src.path_tree_encoder import MotifPathTreeEncoder


LAB = Path(__file__).resolve().parents[1]
CANDIDATES = 50
MEMORY_DIM = 64
LAYER = 30
SEED = 20261202
ATTENTION_MEMORY = ContextVar("llama_pilot_memory", default=None)


def host_path(path):
    return Path(path.replace("/mnt/d/", "D:/", 1) if os.name == "nt" else path)


def load_graph_rows(tokenizer, entry, count, device="cpu"):
    cache = host_path(entry["cache"])
    proof_path = host_path(entry["proof"])
    proof = json.loads(proof_path.read_text(encoding="utf-8"))
    manifest_path = cache / "manifest.json"
    if sha256(manifest_path) != proof["cache_manifest_sha256"]:
        raise ValueError("Changed frozen cache manifest")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    with np.load(proof_path.parent / "allowed_observation.npz", allow_pickle=False) as npz:
        observed = set(map(tuple, npz["triples"].tolist()))
    _, arrays, records = validate_cache(cache, manifest, observed)
    path_batch = encoder_inputs(arrays, records)
    vocab_path = LAB / "results/phase05_vocab_check" / entry["graph"] / "text_vocab.json"
    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    if len(records) != count or arrays["topk_embs"].shape != (count, CANDIDATES, MEMORY_DIM):
        raise ValueError(f"Expected {count} frozen rows and 50 64-dimensional candidates per graph")
    rows = []
    for row, record in enumerate(records):
        entity = vocab["entities"].get(str(record["head_id"]), {}).get("name", "unknown entity")
        relation = vocab["relations"].get(str(record["relation_id"]), {}).get("name", "unknown relation")
        prompt = f"Graph query: {entity}. Relation: {relation}. Target entity:"
        tokens = tokenizer(prompt, max_length=32, truncation=True, return_tensors="pt")["input_ids"].to(device)
        rows.append(dict(
            graph=entry["graph"], query_id=record["query_id"], direction=record["prediction_direction"], token_ids=tokens,
            candidate_ids=arrays["topk_ids"][row].tolist(),
            candidates=torch.from_numpy(arrays["topk_embs"][row:row+1]).to(device),
            teacher=torch.from_numpy(arrays["topk_scores"][row:row+1]).to(device),
            evidence=torch.tensor([record["evidence_mask"]], dtype=torch.bool, device=device),
            paths={k: v[row:row+1].to(device) for k, v in path_batch.items() if k != "tree"},
        ))
    return rows


def load_queries(tokenizer):
    index = json.loads((LAB / "results/real_cache_index.json").read_text(encoding="utf-8"))
    train, heldout = [], []
    for entry in index["exports"]:
        rows = load_graph_rows(tokenizer, entry, count=4, device="cuda")
        fact_directions = {}
        for sample in rows:
            fact_id, direction = sample["query_id"].rsplit(":", 1)
            if direction != str(sample["direction"]):
                raise ValueError(f"Query ID and prediction direction disagree for {sample['query_id']}")
            fact_directions.setdefault(fact_id, set()).add(direction)
        if len(fact_directions) != 2 or any(directions != {"0", "1"} for directions in fact_directions.values()):
            raise ValueError("Expected two complete forward/inverse fact pairs per graph")
        heldout_fact = next(reversed(fact_directions))
        for sample in rows:
            fact_id = sample["query_id"].rsplit(":", 1)[0]
            (heldout if fact_id == heldout_fact else train).append(sample)
    # Check the residual gradient gates first, with the same order for both arms.
    train.sort(key=lambda row: not bool(row["evidence"].any()))
    if (len(train), len(heldout)) != (8, 8) or not all(bool(row["evidence"].any()) for row in train[:2]):
        raise ValueError("Expected 8 train/8 held-out queries and two evidence rows for the gradient test")
    return train, heldout


class JointMemoryAttention(nn.Module):
    def __init__(self, native):
        super().__init__()
        self.native = native

    def forward(self, hidden_states, position_embeddings, attention_mask,
                past_key_values=None, cache_position=None, **kwargs):
        memory_context = ATTENTION_MEMORY.get()
        if memory_context is None:
            return self.native(hidden_states, position_embeddings, attention_mask, past_key_values,
                               cache_position, **kwargs)
        if past_key_values is not None:
            raise ValueError("This pilot requires use_cache=False")
        native = self.native
        bank, adapter = memory_context
        batch, tokens, width = hidden_states.shape
        head_count = native.config.num_attention_heads
        memory_width = MEMORY_DIM // head_count

        def heads(value, num_heads, head_width):
            return value.reshape(batch, -1, num_heads, head_width).transpose(1, 2)

        query = heads(native.q_proj(hidden_states), head_count, native.head_dim)
        key = heads(native.k_proj(hidden_states), native.config.num_key_value_heads, native.head_dim)
        value = heads(native.v_proj(hidden_states), native.config.num_key_value_heads, native.head_dim)
        query, key = apply_rotary_pos_emb(query, key, *position_embeddings)
        key = repeat_kv(key, native.num_key_value_groups)
        value = repeat_kv(value, native.num_key_value_groups)
        token_scores = (query @ key.transpose(-1, -2)) * native.scaling
        if attention_mask is None:
            mask = torch.ones(tokens, tokens, dtype=torch.bool, device=query.device).triu(1)
            token_scores = token_scores.masked_fill(mask, -torch.inf)
        else:
            token_scores = token_scores + attention_mask[..., :tokens]

        mem_q = heads(adapter.memory_query(hidden_states.float()), head_count, memory_width)
        mem_k = heads(bank, head_count, memory_width)
        mem_v = heads(adapter.memory_value(bank), head_count, native.head_dim)
        memory_scores = (mem_q @ mem_k.transpose(-1, -2)) * native.scaling
        probabilities = torch.cat((token_scores.float(), memory_scores), -1).softmax(-1).to(value.dtype)
        attended = probabilities @ torch.cat((value, mem_v.to(value.dtype)), -2)
        return native.o_proj(attended.transpose(1, 2).reshape(batch, tokens, width)), probabilities


class CandidateRanker(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.memory_query = nn.Linear(hidden_size, MEMORY_DIM, bias=False)
        self.memory_value = nn.Linear(MEMORY_DIM, hidden_size, bias=False)
        self.candidate_query = nn.Linear(hidden_size, MEMORY_DIM)
        self.path_encoder = MotifPathTreeEncoder(MEMORY_DIM, 32)
        self.residual = ResidualHybridMemory(MEMORY_DIM, 32, CANDIDATES)

    def forward(self, llm, row, variant):
        bank = row["candidates"]
        if variant == "K5":
            bank = self.residual(bank, self.path_encoder(**row["paths"]), row["evidence"])
        if llm is None:
            hidden = row["frozen_hidden"]
            weights = (self.memory_query(hidden).unsqueeze(1) @ bank.transpose(1, 2)) / MEMORY_DIM**0.5
            hidden = hidden + (weights.softmax(-1) @ self.memory_value(bank)).squeeze(1)
        else:
            token = ATTENTION_MEMORY.set((bank, self))
            try:
                hidden = llm(input_ids=row["token_ids"], use_cache=False).last_hidden_state[:, -1].float()
            finally:
                ATTENTION_MEMORY.reset(token)
        query = F.normalize(self.candidate_query(hidden), dim=-1)
        normalized = F.normalize(row["candidates"], dim=-1)
        return 4 * (query.unsqueeze(1) @ normalized.transpose(1, 2)).squeeze(1)


def frozen_digest(llm):
    digest = hashlib.sha256()
    for name, parameter in llm.named_parameters():
        if parameter.requires_grad or parameter.grad is not None:
            raise RuntimeError(f"Frozen base trained: {name}")
        digest.update(name.encode())
        raw = parameter.detach().contiguous().view(torch.uint8).cpu().numpy()
        digest.update(memoryview(raw))
    return digest.hexdigest()


def run_arms(llm, train, heldout, hidden_size, output, mode):
    torch.manual_seed(SEED)
    first = CandidateRanker(hidden_size).cuda().eval()
    second = copy.deepcopy(first)
    with torch.no_grad():
        k1 = first(llm, train[0], "K1")
        k5 = second(llm, train[0], "K5")
        equality = float((k1-k5).abs().max())
        if equality > 1e-6 or not torch.isfinite(k5).all():
            raise RuntimeError(f"Step-zero K1/K5 mismatch: {equality}")
    initial = second.residual.alpha.detach().clone()
    history = {}
    predictions = {}
    total = 2 * (len(train) + len(heldout))
    completed = 0
    started = time.monotonic()
    update(output, f"{mode}: K1/K5 comparison", completed, total, started)

    for variant, ranker in (("K5", second), ("K1", first)):
        optimizer = torch.optim.AdamW(ranker.parameters(), lr=1e-4, weight_decay=0.0)
        history[variant] = []
        for step, row in enumerate(train, 1):
            optimizer.zero_grad(set_to_none=True)
            logits = ranker(llm, row, variant)
            loss, parts = hybrid_distillation_loss(logits, row["teacher"])
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite {variant} loss")
            loss.backward()
            if not all(p.grad is None or torch.isfinite(p.grad).all() for p in ranker.parameters()):
                raise RuntimeError(f"Non-finite {variant} gradient")
            gate = ranker.residual.alpha.grad
            path_norm = sum(float(p.grad.norm()) for p in ranker.path_encoder.parameters() if p.grad is not None)
            gate_norm = float(gate.norm()) if gate is not None else 0.0
            if variant == "K5" and step <= 2:
                if gate_norm <= 0 or (path_norm == 0) != (step == 1):
                    raise RuntimeError(f"K5 step {step} gradient gate failed: {gate_norm}, {path_norm}")
            optimizer.step()
            history[variant].append(dict(
                step=step, query_id=row["query_id"], loss=float(loss.detach()),
                teacher_kl=float(parts["kl"].detach()), alpha_gradient=gate_norm, path_gradient=path_norm,
            ))
            completed += 1
            update(output, f"{mode}: {variant} update {step}/{len(train)}", completed, total, started)
            print(f"{variant} {step}/{len(train)} loss={float(loss.detach()):.6f}", flush=True)
        with torch.no_grad():
            predictions[variant] = []
            for row in heldout:
                logits = ranker(llm, row, variant)
                loss, parts = hybrid_distillation_loss(logits, row["teacher"])
                predictions[variant].append(dict(
                    query_id=row["query_id"], teacher_top_slot=int(row["teacher"].argmax()),
                    model_top_slot=int(logits.argmax()), teacher_kl=float(parts["kl"]),
                    teacher_loss=float(loss), logits=logits[0].cpu().tolist(),
                ))
                completed += 1
                update(output, f"{mode}: {variant} held-out queries", completed, total, started)

    gate_update = float((second.residual.alpha.detach() - initial).norm())
    if gate_update == 0 or not all(torch.isfinite(p).all() for p in second.parameters()):
        raise RuntimeError("K5 residual did not update cleanly")
    differences = [max(abs(x-y) for x, y in zip(a["logits"], b["logits"]))
                   for a, b in zip(predictions["K1"], predictions["K5"])]
    return dict(mode=mode, step_zero_difference=equality, k5_gate_update=gate_update, history=history,
                held_out=predictions, held_out_logits_max_differences=differences,
                comparison_seconds=round(time.monotonic()-started, 2), completed_units=completed)


def load_frozen_model(model_path, output):
    update(output, "Loading local NF4 weights")
    checked = json.loads((model_path / "verified_assets.json").read_text(encoding="utf-8"))
    if checked["revision"] != REVISION:
        raise ValueError("Unverified local LinkSoul revision")
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    torch.cuda.reset_peak_memory_stats()
    precision = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                      bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=precision)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, use_fast=False)
    llm, info = AutoModel.from_pretrained(
        model_path, local_files_only=True, dtype=precision, use_safetensors=False,
        attn_implementation="eager", device_map={"": "cuda:0"}, quantization_config=quantization,
        output_loading_info=True,
    )
    expected_legacy = {f"model.layers.{i}.self_attn.rotary_emb.inv_freq" for i in range(32)}
    extra = set(info["unexpected_keys"])
    if info["missing_keys"] or info["mismatched_keys"] or extra - expected_legacy - {"lm_head.weight"}:
        raise RuntimeError(f"Unexpected pretrained model loading keys: {info}")
    llm.requires_grad_(False).eval()
    quantized = [module for module in llm.modules() if isinstance(module, Linear4bit)]
    if len(quantized) != 224 or not all(
        module.weight.quant_state is not None and module.weight.device.type == "cuda" and
        module.weight.quant_state.quant_type == "nf4" and module.weight.quant_state.nested
        for module in quantized
    ):
        raise RuntimeError("Missing true GPU NF4 double-quantized layers")
    return llm, tokenizer, checked, precision


def run(args):
    started = time.monotonic()
    llm, tokenizer, checked, precision = load_frozen_model(args.model, args.output)

    update(args.output, "Validating frozen query caches")
    train, heldout = load_queries(tokenizer)
    update(args.output, "Running first CUDA forward", 0, 1)
    forward_started = time.monotonic()
    with torch.no_grad():
        hidden = llm(input_ids=train[0]["token_ids"], use_cache=False).last_hidden_state
    torch.cuda.synchronize()
    if not torch.isfinite(hidden).all():
        raise RuntimeError("Non-finite first CUDA forward")
    first = dict(shape=list(hidden.shape), seconds=round(time.monotonic()-forward_started, 3),
                 free_gpu_bytes=torch.cuda.mem_get_info()[0], peak_reserved_bytes=torch.cuda.max_memory_reserved())
    del hidden
    write_json(args.output / "first_forward.json", first)
    print(f"NF4 CUDA forward passed: {first}", flush=True)
    torch.cuda.empty_cache()
    first["free_after_releasing_cache_bytes"] = torch.cuda.mem_get_info()[0]

    width = llm.config.hidden_size
    layer = llm.layers[LAYER]
    layer.self_attn = JointMemoryAttention(layer.self_attn)
    update(args.output, "Checking frozen base before comparison")
    before = frozen_digest(llm)
    fallback_reason = None
    if first["free_after_releasing_cache_bytes"] < 512 * 1024**2:
        fallback_reason = "less than 512 MiB free after the single forward"
    else:
        try:
            outcome = run_arms(llm, train, heldout, width, args.output, "Layer-30 memory")
        except torch.cuda.OutOfMemoryError:
            fallback_reason = "GPU out of memory during layer-30 comparison"
    if fallback_reason is not None:
        gc.collect()
        torch.cuda.empty_cache()
        update(args.output, "Caching frozen Llama features for readout fallback")
        with torch.no_grad():
            for index, row in enumerate(train + heldout, 1):
                row["frozen_hidden"] = llm(input_ids=row["token_ids"], use_cache=False).last_hidden_state[:, -1].float()
                update(args.output, "Caching frozen Llama features", index, 16)
        after = frozen_digest(llm)
        del layer, llm
        gc.collect()
        torch.cuda.empty_cache()
        outcome = run_arms(None, train, heldout, width, args.output, "Frozen Llama readout")
    else:
        update(args.output, "Checking frozen base after comparison")
        after = frozen_digest(llm)
    if before != after:
        raise RuntimeError("Frozen pretrained weights changed")
    outcome.update(
        status="passed", revision=REVISION, model=checked["model"], gpu=torch.cuda.get_device_name(),
        quantization="NF4 double quantization", linear_layers_4bit=224, compute_dtype=str(precision),
        seed=SEED, first_forward=first, frozen_hash_before=before, frozen_hash_after=after,
        fallback_reason=fallback_reason, data_gate="Data-Blocked", supervision="cached structural teacher",
        split_policy="grouped forward/inverse queries by source fact; hold out the last observed group per graph",
        train_queries=[row["query_id"] for row in train], held_out_queries=[row["query_id"] for row in heldout],
        peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        wall_seconds=round(time.monotonic()-started, 2),
    )
    write_json(args.output / "summary.json", outcome)
    units = outcome["completed_units"]
    update(args.output, f"Complete: {outcome['mode']}", units, units, terminal=True)
    print(f"Pilot passed: {outcome['mode']}, {outcome['wall_seconds']} s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if (args.output / "summary.json").exists():
        parser.error("Choose a fresh output directory for another completed pilot")
    try:
        run(args)
    except Exception as exc:
        update(args.output, "Pilot stopped", error=f"{type(exc).__name__}: {exc}", terminal=True)
        raise
