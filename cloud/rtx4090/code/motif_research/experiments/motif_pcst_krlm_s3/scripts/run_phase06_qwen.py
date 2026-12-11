"""Offline, label-free RTX 3060 probe with pretrained Qwen and the KRLM graph decoder."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
import transformers
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from experiments.motif_pcst_krlm_s3.src.cache_validator import sha256
from experiments.motif_pcst_krlm_s3.src.distillation_loss import gradient_summary, hybrid_distillation_loss
from experiments.motif_pcst_krlm_s3.src.krlm_official_loader import load_krlm_official_modules
from experiments.motif_pcst_krlm_s3.src.phase05_tiny_model import read_real_batch
from experiments.motif_pcst_krlm_s3.src.qwen_memory import QwenClosure


REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
WEIGHT_SHA256 = "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe"
STEPS = 10


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def frozen_digest(model):
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            digest.update(name.encode("utf-8"))
            raw = parameter.detach().cpu().contiguous().view(torch.uint8).numpy()
            digest.update(memoryview(raw))
    return digest.hexdigest()


def run(args):
    progress = args.output / "progress.json"
    started = time.monotonic()
    stage = "verifying weights"
    write_json(progress, dict(stage=stage, completed_steps=0, total_steps=STEPS))
    weights = args.model / "model.safetensors"
    if sha256(weights) != WEIGHT_SHA256:
        raise ValueError("Qwen checkpoint SHA-256 mismatch")

    torch.manual_seed(20261126)
    torch.cuda.manual_seed_all(20261126)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This probe requires CUDA BF16")
    torch.cuda.reset_peak_memory_stats()
    stage = "loading offline model and checked cache"
    write_json(progress, dict(stage=stage, completed_steps=0, total_steps=STEPS))
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    llm, load = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, torch_dtype=torch.bfloat16,
        attn_implementation="eager", use_safetensors=True, output_loading_info=True,
    )
    assert all(not load[field] for field in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")), load
    llm = llm.to("cuda").eval()

    def tokenize(text, length):
        tokens = tokenizer.encode(text, add_special_tokens=False, truncation=True, max_length=length)
        return tokens or [tokenizer.eos_token_id]

    batch = read_real_batch("cuda", tokenize=tokenize)
    modules = load_krlm_official_modules(args.official_source)
    model = QwenClosure(modules, llm).to("cuda").eval()
    frozen_before = frozen_digest(model)
    trainable = {name: p.numel() for name, p in model.named_parameters() if p.requires_grad}
    assert sorted(trainable) == sorted(model.allowlist)
    assert batch["candidates"].shape == (16, 50, 64)
    assert bool(batch["evidence_mask"].any())

    stage = "testing identity and memory masking"
    write_json(progress, dict(stage=stage, completed_steps=0, total_steps=STEPS))
    with torch.no_grad():
        memory, valid = model.memory_inputs(batch)
        assert torch.equal(memory, batch["candidates"])
        k1 = model(batch, memory_override=(batch["candidates"], valid))
        k5 = model(batch)
        assert k1.shape == (16, 50) and bool(torch.isfinite(k5).all())
        assert torch.equal(k1, k5)
        # Keep half the slots and inject garbage into the masked positions.
        mask = valid.clone()
        mask[:, ::2] = False
        safe = model(batch, memory_override=(memory, mask))
        noisy = torch.where(mask.unsqueeze(-1), memory, torch.full_like(memory, float("nan")))
        masked = model(batch, memory_override=(noisy, mask))
        assert torch.equal(safe, masked)
        memory_effect = float((k1 - safe).abs().max())
        assert memory_effect > 0

    initial_gate = model.memory.alpha.detach().clone()
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=1e-4, weight_decay=0.0,
    )
    history = []
    steps_started = time.monotonic()
    for step in tqdm(range(STEPS), unit="step", desc="Qwen/KRLM distillation"):
        optimizer.zero_grad(set_to_none=True)
        logits = model(batch)
        loss, parts = hybrid_distillation_loss(logits, batch["structure_scores"])
        assert bool(torch.isfinite(loss))
        loss.backward()
        groups = gradient_summary(model)
        assert all(group["finite"] for group in groups.values())
        norms = {name: group["norm"] for name, group in groups.items()}
        assert all(norms[name] > 0 for name in ("krl", "predictor", "alpha_gate"))
        if step == 0:
            assert norms["path_encoder"] == norms["memory_projection"] == 0
        if step == 1:
            assert norms["path_encoder"] > 0 and norms["memory_projection"] > 0
        assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
        optimizer.step()
        history.append(dict(step=step + 1, loss=float(loss.detach()),
                            ce=float(parts["ce"].detach()), kl=float(parts["kl"].detach()),
                            gradient_norms=norms))
        remaining = (time.monotonic() - steps_started) / (step + 1) * (STEPS - step - 1)
        write_json(progress, dict(stage="distilling", completed_steps=step + 1, total_steps=STEPS,
                                  estimated_seconds_remaining=round(remaining, 1)))

    with torch.no_grad():
        changed_memory, _ = model.memory_inputs(batch)
        assert torch.equal(changed_memory[~batch["evidence_mask"]], batch["candidates"][~batch["evidence_mask"]])
        changed_slots = int((changed_memory != batch["candidates"]).any(dim=-1).sum())
        assert changed_slots > 0 and not torch.equal(initial_gate, model.memory.alpha)
        assert all(bool(torch.isfinite(p).all()) for p in model.parameters() if p.requires_grad)
    frozen_after = frozen_digest(model)
    assert frozen_before == frozen_after

    config = llm.config
    result = dict(
        status="passed", model="Qwen/Qwen2.5-0.5B-Instruct", revision=REVISION,
        weight_sha256=WEIGHT_SHA256, weight_bytes=weights.stat().st_size,
        model_load=load, gpu=torch.cuda.get_device_name(), trainable_parameters=sum(trainable.values()),
        trainable_shapes={n: list(p.shape) for n, p in model.named_parameters() if p.requires_grad},
        torch_version=torch.__version__, transformers_version=transformers.__version__,
        frozen_model_precision="bfloat16", frozen_before=frozen_before, frozen_after=frozen_after,
        hidden_size=config.hidden_size, query_heads=config.num_attention_heads, kv_heads=config.num_key_value_heads,
        injected_layer_ids=list(llm.injected_layer_ids), queries=batch["queries"], candidate_slots=50,
        logits_shape=list(k1.shape), k1_k5_step_zero_max_difference=float((k1 - k5).abs().max()),
        masked_slot_max_difference=float((safe - masked).abs().max()), memory_ablation_max_difference=memory_effect,
        changed_evidence_slots=changed_slots, teacher="cached structural top-k scores",
        targets="teacher argmax pseudo-labels", history=history, data_gate="Data-Blocked",
        peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
        peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(), wall_seconds=round(time.monotonic() - started, 2),
    )
    write_json(args.output / "summary.json", result)
    write_json(progress, dict(stage="complete", completed_steps=STEPS, total_steps=STEPS,
                              estimated_seconds_remaining=0))
    print(f"Passed {len(batch['queries'])} queries, {STEPS} steps in {result['wall_seconds']:.1f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--official-source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "summary.json").exists():
        parser.error("Choose a fresh output directory for another completed run")
    try:
        run(args)
    except Exception as exc:
        write_json(args.output / "failure.json", dict(error=type(exc).__name__, message=str(exc)))
        raise
