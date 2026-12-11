"""Check a public Qwen2.5-7B config and checkpoint index without weight shards."""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM

from experiments.motif_pcst_krlm_s3.src.cache_validator import sha256
from experiments.motif_pcst_krlm_s3.src.krlm_official_loader import load_krlm_official_modules
from experiments.motif_pcst_krlm_s3.src.qwen_memory import QwenClosure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--official-source", type=Path, required=True)
    parser.add_argument("--archive-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    config = AutoConfig.from_pretrained(args.metadata, local_files_only=True)
    checkpoint_index = args.metadata / "model.safetensors.index.json"
    repo_keys = set(json.loads(checkpoint_index.read_text(encoding="utf-8"))["weight_map"])
    modules = load_krlm_official_modules(args.official_source)
    with torch.device("meta"):
        llm = AutoModelForCausalLM.from_config(config, attn_implementation="eager")
        base_keys = set(llm.state_dict())
        model = QwenClosure(modules, llm)
    base_missing = sorted(repo_keys - base_keys)
    base_unexpected = sorted(base_keys - repo_keys)
    assert not (base_missing or base_unexpected)
    assert all(parameter.is_meta for parameter in model.parameters())

    expected_keys = {f"llm.{name}" for name in repo_keys}
    assert expected_keys <= model.state_dict().keys()
    trainable = {name: list(value.shape) for name, value in model.named_parameters() if value.requires_grad}
    assert set(trainable) == set(model.allowlist)
    assert not (expected_keys & trainable.keys())

    archive = json.loads(args.archive_audit.read_text(encoding="utf-8"))
    official = next(iter(archive["checkpoints"].values()))
    target = {name: value for name, value in model.state_dict().items() if name not in expected_keys}
    matched, incompatible, unexpected = {}, {}, []
    mapped = set()
    for source_name, info in official["tensors"].items():
        name = source_name if source_name.startswith("llm.") else f"predictor.{source_name}"
        value = target.get(name)
        if value is None:
            unexpected.append(source_name)
            continue
        mapped.add(name)
        expected = dict(shape=list(value.shape), dtype=str(value.dtype))
        if expected["shape"] == info["shape"] and expected["dtype"] == info["dtype"]:
            matched[source_name] = name
        else:
            incompatible[source_name] = dict(qwen_key=name, qwen=expected, official=info)

    result = dict(
        model="Qwen/Qwen2.5-7B-Instruct", revision=args.metadata.name,
        config_sha256=sha256(args.metadata / "config.json"), weight_index_sha256=sha256(checkpoint_index),
        model_state="meta", layers=config.num_hidden_layers, hidden_size=config.hidden_size,
        query_heads=config.num_attention_heads, kv_heads=config.num_key_value_heads,
        repo_base_keys=len(repo_keys), base_missing=base_missing, base_unexpected=base_unexpected,
        base_index_contains_shapes=False, qwen_injected_layers=list(llm.injected_layer_ids),
        official_memory_layers=official["projection_layers"], trainable_shapes=trainable,
        trainable_parameters=sum(value.numel() for value in model.parameters() if value.requires_grad),
        official_pt_directly_compatible=False, official_pt_matched=matched,
        official_pt_incompatible=incompatible, official_pt_unexpected=sorted(unexpected),
        official_pt_missing=sorted(target.keys() - mapped),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Qwen indexed keys {len(repo_keys)} passed; KRLM PT {len(incompatible)} shape/dtype mismatches")


if __name__ == "__main__":
    main()
