"""Pair real and shuffled path memory on a fixed 200-query development panel."""

import argparse
from collections import defaultdict
import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from .prepare_llama_local_pilot import REVISION, update, write_json
from .run_llama_local_pilot import (
    LAB, LAYER, SEED, CandidateRanker, JointMemoryAttention, frozen_digest,
    load_frozen_model, load_graph_rows,
)
from ..src.cache_validator import sha256
from ..src.distillation_loss import hybrid_distillation_loss


ARMS = ("K1", "K5_real", "K5_shuffled")
TEACHER = "structure_reference"
FEATURE_KEYS = ("nodes", "relations", "grounding", "deg_quantile")


def fact_id(row):
    return row["query_id"].rsplit(":", 1)[0]


def make_split(tokenizer, index):
    prior_path = LAB / "results/llama_local_pilot_02_grouped/summary.json"
    prior = json.loads(prior_path.read_text(encoding="utf-8"))
    old_ids = set(prior["train_queries"] + prior["held_out_queries"])
    old_facts = {value.rsplit(":", 1)[0] for value in old_ids}
    rng = np.random.default_rng(SEED)
    train, validation = [], []
    for entry in index["exports"]:
        rows = load_graph_rows(tokenizer, entry, count=50)
        if [row["query_id"] for row in rows] != entry["query_ids"]:
            raise ValueError("Development query order changed")
        groups = defaultdict(set)
        for row in rows:
            group, suffix = row["query_id"].rsplit(":", 1)
            if str(row["direction"]) != suffix:
                raise ValueError("Query ID and direction disagree")
            groups[group].add(row["direction"])
        if len(groups) != 25 or any(directions != {0, 1} for directions in groups.values()):
            raise ValueError("Expected 25 complete fact pairs per graph")
        eligible = sorted(set(groups) - old_facts)
        hold = set(rng.choice(eligible, size=5, replace=False))
        train.extend(row for row in rows if fact_id(row) not in hold)
        validation.extend(row for row in rows if fact_id(row) in hold)
    if (len(train), len(validation)) != (160, 40):
        raise ValueError("Wrong development split sizes")
    train_facts = {fact_id(row) for row in train}
    val_facts = {fact_id(row) for row in validation}
    if train_facts & val_facts or old_facts & val_facts or not old_facts <= train_facts:
        raise ValueError("Development validation overlaps training or prior small runs")
    train = [train[i] for i in rng.permutation(len(train))]
    train.sort(key=lambda row: not bool(row["evidence"].any()))
    return train, validation, prior_path


def path_signature(row, slot, path):
    digest = hashlib.sha256()
    for name in FEATURE_KEYS:
        digest.update(row["paths"][name][0, slot, path].numpy().tobytes())
    return digest.digest()


def shuffle_plan(rows, seed):
    """Draw donors from different facts in the same graph, split, and hop length."""
    pools = defaultdict(list)
    for i, row in enumerate(rows):
        hops = row["paths"]["hop_mask"][0].sum(-1)
        for slot, path in hops.nonzero().tolist():
            key = row["graph"], int(hops[slot, path])
            signature = path_signature(row, slot, path)
            pools[key].append((i, slot, path, fact_id(row), signature))
    rng = np.random.default_rng(seed)
    mapping = defaultdict(list)
    coverage = defaultdict(lambda: {"paths": 0, "changed_paths": 0})
    for (graph, _), items in pools.items():
        for i, slot, path, source_fact, signature in items:
            coverage[graph]["paths"] += 1
            donors = [item for item in items if item[3] != source_fact and item[4] != signature]
            if donors:
                j, donor_slot, donor_path, _, _ = donors[int(rng.integers(len(donors)))]
                mapping[i].append((slot, path, j, donor_slot, donor_path))
                coverage[graph]["changed_paths"] += 1
    details = {
        rows[i]["query_id"]: [
            dict(slot=slot, path=path, donor=rows[j]["query_id"], donor_slot=ds, donor_path=dp)
            for slot, path, j, ds, dp in changes
        ]
        for i, changes in mapping.items()
    }
    return mapping, dict(coverage), details


def gpu_row(rows, index, changes=None):
    row = rows[index]
    paths = row["paths"]
    if changes:
        paths = {key: value.clone() for key, value in paths.items()}
        for slot, path, j, donor_slot, donor_path in changes:
            donor = rows[j]["paths"]
            if not torch.equal(paths["hop_mask"][0, slot, path], donor["hop_mask"][0, donor_slot, donor_path]):
                raise ValueError("Shuffled path changed the hop mask")
            for key in FEATURE_KEYS:
                paths[key][0, slot, path] = donor[key][0, donor_slot, donor_path]
    names = ("token_ids", "candidates", "teacher", "evidence")
    return dict({name: row[name].cuda() for name in names},
                paths={name: value.cuda() for name, value in paths.items()})


def ranking(logits, teacher, candidate_ids):
    logits = logits[0].detach().float().cpu()
    teacher = teacher[0].detach().float().cpu()
    if not torch.isfinite(logits).all():
        raise RuntimeError("Non-finite validation candidate scores")
    order = logits.argsort(descending=True, stable=True)
    truth = int(teacher.argmax())
    rank = int((order == truth).nonzero()[0, 0]) + 1
    return dict(
        teacher_kl=float(F.kl_div(logits.log_softmax(0), teacher.softmax(0), reduction="sum").clamp_min(0)),
        teacher_top1=int(rank == 1), teacher_rr=1.0/rank, teacher_top_rank=rank,
        top_candidate_id=candidate_ids[int(order[0])],
        logits=logits.tolist(), ranking_slots=order.tolist(),
    )


def paired_interval(per_query, left, right, metric):
    grouped = defaultdict(lambda: defaultdict(list))
    for row in per_query:
        delta = row["arms"][left][metric] - row["arms"][right][metric]
        grouped[row["graph"]][row["source_fact"]].append(delta)
    rng = np.random.default_rng(SEED + 3)
    draws = []
    means = []
    for groups in grouped.values():
        values = np.array([np.mean(items) for items in groups.values()])
        means.append(float(values.mean()))
        draws.append(rng.choice(values, size=(4000, len(values)), replace=True).mean(-1))
    interval = np.quantile(np.stack(draws).mean(0), [0.025, 0.975])
    return dict(delta=float(np.mean(means)), bootstrap_95=interval.tolist(), facts=sum(map(len, grouped.values())))


def arm_metrics(per_query, arms):
    metrics = ("teacher_kl", "teacher_top1", "teacher_rr")
    return {arm: {metric: float(np.mean([row["arms"][arm][metric] for row in per_query]))
                  for metric in metrics} for arm in arms}


def run(args):
    started = time.monotonic()
    index_path = args.output / "cache_index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    if index["queries"] != 200 or not (index["frozen_logits_bitwise_equal"] and index["upstream_unchanged"]):
        raise ValueError("200-query frozen export did not pass")
    llm, tokenizer, checked, precision = load_frozen_model(args.model, args.output)
    update(args.output, "Validating cache and deterministic 160/40 split")
    train, validation, prior = make_split(tokenizer, index)
    write_json(args.output / "split.json", dict(
        seed=SEED, prior_smoke_sha256=sha256(prior), frozen_cache_index_sha256=sha256(index_path),
        train=[row["query_id"] for row in train], validation=[row["query_id"] for row in validation],
        teacher_only=True,
    ))
    train_shuffle, train_coverage, train_donors = shuffle_plan(train, SEED + 1)
    validation_shuffle, val_coverage, val_donors = shuffle_plan(validation, SEED + 2)
    if not train_shuffle or not validation_shuffle:
        raise RuntimeError("No valid shuffled evidence")
    write_json(args.output / "shuffle.json", dict(
        policy="different facts, matching graph/split/hop count, with replacement",
        train=train_donors, validation=val_donors, train_coverage=train_coverage, validation_coverage=val_coverage,
    ))

    llm.layers[LAYER].self_attn = JointMemoryAttention(llm.layers[LAYER].self_attn)
    original = CandidateRanker(llm.config.hidden_size).cuda().eval()
    first_real = gpu_row(train, 0)
    first_shuffle = gpu_row(train, 0, train_shuffle.get(0))
    update(args.output, "Smoke test: K1 / true / shuffled memory identity")
    with torch.no_grad():
        baseline = original(llm, first_real, "K1")
        step_zero = {name: float((original(llm, row, "K5") - baseline).abs().max())
                     for name, row in (("real", first_real), ("shuffled", first_shuffle))}
    if not torch.isfinite(baseline).all() or max(step_zero.values()) > 1e-6:
        raise RuntimeError(f"K1/K5 zero-residual smoke test failed: {step_zero}")
    del first_real, first_shuffle, baseline
    torch.cuda.empty_cache()
    smoke_free = torch.cuda.mem_get_info()[0]
    if smoke_free < 512 * 1024**2:
        raise RuntimeError(f"Insufficient device headroom after the smoke test: {smoke_free} bytes")
    frozen_before = frozen_digest(llm)

    per_query = [
        dict(query_id=row["query_id"], graph=row["graph"], source_fact=fact_id(row),
             evidence_slots=int(row["evidence"].sum()), candidate_ids=row["candidate_ids"],
             arms={TEACHER: ranking(row["teacher"], row["teacher"], row["candidate_ids"])})
        for row in validation
    ]
    history = {}
    completed = 0
    total = len(ARMS) * (len(train) + len(validation))
    steps_started = time.monotonic()
    update(args.output, "Training and validating three paired model arms", completed, total, steps_started)
    for arm in ("K5_real", "K5_shuffled", "K1"):
        ranker = copy.deepcopy(original)
        optimizer = torch.optim.AdamW(ranker.parameters(), lr=1e-4, weight_decay=0.0)
        history[arm] = []
        variant = "K1" if arm == "K1" else "K5"
        for i, source in enumerate(train):
            row = gpu_row(train, i, train_shuffle.get(i) if arm == "K5_shuffled" else None)
            optimizer.zero_grad(set_to_none=True)
            loss, components = hybrid_distillation_loss(ranker(llm, row, variant), row["teacher"])
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss in {arm}")
            loss.backward()
            if not all(parameter.grad is None or torch.isfinite(parameter.grad).all() for parameter in ranker.parameters()):
                raise RuntimeError(f"Non-finite training gradient in {arm}")
            alpha = ranker.residual.alpha.grad
            alpha_grad = float(alpha.norm()) if alpha is not None else 0.0
            path_grad = sum(float(p.grad.norm()) for p in ranker.path_encoder.parameters() if p.grad is not None)
            if variant == "K5" and i < 2 and (alpha_grad <= 0 or (path_grad == 0) != (i == 0)):
                raise RuntimeError(f"Invalid K5 gradient in {arm} step {i+1}: {alpha_grad}, {path_grad}")
            optimizer.step()
            history[arm].append(dict(step=i+1, query_id=source["query_id"], loss=float(loss.detach()),
                                     teacher_kl=float(components["kl"].detach()), alpha_gradient=alpha_grad,
                                     path_gradient=path_grad))
            completed += 1
            if completed == 1 or (i+1) % 5 == 0:
                update(args.output, f"{arm} training {i+1}/{len(train)}", completed, total, steps_started)
            if (i+1) % 25 == 0:
                print(f"{arm} {i+1}/{len(train)} loss={float(loss.detach()):.6f}", flush=True)
        with torch.no_grad():
            for i, source in enumerate(validation):
                row = gpu_row(validation, i, validation_shuffle.get(i) if arm == "K5_shuffled" else None)
                logits = ranker(llm, row, variant)
                per_query[i]["arms"][arm] = ranking(logits, row["teacher"], source["candidate_ids"])
                completed += 1
                if (i+1) % 5 == 0:
                    update(args.output, f"{arm} validation {i+1}/{len(validation)}", completed, total, steps_started)
        del ranker, optimizer

    update(args.output, "Checking frozen parameters and paired metrics", completed, total, steps_started)
    frozen_after = frozen_digest(llm)
    if frozen_before != frozen_after:
        raise RuntimeError("Frozen Llama weight hashes differ")
    variant_metrics = (TEACHER, *ARMS)
    per_graph = {graph: arm_metrics([row for row in per_query if row["graph"] == graph], variant_metrics)
                 for graph in sorted({row["graph"] for row in per_query})}
    compared = (("K5_real", "K1"), ("K5_real", "K5_shuffled"))
    effects = {f"{left}_minus_{right}": {
        metric: paired_interval(per_query, left, right, metric)
        for metric in ("teacher_kl", "teacher_rr", "teacher_top1")}
        for left, right in compared}
    rank_changes = {f"{left}_vs_{right}": {
        "top1": sum(row["arms"][left]["top_candidate_id"] != row["arms"][right]["top_candidate_id"] for row in per_query),
        "full_order": sum(row["arms"][left]["ranking_slots"] != row["arms"][right]["ranking_slots"] for row in per_query),
    } for left, right in compared}
    write_json(args.output / "validation_per_query.json", per_query)
    write_json(args.output / "training_history.json", history)
    result = dict(
        status="passed", model=checked["model"], model_revision=REVISION, seed=SEED,
        quantization="NF4 double quantization", torch_version=torch.__version__, compute_dtype=str(precision),
        memory_layer=LAYER, train_count=len(train), validation_count=len(validation),
        train_fact_count=len({fact_id(row) for row in train}), validation_fact_count=len({fact_id(row) for row in validation}),
        data_gate="Data-Blocked", teacher_only=True, completed_units=completed,
        gpu=torch.cuda.get_device_name(), peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        peak_reserved_bytes=torch.cuda.max_memory_reserved(), smoke_free_gpu_bytes=smoke_free,
        step_zero=step_zero, frozen_before=frozen_before, frozen_after=frozen_after,
        shuffle_coverage={"train": train_coverage, "validation": val_coverage},
        per_arm=arm_metrics(per_query, variant_metrics), per_graph=per_graph,
        paired_effects=effects, rank_changes=rank_changes,
        export_seconds=index["export_seconds"], training_wall_seconds=round(time.monotonic()-started, 2),
        comparison_seconds=round(time.monotonic()-steps_started, 2),
    )
    write_json(args.output / "summary.json", result)
    update(args.output, "Complete: 200-query development experiment", completed, total, terminal=True)
    print(f"Development comparison passed in {result['training_wall_seconds']} s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if (args.output / "summary.json").exists():
        parser.error("Choose a fresh output directory for another completed experiment")
    try:
        run(args)
    except Exception as exc:
        update(args.output, "Development comparison stopped", error=f"{type(exc).__name__}: {exc}", terminal=True)
        raise
